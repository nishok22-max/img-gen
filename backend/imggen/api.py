import json
import os
from contextlib import asynccontextmanager
from hmac import compare_digest
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import UUID4
from redis import Redis, RedisError
from starlette.exceptions import HTTPException as StarletteHTTPException

from .db import Database
from .pipeline import MODELS
from .queue import HEARTBEAT, STREAM, progress, redis_client
from .schemas import ACTIVE, BLOCKED_PROMPT, JobRequest, Status, UpscaleJob, UpscaleRequest, upscale_size


def problem(status: int, code: str, message: str, headers: dict | None = None) -> HTTPException:
    return HTTPException(status, {"error": code, "message": message}, headers)


def create_app(
    database: Database | None = None, cache: Redis | None = None, *, require_gateway_secret: bool = False
) -> FastAPI:
    db = database if database is not None else Database()
    queue = cache if cache is not None else redis_client()
    secret = os.environ.get("IMGGEN_GATEWAY_SECRET")
    if require_gateway_secret and not secret:
        env_file = Path(__file__).resolve().parents[2] / ".env"
        secret = dotenv_values(env_file).get("IMGGEN_GATEWAY_SECRET")
    shared_secret = (secret or "").encode()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if require_gateway_secret and not shared_secret:
            raise RuntimeError("Set IMGGEN_GATEWAY_SECRET before starting FastAPI")
        db.initialize()
        try:
            yield
        finally:
            if cache is None:
                queue.close()

    app = FastAPI(title="ImgGen", lifespan=lifespan)
    router = APIRouter()

    if shared_secret:
        @app.middleware("http")
        async def check_gateway(request: Request, call_next):
            received = request.headers.get("x-imggen-gateway-secret", "").encode()
            if not compare_digest(received, shared_secret):
                return JSONResponse({"error": "unauthorized", "message": "Gateway credentials required"}, status_code=401)
            return await call_next(request)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request, exc: StarletteHTTPException):
        payload = exc.detail if isinstance(exc.detail, dict) else {
            "error": "not_found" if exc.status_code == 404 else "http_error",
            "message": str(exc.detail),
        }
        return JSONResponse(payload, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def bad_input(_request, exc: RequestValidationError):
        error = exc.errors()[0]
        if error["loc"][0] == "path":
            return JSONResponse({"error": "not_found", "message": "Job not found"}, status_code=404)
        return JSONResponse({"error": "invalid_input", "message": error["msg"]}, status_code=400)

    @app.get("/healthz")
    def health():
        try:
            if queue.ping() and queue.exists(HEARTBEAT):
                return {"status": "ok"}
        except RedisError:
            pass
        raise problem(503, "unavailable", "Redis or the worker is unavailable")

    @router.get("/models")
    def models():
        return {"models": [
            {
                "id": model_id,
                **{key: model[key] for key in (
                    "sizes", "min_steps", "max_steps", "default_steps", "guidance_scale",
                )},
            }
            for model_id, model in MODELS.items()
        ]}

    @router.post("/jobs", status_code=202)
    def submit(job: JobRequest):
        if any(BLOCKED_PROMPT.search(text) for text in (job.prompt, job.negative)):
            raise problem(400, "blocked_prompt", "Blocked by content filter")
        job_id = uuid4()
        payload = json.dumps({"id": str(job_id), **job.model_dump()})
        try:
            position = db.enqueue(
                job_id, job.prompt, job.model_dump_json(exclude={"prompt"}),
                lambda: queue.xadd(STREAM, {"job": payload}),
            )
        except RedisError as exc:
            raise problem(503, "unavailable", "Queue unavailable. Try again shortly.") from exc
        if position is None:
            raise problem(429, "active_limit", "Wait for a job to finish", {"Retry-After": "1"})
        progress(queue, job_id, "queued", position=position)
        return {"id": job_id, "position": position}

    @router.get("/jobs")
    def history(
        before: int | None = Query(None, ge=0, lt=2**63), limit: int = Query(24, ge=1, le=100)
    ):
        return db.history(before, limit)

    @router.get("/jobs/{job_id}")
    def detail(job_id: UUID4):
        job = db.get(job_id)
        if job is None:
            raise problem(404, "not_found", "Job not found")
        return job

    @router.post("/jobs/{job_id}/upscale", status_code=202)
    def upscale(job_id: UUID4, request: UpscaleRequest):
        source = db.get(job_id)
        if source is None:
            raise problem(404, "not_found", "Job not found")
        params = source["params"]
        name = f"/{request.index}.webp"
        if source["status"] != Status.DONE or "upscale" in params:
            raise problem(409, "wrong_state", "Only finished images can be upscaled")
        if not any(url.endswith(name) for url in source["images"]):
            raise problem(409, "wrong_state", "That image is not in this job")
        width, height = upscale_size(params["width"], params["height"], request.target)
        job = UpscaleJob(
            prompt=source["prompt"], negative=params["negative"], model=params["model"],
            seed=(params["seed"] + request.index) % 2**32, source=job_id, index=request.index,
            target=request.target, width=width, height=height,
        )
        upscale_id = uuid4()
        stored = {
            **params, "width": width, "height": height, "batch": 1, "seed": job.seed,
            "upscale": {"source": str(job_id), "index": request.index, "target": request.target},
        }
        payload = json.dumps({"id": str(upscale_id), **job.model_dump(mode="json")})
        try:
            position = db.enqueue(
                upscale_id, job.prompt, json.dumps(stored), lambda: queue.xadd(STREAM, {"job": payload}),
            )
        except RedisError as exc:
            raise problem(503, "unavailable", "Queue unavailable. Try again shortly.") from exc
        if position is None:
            raise problem(429, "active_limit", "Wait for a job to finish", {"Retry-After": "1"})
        progress(queue, upscale_id, "queued", position=position)
        return {"id": upscale_id, "position": position}

    @router.post("/jobs/{job_id}/cancel", status_code=202)
    def cancel(job_id: UUID4):
        previous = db.cancel(job_id)
        if previous is None:
            raise problem(404, "not_found", "Job not found")
        if previous not in ACTIVE:
            raise problem(409, "wrong_state", "Only active jobs can be cancelled")
        progress(queue, job_id, "cancelled")
        return {"id": job_id, "status": "cancelled"}

    @router.delete("/jobs/{job_id}", status_code=204)
    def delete(job_id: UUID4):
        previous = db.delete(job_id)
        if previous is None:
            raise problem(404, "not_found", "Job not found")
        if previous in ACTIVE:
            raise problem(409, "wrong_state", "Cancel the job before deleting it")
        return Response(status_code=204)

    app.include_router(router, prefix="/api")
    app.include_router(router, include_in_schema=False)
    return app


app = create_app(require_gateway_secret=True)
