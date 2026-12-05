import json
import os
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from redis import Redis, RedisError

from imggen import api, worker
from imggen.db import Database


def test_validation_and_queue_failure(tmp_path):
    cache = Mock(spec=Redis)
    db = Database(tmp_path)
    with TestClient(api.create_app(db, cache)) as client:
        for body in [
            {"prompt": " "}, {"prompt": "X" * 1001}, {"prompt": "fox", "height": 256},
            {"prompt": "fox", "steps": 9}, {"prompt": "fox", "cfg": 13},
            {"prompt": "fox", "batch": 5}, {"prompt": "fox", "seed": -1},
            {"prompt": "fox", "model": "missing"}, {"prompt": "fox", "negative": "X" * 501},
        ]:
            response = client.post("/api/jobs", json=body)
            assert response.status_code == 400
            assert response.json()["error"] == "invalid_input"
        blocked = client.post("/api/jobs", json={"prompt": "sexualized minors"})
        assert blocked.status_code == 400 and blocked.json()["error"] == "blocked_prompt"
        cache.xadd.assert_not_called()
        assert client.get("/jobs/not-a-uuid").status_code == 404
        assert client.get("/api/models").json()["models"][0]["id"] == "sd-turbo"

        cache.xadd.side_effect = RedisError("unavailable")
        assert client.post("/api/jobs", json={"prompt": "fox"}).status_code == 503
        assert client.get("/jobs").json() == {"items": [], "next": None}


def test_gateway_secret_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("IMGGEN_GATEWAY_SECRET", "test-secret")
    with TestClient(api.create_app(Database(tmp_path), Mock(spec=Redis))) as client:
        assert client.get("/api/models").status_code == 401
        assert client.get("/api/models", headers={"x-imggen-gateway-secret": "wrong"}).status_code == 401
        assert client.get("/api/models", headers={"x-imggen-gateway-secret": "test-secret"}).status_code == 200


@pytest.fixture
def real_queue(monkeypatch):
    url = os.environ.get("IMGGEN_TEST_REDIS_URL", "redis://127.0.0.1:6379/15")
    stream = f"test:jobs:{uuid4()}"
    with Redis.from_url(url, decode_responses=True, socket_timeout=2) as cache:
        try:
            cache.ping()
        except RedisError as exc:
            pytest.skip(f"Test Redis is unavailable: {exc}")
        monkeypatch.setattr(api, "STREAM", stream)
        monkeypatch.setattr(worker, "STREAM", stream)
        yield cache, stream
        cache.delete(stream)


def test_queue_lifecycle_and_history(tmp_path, real_queue):
    cache, stream = real_queue
    db = Database(tmp_path)
    seen = []

    class FakePipeline:
        def generate(self, params, on_step):
            seen.append(params.seed)
            for step in range(1, params.steps + 1):
                on_step(step, params.steps)
            return [Image.new("RGB", (params.width, params.height), "red")]

    service = worker.Worker(db, cache, lambda _: FakePipeline(), lambda _: False)
    with TestClient(api.create_app(db, cache)) as client:
        submit = client.post("/jobs", json={"prompt": "fox", "seed": 0, "batch": 2, "width": 768})
        assert submit.status_code == 202
        first = submit.json()
        second = client.post("/api/jobs", json={"prompt": "mountain"}).json()
        assert first["position"] == 1 and second["position"] == 2
        assert client.post("/jobs", json={"prompt": "third"}).status_code == 429
        assert client.delete(f"/jobs/{first['id']}").status_code == 409
        assert client.post(f"/jobs/{second['id']}/cancel").status_code == 202

        service.create_group()
        service.create_group()
        with cache.pubsub() as subscriber:
            subscriber.subscribe(f"progress:{first['id']}")
            assert subscriber.get_message(timeout=1)["type"] == "subscribe"
            assert service.consume_once(block=None)
            assert service.consume_once(block=None)
            assert not service.consume_once(block=None)
            events = [json.loads(subscriber.get_message(timeout=1)["data"]) for _ in range(10)]

        assert [event["type"] for event in events] == ["started", *(["step"] * 8), "done"]
        assert events[-2]["step"] == events[-2]["total"] == 8
        snapshot_key = f"job:{first['id']}"
        assert json.loads(cache.hget(snapshot_key, "event")) == events[-1]
        worker.progress(cache, UUID(first["id"]), "step", step=1, total=8)
        assert cache.hget(snapshot_key, "status") == "done"
        assert cache.xpending(stream, worker.GROUP)["pending"] == 0
        assert seen == [0, 1]
        assert client.get(f"/jobs/{second['id']}").json()["status"] == "cancelled"
        detail = client.get(f"/api/jobs/{first['id']}").json()
        assert detail["status"] == "done" and detail["params"]["seed"] == 0
        assert detail["images"] == [f"/images/{first['id']}/{i}.webp" for i in range(2)]
        result_dir = db.images / first["id"]
        with Image.open(result_dir / "0.webp") as full, Image.open(result_dir / "0_thumb.webp") as thumb:
            assert (full.format, full.size) == ("WEBP", (768, 512))
            assert (thumb.format, thumb.size) == ("WEBP", (256, 171))

        page = client.get("/jobs", params={"limit": 1}).json()
        assert page["items"][0]["id"] == second["id"]
        next_page = client.get("/jobs", params={"before": page["next"], "limit": 1}).json()
        assert next_page["items"][0]["id"] == first["id"] and next_page["next"] is None
        assert client.delete(f"/jobs/{first['id']}").status_code == 204
        assert not result_dir.exists()
        assert client.get(f"/jobs/{first['id']}").status_code == 404


@pytest.mark.parametrize("crashes", [1, worker.MAX_DELIVERIES])
def test_worker_recovers_jobs_from_a_dead_worker(tmp_path, real_queue, crashes):
    cache, stream = real_queue
    db = Database(tmp_path)

    class FakePipeline:
        def generate(self, params, on_step):
            on_step(1, params.steps)
            return [Image.new("RGB", (params.width, params.height))]

    live = worker.Worker(db, cache, lambda _: FakePipeline(), lambda _: False)
    live.create_group()
    with TestClient(api.create_app(db, cache)) as client:
        job = client.post("/jobs", json={"prompt": "fox"}).json()
        # A worker picks the job up, marks it running, then dies without acknowledging it.
        (_, [(message_id, _)]), = cache.xreadgroup(worker.GROUP, "dead", {stream: ">"}, count=1)
        assert db.start(job["id"])
        if crashes > 1:
            cache.xclaim(stream, worker.GROUP, "dead", 0, [message_id], retrycount=crashes, justid=True)

        cache.set(worker.ALIVE + "dead", 1)
        live.recover()  # owner still alive: leave it alone
        assert cache.xpending_range(stream, worker.GROUP, "-", "+", 10)[0]["consumer"] == "dead"
        cache.delete(worker.ALIVE + "dead")
        live.recover()
        if crashes == 1:
            assert live.consume_once(block=None)
        expected = "done" if crashes == 1 else "failed"
        assert client.get(f"/jobs/{job['id']}").json()["status"] == expected
        assert cache.xpending(stream, worker.GROUP)["pending"] == 0
        # The recovered job no longer holds an active slot.
        assert all(client.post("/jobs", json={"prompt": "x"}).status_code == 202 for _ in range(2))


@pytest.mark.parametrize("target", ["blocked", "cancelled"])
def test_worker_suppresses_blocked_and_cancelled_images(tmp_path, real_queue, target):
    cache, stream = real_queue
    db = Database(tmp_path)
    with TestClient(api.create_app(db, cache)) as client:
        job = client.post("/jobs", json={"prompt": "fox"}).json()
        url = f"/jobs/{job['id']}"

        class FakePipeline:
            def generate(self, params, on_step):
                if target == "cancelled":
                    assert client.post(f"{url}/cancel").status_code == 202
                on_step(1, params.steps)
                return [Image.new("RGB", (params.width, params.height))]

        service = worker.Worker(db, cache, lambda _: FakePipeline(), lambda _: True)
        service.create_group()
        assert service.consume_once(block=None)
        assert client.get(url).json()["status"] == target
        assert not (db.images / job["id"]).exists()
        assert cache.xpending(stream, worker.GROUP)["pending"] == 0


def test_worker_keeps_clean_images_when_one_is_blocked(tmp_path, real_queue):
    cache, _ = real_queue
    db = Database(tmp_path)

    class FakePipeline:
        def generate(self, params, on_step):
            return [Image.new("RGB", (params.width, params.height))]

    flags = iter([False, True, False])
    service = worker.Worker(db, cache, lambda _: FakePipeline(), lambda _: next(flags))
    service.create_group()
    with TestClient(api.create_app(db, cache)) as client:
        job = client.post("/jobs", json={"prompt": "fox", "batch": 3}).json()
        assert service.consume_once(block=None)
        detail = client.get(f"/jobs/{job['id']}").json()
        assert detail["status"] == "done"
        assert [url.rsplit("/", 1)[1] for url in detail["images"]] == ["0.webp", "2.webp"]


class FakeTurbo:
    """Text-to-image draws a gradient; image-to-image returns the tile unchanged."""

    def __init__(self, on_redraw=None):
        self.on_redraw = on_redraw
        self.tiles = 0

    def img2img(self):
        return self

    def generate(self, params, on_step=None, *, reference=None, strength=0.25):
        if reference is not None:
            self.tiles += 1
            if self.on_redraw:
                self.on_redraw(self.tiles)
            return [reference]
        if on_step:
            on_step(1, params.steps)
        return [Image.linear_gradient("L").resize((params.width, params.height)).convert("RGB")]


def make_source(client, service, batch=2):
    job = client.post("/jobs", json={"prompt": "fox", "batch": batch, "seed": 7}).json()
    assert service.consume_once(block=None)
    assert client.get(f"/jobs/{job['id']}").json()["status"] == "done"
    return job["id"]


def test_upscale_blends_tiles_without_seams():
    from imggen.pipeline import upscale

    seen = []
    flat = Image.new("RGB", (64, 40), (120, 80, 200))
    out = upscale(flat, (1920, 1200), lambda tile, n: tile, lambda done, total: seen.append((done, total)))
    assert out.size == (1920, 1200)
    lo, hi = zip(*out.getextrema())
    assert all(abs(a - b) <= 1 for a, b in zip(lo, (120, 80, 200))) and lo == hi
    assert seen[-1] == (15, 15)


def test_upscale_job_end_to_end(tmp_path, real_queue):
    cache, _ = real_queue
    db = Database(tmp_path)
    turbo = FakeTurbo()
    service = worker.Worker(db, cache, lambda _: turbo, lambda _: False)
    service.create_group()
    with TestClient(api.create_app(db, cache)) as client:
        source = make_source(client, service)
        assert client.post(f"/jobs/{uuid4()}/upscale", json={"target": "4k"}).status_code == 404
        assert client.post(f"/jobs/{source}/upscale", json={"target": "8k"}).status_code == 400
        assert client.post(f"/jobs/{source}/upscale", json={"index": 3, "target": "4k"}).status_code == 409

        response = client.post(f"/jobs/{source}/upscale", json={"index": 1, "target": "1080p"})
        assert response.status_code == 202
        job_id = response.json()["id"]
        queued = client.get(f"/jobs/{job_id}").json()
        assert queued["prompt"] == "fox"
        expected = {"width": 1920, "height": 1920, "batch": 1, "seed": 8}
        assert {key: queued["params"][key] for key in expected} == expected
        assert queued["params"]["upscale"] == {"source": source, "index": 1, "target": "1080p"}
        # Not finished yet, so it cannot be upscaled itself.
        assert client.post(f"/jobs/{job_id}/upscale", json={"target": "4k"}).status_code == 409

        assert service.consume_once(block=None)
        done = client.get(f"/jobs/{job_id}").json()
        assert done["status"] == "done" and done["images"] == [f"/images/{job_id}/0.webp"]
        assert turbo.tiles == 25
        with Image.open(db.images / job_id / "0.webp") as image:
            assert image.size == (1920, 1920)
        assert (db.images / job_id / "0_thumb.webp").exists()
        assert client.post(f"/jobs/{job_id}/upscale", json={"target": "4k"}).status_code == 409

        # The upscale keeps working after its source is deleted.
        assert client.delete(f"/jobs/{source}").status_code == 204
        assert client.get(f"/jobs/{job_id}").json()["status"] == "done"


@pytest.mark.parametrize("outcome", ["cancelled", "failed", "blocked"])
def test_upscale_job_cancel_missing_source_and_blocked(tmp_path, real_queue, outcome):
    cache, _ = real_queue
    db = Database(tmp_path)
    with TestClient(api.create_app(db, cache)) as client:
        holder = {}
        turbo = FakeTurbo(
            lambda n: n == 2 and outcome == "cancelled" and client.post(f"/jobs/{holder['id']}/cancel")
        )
        upscaling = {"on": False}
        service = worker.Worker(db, cache, lambda _: turbo, lambda _: upscaling["on"] and outcome == "blocked")
        service.create_group()
        source = make_source(client, service, batch=1)
        holder["id"] = client.post(f"/jobs/{source}/upscale", json={"target": "1080p"}).json()["id"]
        if outcome == "failed":
            (db.images / source / "0.webp").unlink()
        upscaling["on"] = True
        assert service.consume_once(block=None)
        result = client.get(f"/jobs/{holder['id']}").json()
        assert result["status"] == outcome
        if outcome == "failed":
            assert result["error"] == "The original image was deleted"
        assert not (db.images / holder["id"]).exists()