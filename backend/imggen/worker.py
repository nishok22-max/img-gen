import json
import logging
import socket
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from time import perf_counter, sleep
from uuid import UUID, uuid4

from PIL import Image as PILImage
from PIL.Image import Image
from redis import Redis, RedisError
from redis.exceptions import ResponseError

from .db import Database
from .pipeline import UPSCALE_STEPS, UPSCALE_STRENGTH, Params, Pipeline, load, save_webp, tile_count, upscale
from .queue import ALIVE, GROUP, HEARTBEAT, MAX_DELIVERIES, STREAM, progress, redis_client
from .schemas import JobRequest, Status, UpscaleJob, upscale_size

logger = logging.getLogger(__name__)
SAFETY_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SAFETY_REVISION = "f03de327dd89b501a01da37fc5240cf4fdba85a1"


class JobCancelled(Exception):
    pass


def load_checker() -> Callable[[Image], bool]:
    import torch
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from transformers import CLIPImageProcessor

    processor = CLIPImageProcessor.from_pretrained(
        SAFETY_REPO, revision=SAFETY_REVISION, subfolder="feature_extractor",
    )
    checker = StableDiffusionSafetyChecker.from_pretrained(
        SAFETY_REPO, revision=SAFETY_REVISION, subfolder="safety_checker",
        variant="fp16", use_safetensors=True, torch_dtype=torch.float32,
    ).eval()

    def is_blocked(image: Image) -> bool:
        pixels = processor(images=image, return_tensors="pt").pixel_values
        # The checker scores the processed pixels. Its second argument is only used for redaction.
        _, flags = checker(clip_input=pixels, images=torch.zeros(1))
        return bool(flags[0])

    return is_blocked


class Worker:
    def __init__(
        self,
        db: Database,
        cache: Redis,
        get_pipeline: Callable[[str], Pipeline],
        is_blocked: Callable[[Image], bool],
    ):
        self.db = db
        self.cache = cache
        self.get_pipeline = get_pipeline
        self.is_blocked = is_blocked
        self.name = f"{socket.gethostname()}-{uuid4().hex[:12]}"

    def create_group(self) -> None:
        try:
            self.cache.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if not str(exc).startswith("BUSYGROUP"):
                raise

    @staticmethod
    def parse(fields: dict | None) -> tuple[UUID, JobRequest | UpscaleJob] | None:
        try:
            data = json.loads(fields["job"])
            job_id = UUID(data.pop("id"))
            if job_id.version != 4:
                raise ValueError("Job id must be a UUIDv4")
            kind = UpscaleJob if "source" in data else JobRequest
            return job_id, kind.model_validate(data)
        except (KeyError, TypeError, ValueError, AttributeError):
            return None

    def recover(self) -> None:
        """Take over jobs whose worker died mid-job; give up on a job after MAX_DELIVERIES tries."""
        for entry in self.cache.xpending_range(STREAM, GROUP, "-", "+", 100):
            owner, message_id = entry["consumer"], entry["message_id"]
            if owner == self.name or self.cache.exists(ALIVE + owner):
                continue
            if entry["times_delivered"] >= MAX_DELIVERIES:
                (_, fields), = self.cache.xrange(STREAM, message_id, message_id) or [(None, None)]
                parsed = self.parse(fields)
                error = "Generation kept crashing the worker"
                if parsed and self.db.finish(parsed[0], Status.FAILED, gen_ms=0, error=error):
                    progress(self.cache, parsed[0], "failed", error=error)
                self.cache.xack(STREAM, GROUP, message_id)
                logger.warning("Gave up on message %s after %d deliveries", message_id, entry["times_delivered"])
            else:
                # min_idle = its current idle time, so if another worker claims it first this claim is a no-op.
                self.cache.xclaim(STREAM, GROUP, self.name, entry["time_since_delivered"], [message_id], justid=True)
                logger.info("Recovered message %s from dead worker %s", message_id, owner)

    def consume_once(self, *, block: int | None = 5000) -> bool:
        # Our own unacknowledged messages first (claimed by recover()), then new ones.
        messages = self.cache.xreadgroup(GROUP, self.name, {STREAM: "0"}, count=1)
        if not messages or not messages[0][1]:
            messages = self.cache.xreadgroup(GROUP, self.name, {STREAM: ">"}, count=1, block=block)
        if not messages or not messages[0][1]:
            return False

        message_id, fields = messages[0][1][0]
        parsed = self.parse(fields)
        if parsed is None:
            logger.warning("Discarding malformed stream message %s", message_id)
        elif self.db.start(parsed[0]):
            self.process(*parsed)
        self.cache.xack(STREAM, GROUP, message_id)
        return True

    def process(self, job_id: UUID, job: JobRequest | UpscaleJob) -> None:
        if isinstance(job, UpscaleJob):
            return self.process_upscale(job_id, job)
        progress(self.cache, job_id, "started", step=0, total=job.steps * job.batch)
        gen_ms = 0

        def check_running() -> None:
            if not self.db.is_running(job_id):
                raise JobCancelled

        try:
            check_running()
            pipeline = self.get_pipeline(job.model)
            images = []
            # shortcut: generate sequentially for the 4 GB GPU, batch on the device when VRAM allows it.
            for index in range(job.batch):
                check_running()

                def on_step(step: int, total: int) -> None:
                    check_running()
                    progress(self.cache, job_id, "step", step=index * total + step, total=total * job.batch)

                params = Params(
                    job.prompt, job.width, job.height, job.steps,
                    (job.seed + index) % 2**32, job.cfg, job.negative,
                )
                started_at = perf_counter()
                image, = pipeline.generate(params, on_step)
                gen_ms += round((perf_counter() - started_at) * 1000)
                images.append(image)

            check_running()
            # Drop only flagged images; names keep their batch index, so image n still has seed + n.
            kept = [(index, image) for index, image in enumerate(images) if not self.is_blocked(image)]
            if not kept:
                if self.db.finish(job_id, Status.BLOCKED, gen_ms=gen_ms, error="Blocked by content filter"):
                    progress(self.cache, job_id, "blocked")
                return

            with tempfile.TemporaryDirectory(dir=self.db.root) as directory:
                staged = Path(directory) / "images"
                staged.mkdir()
                names = []
                for index, image in kept:
                    name = f"{index}.webp"
                    save_webp(image, staged / name, staged / f"{index}_thumb.webp")
                    names.append(name)
                done = self.db.finish(job_id, Status.DONE, gen_ms=gen_ms, names=names, staged=staged)
        except JobCancelled:
            return
        except Exception:
            logger.exception("Generation failed for %s", job_id)
            error = "Generation failed"
            if self.db.finish(job_id, Status.FAILED, gen_ms=gen_ms, error=error):
                progress(self.cache, job_id, "failed", error=error)
        else:
            if done:
                progress(
                    self.cache, job_id, "done", images=[f"/images/{job_id}/{name}" for name in names],
                    seed=job.seed, gen_ms=gen_ms,
                )

    def process_upscale(self, job_id: UUID, job: UpscaleJob) -> None:
        progress(self.cache, job_id, "started", step=0, total=0)
        started_at = perf_counter()

        def elapsed() -> int:
            return round((perf_counter() - started_at) * 1000)

        def check_running() -> None:
            if not self.db.is_running(job_id):
                raise JobCancelled

        source = self.db.images / str(job.source) / f"{job.index}.webp"
        try:
            check_running()
            if not source.exists():
                raise FileNotFoundError(source)
            with PILImage.open(source) as opened:
                original = opened.convert("RGB")
            pipeline = self.get_pipeline(job.model).img2img()

            def redraw(tile: Image, n: int) -> Image:
                check_running()
                params = Params(job.prompt, tile.width, tile.height, UPSCALE_STEPS,
                                (job.seed + n) % 2**32, None, job.negative)
                image, = pipeline.generate(params, reference=tile, strength=UPSCALE_STRENGTH)
                return image

            # 4K goes through the 1080p size first: a 5x jump in one pass stays soft at a faithful
            # strength, two smaller jumps come out sharp without inventing new objects.
            sizes = [(job.width, job.height)]
            if job.target == "4k":
                sizes.insert(0, upscale_size(*original.size, "1080p"))
            counts = [tile_count(size) for size in sizes]
            image = original
            for stage, size in enumerate(sizes):
                offset = sum(counts[:stage])

                def on_tile(done: int, _total: int) -> None:
                    progress(self.cache, job_id, "step", step=offset + done, total=sum(counts))

                image = upscale(image, size, lambda tile, n: redraw(tile, offset + n), on_tile)
            check_running()
            if self.is_blocked(image):
                if self.db.finish(job_id, Status.BLOCKED, gen_ms=elapsed(), error="Blocked by content filter"):
                    progress(self.cache, job_id, "blocked")
                return
            with tempfile.TemporaryDirectory(dir=self.db.root) as directory:
                staged = Path(directory) / "images"
                staged.mkdir()
                save_webp(image, staged / "0.webp", staged / "0_thumb.webp")
                done = self.db.finish(job_id, Status.DONE, gen_ms=elapsed(), names=["0.webp"], staged=staged)
        except JobCancelled:
            return
        except Exception as exc:
            missing = isinstance(exc, FileNotFoundError)
            if not missing:
                logger.exception("Upscale failed for %s", job_id)
            error = "The original image was deleted" if missing else "Upscale failed"
            if self.db.finish(job_id, Status.FAILED, gen_ms=elapsed(), error=error):
                progress(self.cache, job_id, "failed", error=error)
        else:
            if done:
                progress(self.cache, job_id, "done", images=[f"/images/{job_id}/0.webp"], seed=job.seed, gen_ms=elapsed())

    def run(self) -> None:
        self.db.initialize()
        self.create_group()
        stop = threading.Event()

        def pulse() -> None:
            while not stop.is_set():
                try:
                    self.cache.set(HEARTBEAT, self.name, ex=10)
                    self.cache.set(ALIVE + self.name, 1, ex=10)
                except RedisError:
                    logger.warning("Could not refresh worker heartbeat")
                stop.wait(5)

        heartbeat = threading.Thread(target=pulse, name="worker-heartbeat", daemon=True)
        heartbeat.start()
        logger.info("Worker %s ready", self.name)
        try:
            while True:
                try:
                    self.recover()
                    self.consume_once()
                except RedisError:
                    logger.exception("Redis unavailable")
                    sleep(2)
        finally:
            stop.set()
            heartbeat.join()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model = None
    pipeline = None

    def get_pipeline(model_id: str) -> Pipeline:
        nonlocal model, pipeline
        if pipeline is None or model_id != model:
            pipeline = None
            pipeline = load(model_id, external_safety_check=True)
            model = model_id
        return pipeline

    get_pipeline(JobRequest.model_fields["model"].default)  # warm the default model before taking jobs
    with redis_client(socket_timeout=7) as cache:
        worker = Worker(Database(), cache, get_pipeline, load_checker())
        try:
            worker.run()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
