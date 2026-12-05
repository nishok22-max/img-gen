import logging
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
    from PIL.Image import Image


MODELS = tomllib.loads(
    (Path(__file__).resolve().parents[1] / "models.toml").read_text(encoding="utf-8")
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Params:
    prompt: str
    width: int
    height: int
    steps: int
    seed: int
    cfg: float | None = None
    negative: str = ""


class Pipeline:
    def __init__(
        self, pipeline: "StableDiffusionPipeline | StableDiffusionImg2ImgPipeline", guidance_scale: float
    ):
        self._pipeline = pipeline
        self._guidance_scale = guidance_scale
        self._img2img: "Pipeline | None" = None

    def img2img(self) -> "Pipeline":
        """The same loaded weights as an image-to-image pipeline: no extra GPU memory."""
        if self._img2img is None:
            from diffusers import AutoPipelineForImage2Image

            self._img2img = Pipeline(AutoPipelineForImage2Image.from_pipe(self._pipeline), self._guidance_scale)
        return self._img2img

    def generate(
        self,
        params: Params,
        on_step: Callable[[int, int], None] | None = None,
        *,
        reference: "Image | None" = None,
        strength: float = 0.25,
    ) -> list["Image"]:
        import torch

        options = {"width": params.width, "height": params.height}
        total_steps = params.steps
        if reference is not None:
            options = {"image": reference, "strength": strength}
            total_steps = int(params.steps * strength)

        def step_end(_pipeline, index, _timestep, tensors):
            if on_step is not None:
                on_step(index + 1, total_steps)
            return tensors

        generator = torch.Generator(device="cuda").manual_seed(params.seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        result = self._pipeline(
            prompt=params.prompt,
            num_inference_steps=params.steps,
            guidance_scale=self._guidance_scale if params.cfg is None else params.cfg,
            negative_prompt=params.negative or None,
            generator=generator,
            callback_on_step_end=step_end if on_step else None,
            **options,
        )
        torch.cuda.synchronize()
        gen_ms = (perf_counter() - started) * 1000
        peak_bytes = torch.cuda.max_memory_allocated()
        logger.info(
            "gen_ms=%.1f vram_peak_mb=%.1f vram_peak_mib=%.1f",
            gen_ms,
            peak_bytes / 1_000_000,
            peak_bytes / 2**20,
        )
        return result.images


def load(
    model_id: str, *, image_to_image: bool = False, external_safety_check: bool = False
) -> Pipeline:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and PyTorch CUDA wheel.")

    from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

    model = MODELS[model_id]
    loader = AutoPipelineForImage2Image if image_to_image else AutoPipelineForText2Image
    safety = {"safety_checker": None, "requires_safety_checker": False} if external_safety_check else {}
    pipeline = loader.from_pretrained(
        model["repo"],
        variant=model["variant"],
        torch_dtype=torch.float16,
        use_safetensors=True,
        **safety,
    ).to("cuda")
    pipeline.enable_attention_slicing()
    pipeline.enable_vae_slicing()
    pipeline.set_progress_bar_config(disable=True)
    warmup = {"width": 256, "height": 256}
    if image_to_image:
        from PIL import Image

        warmup = {"image": Image.new("RGB", (256, 256)), "strength": 1.0}
    pipeline(
        prompt="warmup",
        num_inference_steps=1,
        guidance_scale=model["guidance_scale"],
        output_type="np",
        **warmup,
    )
    torch.cuda.synchronize()
    return Pipeline(pipeline, model["guidance_scale"])


TILE = 512
OVERLAP = 128
UPSCALE_STEPS = 5
UPSCALE_STRENGTH = 0.4  # 2 of 5 denoise steps: sharp new detail, same composition


def tile_starts(length: int) -> list[int]:
    """Tile offsets along one side; the last tile is pushed back to end exactly at the edge."""
    if length <= TILE:
        return [0]
    stride = TILE - OVERLAP
    starts = list(range(0, length - TILE, stride))
    return starts + [length - TILE]


def tile_count(size: tuple[int, int]) -> int:
    return len(tile_starts(size[0])) * len(tile_starts(size[1]))


def upscale(
    image: "Image",
    size: tuple[int, int],
    redraw: Callable[["Image", int], "Image"],
    on_tile: Callable[[int, int], None] | None = None,
) -> "Image":
    """Lanczos-enlarge, redraw in overlapping 512 px tiles, and feather the tiles back together."""
    import numpy as np
    from PIL import Image

    width, height = size
    base = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    tiles = [(x, y) for y in tile_starts(height) for x in tile_starts(width)]
    # Weight ramps up across the overlap so neighbouring tiles cross-fade; never zero, so the
    # outer border (covered by one tile only) still divides cleanly.
    ramp = np.minimum(np.arange(1, TILE + 1), np.arange(TILE, 0, -1)) / OVERLAP
    ramp = np.clip(ramp, 1 / OVERLAP, 1).astype(np.float32)
    weight = np.outer(ramp, ramp)[..., None]
    total = np.zeros((height, width, 3), np.float32)
    weights = np.zeros((height, width, 1), np.float32)
    for n, (x, y) in enumerate(tiles):
        box = (x, y, min(x + TILE, width), min(y + TILE, height))
        tile = base.crop(box)
        drawn = np.asarray(redraw(tile, n).convert("RGB").resize(tile.size), np.float32)
        w = weight[: drawn.shape[0], : drawn.shape[1]]
        total[box[1]:box[3], box[0]:box[2]] += drawn * w
        weights[box[1]:box[3], box[0]:box[2]] += w
        if on_tile is not None:
            on_tile(n + 1, len(tiles))
    return Image.fromarray(np.clip(total / weights + 0.5, 0, 255).astype(np.uint8))


def save_webp(image: "Image", full_path: Path, thumb_path: Path) -> None:
    image.save(full_path, quality=90)
    thumbnail = image.copy()
    thumbnail.thumbnail((256, 256))
    thumbnail.save(thumb_path, quality=90)
