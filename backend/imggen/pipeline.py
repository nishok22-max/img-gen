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


def save_webp(image: "Image", full_path: Path, thumb_path: Path) -> None:
    image.save(full_path, quality=90)
    thumbnail = image.copy()
    thumbnail.thumbnail((256, 256))
    thumbnail.save(thumb_path, quality=90)
