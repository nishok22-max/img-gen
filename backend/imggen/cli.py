import argparse
import logging
import secrets
import tempfile
from pathlib import Path

from .pipeline import MODELS, Params, load, save_webp


OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "images"


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Generate a WebP image on a CUDA GPU.")
    parser.add_argument("prompt", help="image description (1–1000 characters)")
    parser.add_argument("--model", choices=MODELS, default="sd-turbo")
    parser.add_argument("--size", default="512x512", help="image size as WIDTHxHEIGHT")
    parser.add_argument("--steps", type=int, help="defaults to the selected model's step count")
    parser.add_argument("--seed", type=int, help="unsigned 32-bit seed (random by default)")
    parser.add_argument("--reference", type=Path, help="starting image for image-to-image generation")
    parser.add_argument("--strength", type=float, help="fraction of steps used to modify the reference (default: 0.25)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    args.prompt = args.prompt.strip()
    if not 1 <= len(args.prompt) <= 1000:
        parser.error("prompt must contain 1–1000 characters")

    model = MODELS[args.model]
    sizes = {f"{width}x{height}": (width, height) for width, height in model["sizes"]}
    if args.size not in sizes:
        parser.error(f"size must be one of {', '.join(sizes)}")
    args.width, args.height = sizes[args.size]
    if args.steps is None:
        args.steps = model["default_steps"]
    if not model["min_steps"] <= args.steps <= model["max_steps"]:
        parser.error(f"{args.model} requires {model['min_steps']}–{model['max_steps']} steps")
    if args.seed is None:
        args.seed = secrets.randbits(32)
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    if args.strength is not None and args.reference is None:
        parser.error("--strength requires --reference")
    if args.reference is not None:
        if args.strength is None:
            args.strength = 0.25
        if not 0 < args.strength <= 1 or args.steps * args.strength < 1:
            parser.error("--strength must be in (0, 1] and --steps times --strength must be at least 1")
    return args


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("Loading %s on CUDA", args.model)

    def show_step(step: int, total: int) -> None:
        logging.info("step=%d/%d", step, total)

    try:
        reference = None
        if args.reference is not None:
            from PIL import Image, ImageOps

            with Image.open(args.reference) as source:
                reference = ImageOps.pad(
                    ImageOps.exif_transpose(source).convert("RGB"),
                    (args.width, args.height),
                    Image.Resampling.LANCZOS,
                    color="black",
                )
            logging.info("reference=%s strength=%s", args.reference, args.strength)

        pipeline = load(args.model, image_to_image=reference is not None)
        logging.info(
            "model=%s size=%s steps=%d seed=%d", args.model, args.size, args.steps, args.seed
        )
        params = Params(args.prompt, args.width, args.height, args.steps, args.seed)
        if reference is None:
            image, = pipeline.generate(params, show_step)
        else:
            image, = pipeline.generate(params, show_step, reference=reference, strength=args.strength)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="imggen-", dir=args.output_dir.resolve()))
        image_path = run_dir / "0.webp"
        thumb_path = run_dir / "0_thumb.webp"
        save_webp(image, image_path, thumb_path)
    except (OSError, RuntimeError, ValueError) as exc:
        logging.error("Generation failed: %s", exc)
        return 1
    print(image_path)
    print(thumb_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
