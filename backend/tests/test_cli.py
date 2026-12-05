import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from imggen import cli


class CliTest(unittest.TestCase):
    def test_input_uses_model_limits_and_preserves_zero_seed(self):
        args = cli.parse_args(["a red fox", "--model", "sd-turbo", "--seed", "0"])
        self.assertEqual((args.width, args.height, args.steps, args.seed), (512, 512, 4, 0))

        for invalid in [
            [" "],
            ["a red fox", "--size", "768x768"],
            ["a red fox", "--steps", "9"],
            ["a red fox", "--seed", "-1"],
            ["a red fox", "--strength", "0.25"],
            ["a red fox", "--reference", "input.png", "--strength", "0.1"],
        ]:
            with self.subTest(invalid=invalid), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    cli.parse_args(invalid)
                self.assertEqual(error.exception.code, 2)

    def test_cli_saves_full_image_and_aspect_preserving_thumbnail(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            argv = ["imggen", "a red fox", "--size", "768x512", "--output-dir", directory]
            output = io.StringIO()
            with patch.object(sys, "argv", argv), patch.object(cli, "load") as load:
                load.return_value.generate.return_value = [Image.new("RGB", (768, 512))]
                with contextlib.redirect_stdout(output):
                    self.assertEqual(cli.main(), 0)

            full_path, thumb_path = map(Path, output.getvalue().splitlines())
            self.assertEqual(full_path.parent.parent, Path(directory))
            with Image.open(full_path) as full, Image.open(thumb_path) as thumb:
                self.assertEqual((full.format, full.size), ("WEBP", (768, 512)))
                self.assertEqual((thumb.format, thumb.size), ("WEBP", (256, 171)))

    def test_cli_pads_reference_without_stretching_and_forwards_strength(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.png"
            Image.new("RGB", (800, 400), "white").save(reference)
            argv = [
                "imggen", "fight scene", "--reference", str(reference),
                "--strength", "0.5", "--size", "768x512", "--output-dir", directory,
            ]
            with patch.object(sys, "argv", argv), patch.object(cli, "load") as load:
                load.return_value.generate.return_value = [Image.new("RGB", (768, 512))]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(), 0)

            load.assert_called_once_with("sd-turbo", image_to_image=True)
            options = load.return_value.generate.call_args.kwargs
            self.assertEqual(options["strength"], 0.5)
            self.assertEqual(options["reference"].size, (768, 512))
            self.assertEqual(options["reference"].getbbox(), (0, 64, 768, 448))
