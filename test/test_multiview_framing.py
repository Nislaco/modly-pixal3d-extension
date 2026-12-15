"""Focused coverage of the multi-view framing preflight and 1.1 square frame."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from generator import Pixal3DGenerator
from pixal3d_extension.multiview_images import (
    _decode,
    _stage_framed_pngs,
    preflight_multiview_views,
    run_multiview_from_images,
)


def rgba_view(size, subject, color=(200, 30, 40, 255)):
    """Return PNG bytes with a transparent background and one opaque subject box."""
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    box = (subject[0], subject[1], subject[0] + subject[2], subject[1] + subject[3])
    image.paste(Image.new("RGBA", (subject[2], subject[3]), color), box[:2])
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def rgb_view(size, subject, background=(250, 250, 250), color=(20, 90, 30)):
    """Return opaque PNG bytes with a plain border color and one subject box."""
    image = Image.new("RGB", size, background)
    image.paste(Image.new("RGB", (subject[2], subject[3]), color), subject[:2])
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


class MultiviewFramingTests(unittest.TestCase):
    def test_preflight_warns_for_non_square_and_small_subject_views(self):
        # 320x240 view with a 64x80 subject: not square, and the subject fills 25%.
        view = _decode(rgba_view((320, 240), (100, 60, 64, 80)), "view 1")
        report = preflight_multiview_views([view])
        self.assertEqual(report["frame"], {"width": 1024, "height": 1024, "margin": 1.1})
        self.assertEqual(report["views"][0]["subjectBox"], [100, 60, 164, 140])
        self.assertAlmostEqual(report["views"][0]["subjectFill"], 0.25)
        self.assertIn("view 1 is 320x240, not square", report["warnings"])
        self.assertIn(
            "view 1 subject fills 25% of the frame (below 60%)", report["warnings"],
        )
        self.assertEqual(len(report["warnings"]), 2)

        # A square view whose subject fills 90% of the frame passes without warnings.
        good = _decode(rgba_view((256, 256), (13, 13, 230, 230)), "view 1")
        self.assertEqual(preflight_multiview_views([good])["warnings"], [])

        # Declared roles name the view in the warning; an opaque view uses its border color.
        opaque = _decode(rgb_view((256, 192), (48, 36, 64, 64)), "view 1")
        roles = [{"slot": 1, "handle": "image", "role": "front", "azimuthDegrees": 0}]
        report = preflight_multiview_views([opaque], roles)
        self.assertIn("view 1 (front) is 256x192, not square", report["warnings"])
        self.assertIn(
            "view 1 (front) subject fills 25% of the frame (below 60%)",
            report["warnings"],
        )

    def test_staged_views_are_padded_and_centered_into_a_square_1p1_frame(self):
        images = [
            _decode(rgba_view((320, 240), (100, 60, 64, 80)), "view 1"),
            _decode(rgb_view((256, 192), (48, 36, 64, 64)), "view 2"),
        ]
        report = preflight_multiview_views(images)
        with tempfile.TemporaryDirectory() as directory:
            paths = _stage_framed_pngs(images, report, Path(directory))
            self.assertEqual([path.name for path in paths], ["0000.png", "0001.png"])

            with Image.open(paths[0]) as framed:
                self.assertEqual(framed.size, (1024, 1024))
                self.assertEqual(framed.mode, "RGBA")
                self.assertEqual(framed.getpixel((0, 0)), (0, 0, 0, 0))
                # The 64x80 subject scales to fill 1024/1.1 = 931 px along its long side.
                self.assertEqual(framed.getchannel("A").getbbox(), (139, 46, 884, 977))
                self.assertEqual(framed.getpixel((512, 512)), (200, 30, 40, 255))

            with Image.open(paths[1]) as framed:
                self.assertEqual(framed.size, (1024, 1024))
                self.assertEqual(framed.mode, "RGB")
                self.assertEqual(framed.getpixel((0, 0)), (0, 0, 0))
                self.assertEqual(framed.getpixel((512, 512)), (20, 90, 30))
                # The 64x64 subject scales to 931x931 px and is centered.
                self.assertEqual(framed.getbbox(), (46, 46, 977, 977))

    def test_run_reports_preflight_warnings_and_stages_framed_views(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            inputs = workspace / "Workflows" / "inputs"
            inputs.mkdir(parents=True)
            second = inputs / "left.png"
            second.write_bytes(rgba_view((320, 240), (100, 60, 64, 80), (30, 120, 200, 255)))
            observed = {}
            progress = []

            def calibrated(**kwargs):
                staging = Path(kwargs["scene_manifest_path"]).parent
                observed["manifest"] = json.loads(
                    Path(kwargs["scene_manifest_path"]).read_text()
                )
                observed["frames"] = [
                    Image.open(staging / f"000{index}.png").size for index in range(2)
                ]
                return workspace / "Workflows" / "result.glb"

            with patch("pixal3d_extension.multiview.run_multiview", side_effect=calibrated):
                run_multiview_from_images(
                    primary_image_bytes=rgba_view((320, 240), (100, 60, 64, 80)),
                    extra_image_paths=[str(second)],
                    workspace_dir=workspace, output_dir=workspace / "Workflows",
                    da3_root=None, mv_root=root / "mv", base_root=root / "base",
                    naf_path=root / "naf.pth",
                    params={"view_layout": "declared_roles", "image_role": "front",
                            "image_2_role": "left"},
                    progress_cb=lambda pct, message="": progress.append((pct, message)),
                )

            self.assertEqual(observed["frames"], [(1024, 1024), (1024, 1024)])
            provenance = observed["manifest"]["provenance"]
            self.assertEqual(provenance["viewFraming"]["frame"]["margin"], 1.1)
            self.assertEqual(
                provenance["viewFraming"]["warnings"],
                [
                    "view 1 (front) is 320x240, not square",
                    "view 1 (front) subject fills 25% of the frame (below 60%)",
                    "view 2 (left) is 320x240, not square",
                    "view 2 (left) subject fills 25% of the frame (below 60%)",
                ],
            )
            warnings = [message for _pct, message in progress if "preflight" in message]
            self.assertEqual(len(warnings), 1)
            self.assertTrue(warnings[0].startswith("View preflight warning: "))
            self.assertIn("view 1 (front) is 320x240, not square", warnings[0])
            self.assertIn("view 2 (left) subject fills 25% of the frame", warnings[0])

    def test_preflight_warns_before_different_view_sizes_stop_the_run(self):
        expected = (
            "View preflight warning: views differ in size (view 1 is 1024x1024, view 2 is 1280x1024); "
            "all views must have the same width and height"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            inputs = workspace / "Workflows" / "inputs"
            inputs.mkdir(parents=True)
            second = inputs / "left.png"
            second.write_bytes(rgba_view((1280, 1024), (100, 60, 64, 80), (30, 120, 200, 255)))
            primary = rgba_view((1024, 1024), (100, 60, 64, 80))
            params = {"view_layout": "declared_roles", "image_role": "front", "image_2_role": "left"}

            progress = []
            with self.assertRaisesRegex(ValueError, "matching dimensions"):
                run_multiview_from_images(
                    primary_image_bytes=primary, extra_image_paths=[str(second)],
                    workspace_dir=workspace, output_dir=workspace / "Workflows",
                    da3_root=None, mv_root=root / "mv", base_root=root / "base",
                    naf_path=root / "naf.pth", params=params,
                    progress_cb=lambda pct, message="": progress.append((pct, message)),
                )
            self.assertEqual(progress, [(1, expected)])

            # The generator validates the inputs first; it must pass the same warning to the user.
            generator = Pixal3DGenerator(root / "models")
            generator.workspace_dir = workspace
            generator.MODEL_NODE_ID = "generate-mv"
            progress = []
            with self.assertRaisesRegex(ValueError, "matching dimensions"):
                generator.generate(
                    primary, {**params, "extra_image_paths": [str(second)]},
                    progress_cb=lambda pct, message="": progress.append((pct, message)),
                )
            self.assertEqual(progress, [(1, expected)])


if __name__ == "__main__":
    unittest.main()
