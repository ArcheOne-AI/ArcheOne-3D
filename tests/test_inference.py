"""Lightweight checks for the single-image CLI; no model weights required."""

import sys
import tempfile
import unittest
from pathlib import Path
import json

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import inference


class InferenceTests(unittest.TestCase):
    def test_task_slots(self):
        for task in inference.TASKS:
            for mode in ("wo_depth", "with_depth"):
                with self.subTest(task=task, mode=mode):
                    messages = inference.task_messages(task, mode, np.eye(3).tolist(), "chair")
                    text = messages[-1]["content"]
                    self.assertEqual(text.count("<image>"), 1)
                    self.assertEqual(text.count("<depth>"), int(mode == "with_depth"))
                    self.assertEqual(text.count("<bbox>"), int(task == "box"))
                    self.assertEqual(text.count("<point>"), int(task == "point"))

    def test_locate_all_matches_bare_all_prompt(self):
        k = np.eye(3).tolist()
        target = "all cups within 1 meter of the blue bowl"
        for mode in ("wo_depth", "with_depth"):
            expected = inference.task_messages("natural_language", mode, k, target)
            self.assertIn("all matching entries", expected[-1]["content"])
            for prefix in ("Locate ", "locate "):
                with self.subTest(mode=mode, prefix=prefix):
                    actual = inference.task_messages("natural_language", mode, k, prefix + target)
                    self.assertEqual(actual, expected)

    def test_single_target_with_all_in_description(self):
        prompt = "the cup closest to all the plates"
        messages = inference.task_messages("natural_language", "wo_depth", np.eye(3).tolist(), prompt)
        self.assertIn("exactly one object", messages[-1]["content"])

    def test_release_examples(self):
        rows = json.loads(inference.EXAMPLES.read_text())
        self.assertEqual({r["type"] for r in rows}, set(range(4)))
        self.assertEqual(len({r["image"] for r in rows}), 7)
        for row in rows:
            with Image.open(inference.EXAMPLES.parent / row["image"]) as im:
                inference.check_depth(inference.EXAMPLES.parent / row["depth"], im.size)
                prompt, coords = inference.parse_prompt(inference.TASK_IDS[row["type"]], row["prompt"], im.size)
                messages = inference.task_messages(inference.TASK_IDS[row["type"]], "with_depth", np.eye(3).tolist(), prompt)
                self.assertEqual([m["role"] for m in messages], ["system", "user"])
                self.assertIn("bbox_3d", messages[0]["content"])
                self.assertIn("Please format your answer", messages[1]["content"])
                if coords is None:
                    self.assertIn(prompt, messages[1]["content"])

    def test_pixel_prompt(self):
        self.assertEqual(inference.parse_prompt("point", "[99, 49]", (100, 50)), ("", [99, 49]))
        for task, bad in [("point", "[49, 99]"), ("box", "[5,5,2,8]"), ("label", " ")]:
            with self.assertRaises(ValueError):
                inference.parse_prompt(task, bad, (100, 50))

    def test_result_media_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            image = base / "demo" / "image.jpg"
            run = base / "output" / "run"
            run.mkdir(parents=True)
            image.parent.mkdir()
            image.touch()
            reference = inference.result_reference(image, run)
            self.assertFalse(Path(reference).is_absolute())
            self.assertTrue((run / reference).samefile(image))

    def test_depth_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "depth.npz"
            np.savez(path, depth=np.zeros((24, 32), dtype=np.uint16))
            inference.check_depth(path, (32, 24))
            with self.assertRaises(ValueError):
                inference.check_depth(path, (24, 32))

    def test_overlay(self):
        image = Image.new("RGB", (128, 96))
        k = np.array([[100, 0, 64], [0, 100, 48], [0, 0, 1]])
        for z, visible in [(4, True), (-4, False)]:
            box = {"bbox_3d": [0, 0, z, 2, 1, 1, 0, 0.15, 0], "label": "chair"}
            result = inference.draw_boxes(image, [box], k)
            self.assertEqual(bool(np.asarray(result).any()), visible)
        self.assertFalse(np.asarray(image).any())


if __name__ == "__main__":
    unittest.main()
