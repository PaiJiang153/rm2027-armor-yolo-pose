"""Synthetic, CPU-only regression tests for the non-destructive V3 corrections."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import prepare_v3 as v3

POINTS = (480, 540, 480, 810, 960, 810, 960, 540)
EXPECTED = (
    "0 0.375000 0.625000 0.250000 0.250000 "
    "0.250000 0.500000 2 0.250000 0.750000 2 0.500000 0.750000 2 0.500000 0.500000 2"
)


def digest(line):
    return hashlib.sha256(line.encode()).hexdigest()


def correction(line, points=POINTS):
    fields = ("tlx", "tly", "blx", "bly", "brx", "bry", "trx", "try")
    return dict(zip(fields, map(str, points)), replace_line=str(line))


class LabelTests(unittest.TestCase):
    def test_errata_refer_to_frozen_v3_file(self):
        lines = ["incomplete", "duplicate"]
        file_hash = digest("\n".join(lines) + "\n")
        rows = [
            {**correction(0), "action": "add", "line": "0", "sha256": file_hash},
            {**correction(1), "action": "replace", "line": "1", "sha256": file_hash},
            {"action": "drop", "line": "2", "sha256": file_hash},
        ]
        self.assertEqual(v3.apply_errata(lines, rows, 0), [EXPECTED, EXPECTED])
        self.assertEqual(lines, ["incomplete", "duplicate"])
        with self.assertRaisesRegex(ValueError, "Stale"):
            v3.apply_errata(lines[::-1], rows, 0)

    def test_errata_reject_conflicts_and_invalid_actions(self):
        row = {"action": "drop", "line": "1", "sha256": digest(EXPECTED + "\n")}
        for bad in (row, {**row, "action": "add"}, {**row, "action": "remove"}, {**row, "line": "2"}):
            with self.subTest(row=bad), self.assertRaises(ValueError):
                v3.apply_errata([EXPECTED], [row, bad], 0)

    def test_remove_replace_and_append_preserve_source_indices(self):
        lines = ["old", "unwanted", "keep"]
        changes = [correction(1), correction(0, tuple(n + 12 for n in POINTS))]
        actual = v3.clean_labels(lines, {2: digest("unwanted")}, changes, 0)
        self.assertEqual(lines, ["old", "unwanted", "keep"])
        self.assertEqual(actual[:2], [EXPECTED, "keep"])
        self.assertEqual(len(actual), 3)
        self.assertEqual(actual[2].split()[5], "0.256250")

    def test_stale_or_out_of_range_removal(self):
        for index, expected in ((1, "different"), (0, EXPECTED), (2, EXPECTED), (-1, EXPECTED)):
            with self.subTest(index=index), self.assertRaises(ValueError):
                v3.clean_labels([EXPECTED], {index: digest(expected)}, [], 0)

    def test_reject_conflicting_or_out_of_range_replacement(self):
        for index in (1, 2, -1):
            with self.subTest(index=index), self.assertRaises(ValueError):
                v3.clean_labels([EXPECTED], {1: digest(EXPECTED)}, [correction(index)], 0)

    def test_replacements_cannot_target_appends_or_repeat_a_source_line(self):
        for indices in ((0, 2), (1, 1)):
            original = ["source"]
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "Invalid replacement"):
                v3.clean_labels(original, {}, [correction(n) for n in indices], 0)
            self.assertEqual(original, ["source"])

    def test_invalid_corners(self):
        for points in (
            (-1, *POINTS[1:]),
            (*POINTS[:4], 1920, *POINTS[5:]),
            (*POINTS[:5], 1080, *POINTS[6:]),
            (float("nan"), *POINTS[1:]),
            (480, 540) * 4,  # zero area
            (480, 540, 960, 540, 960, 810, 480, 810),  # wrong orientation
            (480, 540, 960, 810, 480, 810, 960, 540),  # self-intersection
        ):
            with self.subTest(points=points), self.assertRaises(ValueError):
                v3.clean_labels([EXPECTED], {}, [correction(0, points)], 0)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.src = Path(work.name) / "source"
        self.out = Path(work.name) / "result"
        self.tables = {"manifest.csv": [], "v3_review.csv": [], "v3_corners.csv": []}
        for split, group in (("train", "train01"), ("val", "heldout02")):
            filename = f"B1_{group}_f000001.jpg"
            self.tables["manifest.csv"].append(
                {
                    "filename": filename,
                    "cls_id": "0",
                    "video_group": group,
                    "needs_review": "0",
                    "n_dets": "1",
                }
            )
            img = self.src / "images" / split / filename
            label = self.src / "labels" / split / (img.stem + ".txt")
            for path in (img, label):
                path.parent.mkdir(parents=True)
            img.touch()
            label.write_text(EXPECTED + "\n")
            if split == "train":
                self.img, self.label = img, label

    def build(self, backgrounds=False, shape=(1080, 1920, 3)):
        # No project data or repo manifests are read. imwrite only targets the temporary output.
        image = np.zeros(shape, np.uint8) if shape else None
        with (
            patch.object(v3, "read_rows", side_effect=lambda p: self.tables[p.name]),
            patch.object(v3.cv2, "imread", return_value=image),
        ):
            v3.build(self.src, self.out, backgrounds=backgrounds)

    def test_output_is_separate_and_backgrounds_only_use_train(self):
        self.tables["v3_corners.csv"].append(dict(correction(0), image=self.img.name, split="train"))
        self.build(backgrounds=True)
        report = json.loads((self.out / "review.json").read_text())
        self.assertEqual(report["stats"]["train"]["labels"], 2)
        self.assertEqual(report["stats"]["train"]["background_crops"], 1)
        self.assertEqual(report["stats"]["val"]["images"], 1)
        bg = report["backgrounds"][0]
        self.assertEqual(bg["source"], self.img.name)
        self.assertTrue((self.out / "images/train" / bg["file"]).is_file())
        self.assertEqual((self.out / "labels/train" / Path(bg["file"]).with_suffix(".txt")).read_text(), "")
        self.assertEqual(self.label.read_text(), EXPECTED + "\n")
        with self.assertRaises(FileExistsError):
            self.build()

    def test_veto_empty_frame_after_last_label_dropped(self):
        self.tables["v3_review.csv"].append(
            {"split": "train", "image": self.img.name, "line": "1", "sha256": digest(EXPECTED)}
        )
        with self.assertRaisesRegex(ValueError, "empty frame"):
            self.build()
        self.assertFalse(self.out.exists())
        self.assertEqual(self.label.read_text(), EXPECTED + "\n")

    def test_veto_overlapping_source_video(self):
        self.tables["manifest.csv"][1]["video_group"] = "train01"
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.out.exists())

    def test_veto_unknown_review_and_mismatched_image_size(self):
        row = dict(correction(0), image="absent.jpg", split="train")
        self.tables["v3_corners.csv"].append(row)
        with self.assertRaises(ValueError):
            self.build()
        row["image"] = self.img.name
        with self.assertRaises(ValueError):
            self.build(shape=(720, 1280, 3))
        self.assertFalse(self.out.exists())

    def test_unreadable_background_source(self):
        with self.assertRaisesRegex(ValueError, "image dimensions"):
            self.build(backgrounds=True, shape=None)
        self.assertFalse(self.out.exists())

    def test_reject_foreground_in_background_crop(self):
        self.label.write_text(EXPECTED.replace("0.500000 2", "0.100000 2", 1))
        with self.assertRaisesRegex(ValueError, "negative crop"):
            self.build(backgrounds=True)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
