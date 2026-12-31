"""Evaluate the deployed detector with tiny, synthetic examples."""

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_v3 import match, read_predictions, score, training_probe

HEADER = [
    "file",
    "width",
    "height",
    "detect_ms",
    "n",
    "color",
    "name",
    "conf",
    "x",
    "y",
    "w",
    "h",
    "tlx",
    "tly",
    "blx",
    "bly",
    "brx",
    "bry",
    "trx",
    "try",
]
FRONT = "0 0.4 0.4 0.4 0.4 0.2 0.2 2 0.2 0.6 2 0.6 0.6 2 0.6 0.2 2"
SIDE = "5 0.75 0.4 0.1 0.4 0.7 0.2 2 0.7 0.6 2 0.8 0.6 2 0.8 0.2 2"
ONE = ["blue", "one", 0.8, 20, 20, 40, 40, 20, 20, 20, 60, 60, 60, 60, 20]
UNKNOWN = ["red", "not_armor", 0.7, 70, 20, 10, 40, 70, 20, 70, 60, 80, 60, 80, 20]


class ScoringTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.csv = self.root / "test.csv"
        for folder in ("images", "labels"):
            (self.root / folder / "val").mkdir(parents=True)
        (self.root / "images/val/a.jpg").touch()
        (self.root / "labels/val/a.txt").write_text(FRONT + "\n" + SIDE + "\n")

    def record(self, *preds):
        with self.csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            for pred in preds or [[]]:
                writer.writerow(["a.jpg", 100, 100, 6, len(preds), *(pred or [""] * 15)])

    def test_one_to_one_and_inclusive_threshold(self):
        boxes = [(0, 0, 2, 1), (0, 0, 3, 1)]
        self.assertEqual(match(boxes, [(0, 0, 1, 1)], 0.5), {0: (0, 0.5)})
        self.assertFalse(match(boxes, [(0, 0, 1, 1)], 0.7))

    def test_side_accepted_without_digit_and_duplicate_is_extra(self):
        self.record(ONE, ONE, UNKNOWN)
        review = []
        result, details = score(self.root, self.csv, 0.5, review=review)
        self.assertEqual(review, [["a.jpg", "B1", 1, 20, 20, 40, 40]])
        self.assertEqual(result["unmatched_with_id"], 1)
        self.assertEqual([d["outcome"] for d in details], ["correct", "unknown"])
        self.assertEqual(result["by_class"]["R3"]["side_color_loc"], 1)
        self.assertEqual(result["front_id_ok"], 1)
        self.assertEqual(result["corner_p95_px640"], 0)
        self.assertEqual(result["unmatched_predictions"], 1)
        self.assertEqual(result["color_loc"], 2)
        self.assertEqual(
            training_probe({"a.jpg": (0.4, 0.4, 0.4, 0.4)}, self.csv),
            {"regions": 1, "matched": 1, "identified": 1},
        )

    def test_unknown_front_and_incorrect_color(self):
        self.record(["blue", "not_armor", *ONE[2:]], ["blue", "three", *UNKNOWN[2:]])
        result, details = score(self.root, self.csv, 0.5)
        self.assertEqual([d["outcome"] for d in details], ["unknown", "color"])
        self.assertEqual(result["color_loc"], 1)
        self.assertEqual(result["front_id_ok"], 0)
        self.assertEqual(result["side_color_loc"], 0)

    def test_empty_predictions_count_as_misses_and_missing_frame_fails(self):
        self.record()
        result, details = score(self.root, self.csv, 0.5)
        self.assertEqual([d["outcome"] for d in details], ["miss", "miss"])
        self.assertEqual(result["gt"], 2)
        self.assertIsNone(result["corner_p95_px640"])
        with self.assertRaisesRegex(ValueError, "missing"):
            list(read_predictions(self.csv, ["a.jpg", "b.jpg"]))

    def test_invalid_geometry(self):
        self.record([*ONE[:4], float("nan"), *ONE[5:]])
        with self.assertRaisesRegex(ValueError, "geometry"):
            score(self.root, self.csv, 0.5)
