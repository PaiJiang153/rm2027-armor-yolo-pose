"""CPU-only deployment checks. Run from the repo: python -m unittest discover -s tests."""

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from scripts import build_rdkx5_bpu as rdk
from scripts import calibration as cal
from scripts import quantize_openvino_int8 as quant
from scripts.rdkx5_bpu_infer import decode_bpu_9heads


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ds = Path(tmp.name) / "dataset_pose"
        self.out = Path(tmp.name) / "calib"
        self.train = self.ds / "images/train"
        self.val = self.ds / "images/val"
        self.labels = self.ds / "labels/train"
        for p in (self.train, self.val, self.labels):
            p.mkdir(parents=True)
        jpg = cv2.imencode(".jpg", np.full((9, 16, 3), (160, 90, 20), np.uint8))[1].tobytes()
        for cls, name in enumerate(cal.CLASSES):
            for i in range(12):
                stem = f"{name}_{cls}src{i % 2}_f{i:06d}"
                (self.train / (stem + ".jpg")).write_bytes(jpg)
                (self.labels / (stem + ".txt")).write_text(f"{cls} 0.5 0.5 1 1\n")
            (self.val / f"{name}_{cls}val_f000001.jpg").write_bytes(jpg)
        for stem in ("B1_negative_f000024", "B1_0src0_f000000_bg"):
            (self.train / (stem + ".jpg")).write_bytes(jpg)
            (self.labels / (stem + ".txt")).write_text("")

    def test_deterministic_stratification_and_reuse(self):
        original = cal.prepare_calibration(self.ds, self.out)
        self.assertEqual(cal.prepare_calibration(self.ds, self.out), original)
        manifest = json.loads((self.out / cal.MANIFEST).read_text())
        self.assertEqual(len(manifest["samples"]), 80)
        for n in (80, 64):
            images = cal.calibration_images(self.out, n, dataset=self.ds)
            self.assertEqual(
                Counter(p.name.split("_")[0] for p in images), {name: n // 8 for name in cal.CLASSES}
            )
            self.assertEqual(set(Counter(p.name.split("_")[1] for p in images).values()), {n // 16})
            self.assertTrue(
                all("val" not in p.name and "_bg" not in p.name and "negative" not in p.name for p in images)
            )
        img = cv2.imread(str(original[0]))
        self.assertEqual(img.shape, (640, 640, 3))
        self.assertGreater(img[1, 1, 0], 100)
        self.assertEqual(img[-1, -1, 0], 0)

    def test_wide_calibration_and_padding(self):
        size = {"width": 960, "height": 544}
        files = cal.prepare_calibration(self.ds, self.out, count=8, **size)
        self.assertEqual(files, cal.prepare_calibration(self.ds, self.out, count=8, **size))
        metadata = json.loads((self.out / cal.MANIFEST).read_text())
        self.assertEqual((metadata["width"], metadata["height"]), (960, 544))
        img = cv2.imread(str(files[0]))
        self.assertEqual(img.shape, (544, 960, 3))
        self.assertGreater(img[0, 0, 0], 100)
        self.assertGreater(img[538, 958, 0], 100)
        self.assertLess(img[543, 958, 0], 15)
        samples = quant.load_calib_dataset(self.out, self.ds, **size)
        self.assertEqual(samples[0].shape, (1, 3, 544, 960))
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            cal.prepare_calibration(self.ds, self.out, count=8)
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            quant.load_calib_dataset(self.out, self.ds)

    def test_version_one_is_640_only(self):
        files = cal.prepare_calibration(self.ds, self.out, count=8)
        path = self.out / cal.MANIFEST
        meta = json.loads(path.read_text())
        del meta["width"], meta["height"]
        meta["format"] = 1
        path.write_text(json.dumps(meta))
        self.assertEqual(files, cal.prepare_calibration(self.ds, self.out, count=8))
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            cal.prepare_calibration(self.ds, self.out, count=8, width=960, height=544)

    def test_image_shape_and_invalid_size(self):
        for w, h in ((-64, 32), (0, 32), (960, 540)):
            with self.assertRaisesRegex(ValueError, "positive multiples"):
                cal.prepare_calibration(self.ds, self.out, count=8, width=w, height=h)
        cal.prepare_calibration(self.ds, self.out, count=8)
        path = self.out / cal.MANIFEST
        meta = json.loads(path.read_text())
        meta.update(width=960, height=544)
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "readable 960x544"):
            cal.calibration_images(self.out, width=960, height=544)

    def test_quantization_requires_static_matching_shape(self):
        model = mock.Mock()
        model.inputs = ["images"]
        model.input.return_value = SimpleNamespace(
            partial_shape=SimpleNamespace(is_dynamic=False), shape=(1, 3, 544, 960)
        )
        x = SimpleNamespace(shape=(1, 3, 544, 960))
        quant.validate_model_input(model, [x])
        for shape in ((1, 3, 640, 640), (1, 3, 960, 544), (1, 544, 960, 3)):
            with self.assertRaisesRegex(ValueError, "shape"):
                quant.validate_model_input(model, [x, SimpleNamespace(shape=shape)])
        model.input.return_value.partial_shape.is_dynamic = True
        with self.assertRaisesRegex(ValueError, "static"):
            quant.validate_model_input(model, [x])

    def test_overlap_including_negatives_and_holdout(self):
        for split in ("val", "test"):
            image = self.ds / "images" / split / "B1_negative_f000025_bg.jpg"
            image.parent.mkdir(exist_ok=True)
            image.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                cal.prepare_calibration(self.ds, self.out)
            self.assertFalse(self.out.exists())
            image.unlink()

    def test_legacy_cache_never_used_or_overwritten(self):
        self.out.mkdir()
        legacy = self.out / "B1_0val_f000001.jpg"
        legacy.write_bytes(b"legacy")
        for func, args in [
            (cal.prepare_calibration, (self.ds, self.out)),
            (quant.load_calib_dataset, (self.out,)),
        ]:
            with self.assertRaisesRegex(ValueError, "calibration.json"):
                func(*args)
        self.assertEqual(legacy.read_bytes(), b"legacy")

    def test_tamper_and_dataset_changes(self):
        paths = cal.prepare_calibration(self.ds, self.out, count=8)
        with self.assertRaisesRegex(ValueError, "Need 8"):
            cal.calibration_images(self.out, count=64)
        (self.val / "B1_0src0_f000300.jpg").write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            cal.calibration_images(self.out, dataset=self.ds)
        paths[0].write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Invalid calibration frame"):
            quant.load_calib_dataset(self.out)

    def test_decode_scope_excludes_coordinate_math_but_not_trainable_heads(self):
        (pattern,) = quant.FLOAT_PATTERNS["decode"]
        for name in ("/model.23/dfl/conv/Conv", "/model.23/Sub_1", "/model.23/Div_1"):
            self.assertRegex(name, pattern)
        for name in (
            "/model.22/Conv",
            "/model.23/cv2.0/Conv",
            "/model.23/cv3.1/Conv",
            "/model.23/cv4.2/Conv",
        ):
            self.assertIsNone(re.fullmatch(pattern, name))

    def test_openvino_custom_output_and_no_overwrite(self):
        cal.prepare_calibration(self.ds, self.out, count=8)
        model = self.ds / "model.onnx"
        model.touch()
        out_dir = self.ds / "new_ir"
        argv = [
            "quantize",
            "--float-scope",
            "decode",
            "--onnx",
            str(model),
            "--out-dir",
            str(out_dir),
            "--calib-dir",
            str(self.out),
            "--dataset",
            str(self.ds),
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(quant, "export_fp16_and_int8") as export:
            out_dir.mkdir()
            quant.main()
            source, fp16, int8, samples = export.call_args.args
            self.assertEqual(export.call_args.kwargs["float_scope"], "decode")
            self.assertEqual(json.loads((out_dir / "quantization.json").read_text())["float_scope"], "decode")
            self.assertEqual(
                (source, fp16, int8), (model, out_dir / "openvino_fp16", out_dir / "openvino_int8")
            )
            self.assertEqual(len(samples), 8)
            self.assertEqual(samples[0].shape, (1, 3, 640, 640))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                quant.main()
            export.assert_called_once()

    def test_verify_only_keeps_balanced_rgb_without_mapper(self):
        cal.prepare_calibration(self.ds, self.out)
        model, dest = self.ds / "source.onnx", self.ds / "rdk"
        model.touch()
        argv = [
            "build",
            "--verify-only",
            "--dataset",
            str(self.ds),
            "--onnx",
            str(model),
            "--calib-dir",
            str(self.out),
            "--out-dir",
            str(dest),
        ]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(rdk, "build_bpu_9head_onnx", return_value=2),
            mock.patch.object(rdk, "verify_equivalence", return_value={"samples": 64}),
            mock.patch.object(rdk, "compile_x5_bin") as compiler,
            mock.patch.object(rdk.shutil, "which") as which,
        ):
            rdk.main()
            which.assert_not_called()
            compiler.assert_not_called()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                rdk.main()
        sources = json.loads((dest / "verification.json").read_text())["source_images"]
        self.assertEqual(set(sources.values()), set(json.loads((dest / cal.MANIFEST).read_text())["samples"]))
        self.assertEqual(Counter(p.split("_")[0] for p in sources.values()), {n: 8 for n in cal.CLASSES})
        rgb_files = list((dest / "calib_rgb").glob("*.rgb"))
        self.assertEqual({p.name for p in rgb_files}, set(sources))
        for path in rgb_files:
            bgr = cv2.imread(str(self.out / sources[path.name]))
            rgb = np.fromfile(path, dtype=np.uint8).reshape(640, 640, 3)
            self.assertTrue(np.array_equal(rgb, bgr[:, :, ::-1]))

    def test_verification_checks_later_tensors(self):
        self.out.mkdir()
        for n in range(2):
            np.zeros((640, 640, 3), np.uint8).tofile(self.out / f"{n}.rgb")
        ort, orig, split = mock.Mock(), mock.Mock(), mock.Mock()
        ort.InferenceSession.side_effect = [orig, split]
        split.get_outputs.return_value = [
            SimpleNamespace(name=n, shape=s) for _, n, s in rdk.make_raw_heads(2)
        ]
        decoded = np.zeros((1, 18, 8400), np.float32)
        orig.run.side_effect = [[decoded], [decoded + 1]]
        with (
            mock.patch.dict(sys.modules, {"onnxruntime": ort}),
            mock.patch.object(rdk, "decode_9heads_to_yolo", return_value=decoded),
            self.assertRaisesRegex(RuntimeError, "Numerical mismatch for 1.rgb"),
        ):
            rdk.verify_equivalence(Path("orig"), Path("split"), self.out, 2)


class DigitDecodeTests(unittest.TestCase):
    def infer(self, logits, width=1, classes=2, **params):
        outputs = []
        for _ in range(3):
            outputs.extend(
                [
                    np.zeros((1, 64, 1, 1), np.float32),
                    np.full((1, classes, 1, 1), -20, np.float32),
                    np.zeros((1, 12, 1, 1), np.float32),
                ]
            )
        outputs[1][0, 1, 0, 0] = 4.0
        outputs[2][0, :, 0, 0] = [0, 0, 1, 0, 1, 1, width, 1, 1, width, 0, 1]
        net = mock.Mock()
        net.forward.return_value = np.array([logits], dtype=np.float32)
        results = decode_bpu_9heads(
            outputs, 1.0, bgr=np.zeros((32, 32, 3), np.uint8), digit_net=net, **params
        )
        self.assertEqual(len(results), 1)
        return results[0], net

    def test_uncertain_digit_keeps_color(self):
        prediction, _ = self.infer([1000, 1000, 1000, 1000])
        self.assertEqual(prediction["cls_name"], "Red_Armor")
        self.assertAlmostEqual(prediction["digit_confidence"], 0.25)
        self.assertEqual(prediction["corners_tl_tr_br_bl"].shape, (4, 2))

    def test_threshold_and_side(self):
        good, _ = self.infer([0, 2, 0, 0])
        self.assertEqual(good["cls_name"], "R3")
        rejected, _ = self.infer([0, 2, 0, 0], digit_min_confidence=0.9)
        self.assertEqual(rejected["cls_name"], "Red_Armor")
        side, net = self.infer([0, 2, 0, 0], width=0.2)
        self.assertEqual(side["cls_name"], "Red_Armor(side)")
        net.forward.assert_not_called()
        old, net = self.infer([], classes=8)
        self.assertEqual(old["cls_name"], "B3")
        net.forward.assert_not_called()


if __name__ == "__main__":
    unittest.main()
