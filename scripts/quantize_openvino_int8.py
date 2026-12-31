#!/usr/bin/env python3
"""Post-Training INT8 Quantization (NNCF) for RMU 2027 YOLO11-Pose OpenVINO IR."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .calibration import MANIFEST, calibration_images
else:
    from calibration import MANIFEST, calibration_images


def load_calib_dataset(calib_dir: Path, dataset=None, *, width=640, height=640):
    img_paths = calibration_images(calib_dir, dataset=dataset, width=width, height=height)
    samples = []
    for p in img_paths:
        bgr = cv2.imread(str(p))
        if bgr is None or bgr.shape[:2] != (height, width):
            raise ValueError(f"Expected a readable {width}x{height} calibration image: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        nchw = np.transpose(rgb, (2, 0, 1))[None, ...]  # [1, 3, height, width]
        samples.append(nchw)
    print(f"Loaded {len(samples)} calibration images from {calib_dir}", flush=True)
    return samples


# Static Ultralytics YOLO11-Pose exports. Keep the three learnable head branches quantized.
# The softmax, DFL projection and coordinate arithmetic operate on much smaller objects.
FLOAT_PATTERNS = {
    "none": [],
    "dfl": [r".*/dfl/.*"],
    "decode": [r".*/model[.]23/(?!cv[234][.]).*"],
}


def validate_model_input(model, samples):
    if len(model.inputs) != 1 or model.input().partial_shape.is_dynamic:
        raise ValueError("Expected one static NCHW model input")
    shape = tuple(model.input().shape)
    if len(shape) != 4 or shape[:2] != (1, 3) or not samples or any(s.shape != shape for s in samples):
        raise ValueError(f"Model input shape {shape} does not match calibration tensors")


def export_fp16_and_int8(
    onnx_path: Path, fp16_dir: Path, int8_dir: Path, calib_samples, *, float_scope="none"
):
    import nncf
    import openvino as ov

    core = ov.Core()
    ov_model = core.read_model(str(onnx_path))
    validate_model_input(ov_model, calib_samples)
    patterns = FLOAT_PATTERNS[float_scope]
    if patterns:
        names = [op.get_friendly_name() for op in ov_model.get_ops()]
        kept = [name for name in names if any(re.fullmatch(p, name) for p in patterns)]
        if not any("/dfl/" in name for name in kept):
            raise ValueError(f"Unrecognized YOLO11-Pose decoder in {onnx_path}. Check ONNX layer names.")

    fp16_dir.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, str(fp16_dir / "best.xml"), compress_to_fp16=True)
    print(
        f"[OK] Saved FP16 OpenVINO IR -> {fp16_dir / 'best.xml'} ({(fp16_dir / 'best.bin').stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )

    calib_ds = nncf.Dataset(calib_samples, lambda x: x)
    q_model = nncf.quantize(
        ov_model,
        calib_ds,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calib_samples),
        fast_bias_correction=True,
        ignored_scope=nncf.IgnoredScope(patterns=patterns),
    )

    int8_dir.mkdir(parents=True, exist_ok=True)
    out_xml = int8_dir / "best.xml"
    ov.save_model(q_model, str(out_xml), compress_to_fp16=False)
    print(
        f"[OK] Saved INT8 OpenVINO IR -> {out_xml} ({(int8_dir / 'best.bin').stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calib-dir", required=True, type=Path, help="Train-only set built by calibration.py"
    )
    parser.add_argument(
        "--dataset", type=Path, help="Additionally re-check the current dataset split and source images"
    )
    parser.add_argument(
        "--out-dir", required=True, type=Path, help="New output directory, separate from published weights"
    )
    parser.add_argument("--repo", default=Path(__file__).resolve().parents[1], type=Path)
    parser.add_argument(
        "--float-scope",
        choices=FLOAT_PATTERNS,
        default="none",
        help="Keep only DFL or the full YOLO11-Pose decoder in floating point. "
        "Use decode for V3. The default reproduces the previous quantization strategy.",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--onnx", type=Path, help="Quantize a single ONNX instead of the repository models")
    modes.add_argument("--only-2cls", action="store_true", help="Only export decoupled 2-class models")
    args = parser.parse_args()
    if args.onnx:
        targets = [(args.onnx, args.out_dir)]
    else:
        names = ["yolo11n_pose_2cls", "yolo11s_pose_2cls"]
        if not args.only_2cls:
            names.extend(["yolo11s_pose", "yolo11n_pose"])
        targets = [
            (args.repo / "weights" / name / f"rm2027_{name}_jetson_trt_opset12.onnx", args.out_dir / name)
            for name in names
        ]

    for onnx_path, directory in targets:
        if not onnx_path.is_file():
            parser.error(f"Missing ONNX: {onnx_path}")
        if directory.exists() and any(directory.iterdir()):
            parser.error(f"Refusing to overwrite files in {directory}; choose a new --out-dir")
    samples = load_calib_dataset(args.calib_dir, dataset=args.dataset, width=args.width, height=args.height)
    for onnx_path, directory in targets:
        export_fp16_and_int8(
            onnx_path,
            directory / "openvino_fp16",
            directory / "openvino_int8",
            samples,
            float_scope=args.float_scope,
        )
        shutil.copy2(args.calib_dir / MANIFEST, directory / MANIFEST)
        settings = {
            "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
            "samples": len(samples),
            "input_shape": list(samples[0].shape),
            "preset": "MIXED",
            "float_scope": args.float_scope,
            "ignored_patterns": FLOAT_PATTERNS[args.float_scope],
        }
        (directory / "quantization.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
