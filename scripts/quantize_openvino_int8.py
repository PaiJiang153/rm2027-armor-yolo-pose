#!/usr/bin/env python3
"""Post-Training INT8 Quantization (NNCF) for RMU 2027 YOLO11-Pose OpenVINO IR."""

import argparse
from pathlib import Path

import cv2
import nncf
import numpy as np
import openvino as ov


def load_calib_dataset(calib_dir: Path):
    img_paths = sorted(calib_dir.glob("*.jpg"))
    samples = []
    for p in img_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        if bgr.shape[:2] != (640, 640):
            h, w = bgr.shape[:2]
            scale = 640.0 / max(h, w)
            nw, nh = int(w * scale), int(h * scale)
            canvas = np.zeros((640, 640, 3), dtype=np.uint8)
            canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh))
            bgr = canvas
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        nchw = np.transpose(rgb, (2, 0, 1))[None, ...]  # [1, 3, 640, 640]
        samples.append(nchw)
    print(f"Loaded {len(samples)} calibration images from {calib_dir}", flush=True)
    return samples


def export_fp16_and_int8(onnx_path: Path, fp16_dir: Path, int8_dir: Path, calib_samples):
    core = ov.Core()
    ov_model = core.read_model(str(onnx_path))

    fp16_dir.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, str(fp16_dir / "best.xml"), compress_to_fp16=True)
    print(f"[OK] Saved FP16 OpenVINO IR -> {fp16_dir / 'best.xml'} ({(fp16_dir / 'best.bin').stat().st_size / 1e6:.2f} MB)", flush=True)

    calib_ds = nncf.Dataset(calib_samples, lambda x: x)
    q_model = nncf.quantize(
        ov_model,
        calib_ds,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calib_samples),
        fast_bias_correction=True,
    )

    int8_dir.mkdir(parents=True, exist_ok=True)
    out_xml = int8_dir / "best.xml"
    ov.save_model(q_model, str(out_xml), compress_to_fp16=False)
    print(f"[OK] Saved INT8 OpenVINO IR -> {out_xml} ({(int8_dir / 'best.bin').stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/data/rm2027_armor_pipeline/rm2027-armor-yolo-pose")
    parser.add_argument("--only-2cls", action="store_true", help="Only export decoupled 2-class models")
    args = parser.parse_args()
    repo = Path(args.repo)
    samples = load_calib_dataset(repo / "calib_640")

    targets = [
        ("yolo11n_pose_2cls", "rm2027_yolo11n_pose_2cls_jetson_trt_opset12.onnx"),
        ("yolo11s_pose_2cls", "rm2027_yolo11s_pose_2cls_jetson_trt_opset12.onnx"),
    ]
    if not args.only_2cls:
        targets += [
            ("yolo11s_pose", "rm2027_yolo11s_pose_jetson_trt_opset12.onnx"),
            ("yolo11n_pose", "rm2027_yolo11n_pose_jetson_trt_opset12.onnx"),
        ]

    for subdir, onnx_name in targets:
        onnx_path = repo / "weights" / subdir / onnx_name
        if not onnx_path.is_file():
            print(f"[SKIP] Missing {onnx_path}", flush=True)
            continue
        export_fp16_and_int8(
            onnx_path,
            repo / "weights" / subdir / "openvino_fp16",
            repo / "weights" / subdir / "openvino_int8",
            samples,
        )


if __name__ == "__main__":
    main()
