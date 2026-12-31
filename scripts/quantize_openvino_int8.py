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


def quantize_one(onnx_path: Path, out_dir: Path, calib_samples):
    core = ov.Core()
    ov_model = core.read_model(str(onnx_path))

    calib_ds = nncf.Dataset(calib_samples, lambda x: x)
    # Use PERFORMANCE preset + keep final pose/bbox decoding heads accurate
    q_model = nncf.quantize(
        ov_model,
        calib_ds,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calib_samples),
        fast_bias_correction=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_xml = out_dir / "best.xml"
    ov.save_model(q_model, str(out_xml), compress_to_fp16=False)
    print(f"[OK] Saved INT8 OpenVINO IR -> {out_xml} ({(out_dir / 'best.bin').stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/data/rm2027_armor_pipeline/rm2027-armor-yolo-pose")
    args = parser.parse_args()
    repo = Path(args.repo)
    samples = load_calib_dataset(repo / "calib_640")

    quantize_one(
        repo / "weights/yolo11s_pose/rm2027_yolo11s_pose_jetson_trt_opset12.onnx",
        repo / "weights/yolo11s_pose/openvino_int8",
        samples,
    )
    quantize_one(
        repo / "weights/yolo11n_pose/rm2027_yolo11n_pose_jetson_trt_opset12.onnx",
        repo / "weights/yolo11n_pose/openvino_int8",
        samples,
    )


if __name__ == "__main__":
    main()
