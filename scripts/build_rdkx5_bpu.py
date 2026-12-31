#!/usr/bin/env python3
"""Split YOLO11-Pose ONNX into 9 BPU-friendly raw Conv heads, verify numerical equivalence, and compile RDK X5 .bin."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

def make_raw_heads(nc: int):
    return [
        ("/model.23/cv2.0/cv2.0.2/Conv_output_0", "box_s8",  [1, 64, 80, 80]),
        ("/model.23/cv3.0/cv3.0.2/Conv_output_0", "cls_s8",  [1, nc, 80, 80]),
        ("/model.23/cv4.0/cv4.0.2/Conv_output_0", "kpt_s8",  [1, 12, 80, 80]),
        ("/model.23/cv2.1/cv2.1.2/Conv_output_0", "box_s16", [1, 64, 40, 40]),
        ("/model.23/cv3.1/cv3.1.2/Conv_output_0", "cls_s16", [1, nc, 40, 40]),
        ("/model.23/cv4.1/cv4.1.2/Conv_output_0", "kpt_s16", [1, 12, 40, 40]),
        ("/model.23/cv2.2/cv2.2.2/Conv_output_0", "box_s32", [1, 64, 20, 20]),
        ("/model.23/cv3.2/cv3.2.2/Conv_output_0", "cls_s32", [1, nc, 20, 20]),
        ("/model.23/cv4.2/cv4.2.2/Conv_output_0", "kpt_s32", [1, 12, 20, 20]),
    ]


STRIDES = (8, 16, 32)


def detect_nc(src_onnx: Path) -> int:
    m = onnx.load(str(src_onnx))
    out_dim = m.graph.output[0].type.tensor_type.shape.dim[1].dim_value
    nc = int(out_dim) - 16  # 4 box + nc cls + 12 kpt
    assert nc in (2, 8), f"Unexpected output channels {out_dim} (nc={nc}) in {src_onnx}"
    return nc


def build_bpu_9head_onnx(src_onnx: Path, dst_onnx: Path) -> int:
    """Extract subgraph ending at the 9 pure-Conv heads and accept NHWC input for RDK X5 hb_mapper."""
    nc = detect_nc(src_onnx)
    raw_heads = make_raw_heads(nc)
    tmp_extracted = dst_onnx.with_suffix(".nchw.tmp.onnx")
    onnx.utils.extract_model(
        str(src_onnx),
        str(tmp_extracted),
        input_names=["images"],
        output_names=[old for old, _, _ in raw_heads],
    )
    model = onnx.load(str(tmp_extracted))
    tmp_extracted.unlink(missing_ok=True)

    # 1. Prepend NHWC -> NCHW Transpose so hb_mapper takes NHWC uint8 BGR directly on BPU
    old_in = model.graph.input[0]
    old_in.name = "images"
    old_in.type.tensor_type.shape.dim[0].dim_value = 1
    old_in.type.tensor_type.shape.dim[1].dim_value = 640
    old_in.type.tensor_type.shape.dim[2].dim_value = 640
    old_in.type.tensor_type.shape.dim[3].dim_value = 3

    for n in model.graph.node:
        for i, inp in enumerate(n.input):
            if inp == "images":
                n.input[i] = "images_nchw"

    tr_node = helper.make_node("Transpose", ["images"], ["images_nchw"], name="input_nhwc_to_nchw", perm=[0, 3, 1, 2])
    model.graph.node.insert(0, tr_node)

    # 2. Rename outputs cleanly and set explicit static shapes
    rename_map = {old: new for old, new, _ in raw_heads}

    for n in model.graph.node:
        for i, out in enumerate(n.output):
            if out in rename_map:
                n.output[i] = rename_map[out]
        for i, inp in enumerate(n.input):
            if inp in rename_map:
                n.input[i] = rename_map[inp]

    del model.graph.output[:]
    for _, new_name, shp in raw_heads:
        model.graph.output.append(helper.make_tensor_value_info(new_name, TensorProto.FLOAT, shp))

    # Set opset 11 explicitly and verify
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_onnx))
    print(f"[OK] Built 9-head BPU ONNX (nc={nc}): {dst_onnx} (nodes={len(model.graph.node)})", flush=True)
    return nc


def decode_9heads_to_yolo(outs, nc: int):
    """Exact ARM/CPU decode of 9 raw BPU Conv heads back to standard [1, 4+nc+12, 8400] YOLO11-Pose format."""
    all_box, all_cls, all_kpt = [], [], []
    bins = np.arange(16, dtype=np.float32)

    for si, stride in enumerate(STRIDES):
        box_raw = outs[si * 3 + 0][0]  # [64, H, W]
        cls_raw = outs[si * 3 + 1][0]  # [nc, H, W]
        kpt_raw = outs[si * 3 + 2][0]  # [12, H, W]
        _, H, W = box_raw.shape

        # Grid centers (x + 0.5, y + 0.5)
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        ax = (gx + 0.5).reshape(-1)  # [N]
        ay = (gy + 0.5).reshape(-1)

        # 1. Box DFL decode: [4, 16, N] -> softmax over 16 -> weighted sum -> ltrb -> xywh
        b = box_raw.reshape(4, 16, -1)
        b_max = b.max(axis=1, keepdims=True)
        b_exp = np.exp(b - b_max)
        b_prob = b_exp / b_exp.sum(axis=1, keepdims=True)
        ltrb = (b_prob * bins[None, :, None]).sum(axis=1)  # [4, N]
        x1 = (ax - ltrb[0]) * stride
        y1 = (ay - ltrb[1]) * stride
        x2 = (ax + ltrb[2]) * stride
        y2 = (ay + ltrb[3]) * stride
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = x2 - x1
        bh = y2 - y1
        all_box.append(np.stack([cx, cy, bw, bh], axis=0))  # [4, N]

        # 2. Class sigmoid: [nc, N]
        c = cls_raw.reshape(nc, -1)
        c_prob = 1.0 / (1.0 + np.exp(-np.clip(c, -60, 60)))
        all_cls.append(c_prob)

        # 3. Keypoints decode: [4, 3, N] -> x = (raw_x*2 + (gx))*stride, y = (raw_y*2 + (gy))*stride, v = sigmoid(raw_v)
        k = kpt_raw.reshape(4, 3, -1).copy()
        k[:, 0, :] = (k[:, 0, :] * 2.0 + gx.reshape(-1)[None, :]) * stride
        k[:, 1, :] = (k[:, 1, :] * 2.0 + gy.reshape(-1)[None, :]) * stride
        k[:, 2, :] = 1.0 / (1.0 + np.exp(-np.clip(k[:, 2, :], -60, 60)))
        all_kpt.append(k.reshape(12, -1))

    out = np.concatenate([
        np.concatenate(all_box, axis=1),
        np.concatenate(all_cls, axis=1),
        np.concatenate(all_kpt, axis=1),
    ], axis=0)[None, ...]  # [1, 4+nc+12, 8400]
    return out


def verify_equivalence(orig_onnx: Path, bpu_onnx: Path, sample_img: Path, nc: int):
    bgr = cv2.imread(str(sample_img))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    f32_nhwc = (rgb.astype(np.float32) / 255.0)[None, ...]
    f32_nchw = np.ascontiguousarray(f32_nhwc.transpose(0, 3, 1, 2))

    s_orig = ort.InferenceSession(str(orig_onnx), providers=["CPUExecutionProvider"])
    s_bpu = ort.InferenceSession(str(bpu_onnx), providers=["CPUExecutionProvider"])

    ref = s_orig.run(None, {"images": f32_nchw})[0]
    raw_outs = s_bpu.run(None, {"images": f32_nhwc})
    dec = decode_9heads_to_yolo(raw_outs, nc)

    diff = np.abs(ref - dec)
    box_err = float(diff[:, :4, :].max())
    cls_err = float(diff[:, 4:4 + nc, :].max())
    kpt_err = float(diff[:, 4 + nc:, :].max())
    print(f"[VERIFY] {bpu_onnx.name} (nc={nc}) vs orig ONNX max abs diff: box={box_err:.6f} cls={cls_err:.6f} kpt={kpt_err:.6f}", flush=True)
    if not (box_err < 1e-3 and cls_err < 1e-4 and kpt_err < 1e-3):
        raise RuntimeError(f"Numerical mismatch! box={box_err} cls={cls_err} kpt={kpt_err}")


def compile_x5_bin(bpu_onnx: Path, calib_rgb_dir: Path, out_bin: Path, prefix: str, hb_mapper: Path):
    work = Path(tempfile.mkdtemp(prefix=f"x5_{prefix}_", dir="/data/rm2027_armor_pipeline"))
    try:
        yaml_path = work / "mapper.yaml"
        out_dir = work / "output"
        yaml_text = f"""model_parameters:
  onnx_model: {bpu_onnx.resolve()}
  march: bayes-e
  working_dir: {out_dir}
  output_model_file_prefix: {prefix}
  remove_node_type: Dequantize
input_parameters:
  input_name: images
  input_type_rt: bgr
  input_layout_rt: NHWC
  input_type_train: rgb
  input_layout_train: NHWC
  norm_type: data_scale
  scale_value: 0.00392156862745098
calibration_parameters:
  cal_data_dir: {calib_rgb_dir.resolve()}
  cal_data_type: uint8
  preprocess_on: false
  calibration_type: default
compiler_parameters:
  compile_mode: latency
  optimize_level: O2
  core_num: 1
  jobs: 6
  input_source:
    images: ddr
"""
        yaml_path.write_text(yaml_text, encoding="utf-8")
        env = os.environ.copy()
        env["PATH"] = f"{hb_mapper.parent}:{env.get('PATH', '')}"
        env["MPLCONFIGDIR"] = "/tmp/mpl_cache"
        env["OMP_NUM_THREADS"] = "4"

        log_path = out_bin.with_suffix(".compile.log")
        print(f"[BPU] Compiling {prefix} with hb_mapper makertbin...", flush=True)
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(
                [str(hb_mapper), "makertbin", "--model-type", "onnx", "--config", str(yaml_path)],
                cwd=str(work),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=False,
            )
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
        # Print key summary lines from hb_mapper log
        for line in log_txt.splitlines():
            if any(k in line for k in ("BPU", "CPU", "FPS", "latency", "cosine", "ERROR", "Error", "Convert to runtime", "quantized_model")):
                if len(line) < 220:
                    print("  " + line, flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"hb_mapper failed (rc={proc.returncode}), see {log_path}")
        log_path.unlink(missing_ok=True)

        built_bin = out_dir / f"{prefix}.bin"
        if not built_bin.is_file():
            raise FileNotFoundError(f"Expected compiled bin not found: {built_bin}")
        shutil.copy2(built_bin, out_bin)
        print(f"[OK] Compiled RDK X5 BPU binary -> {out_bin} ({out_bin.stat().st_size / 1e6:.2f} MB)", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/data/rm2027_armor_pipeline/rm2027-armor-yolo-pose")
    parser.add_argument("--hb-mapper", default="/home/paimiomio/RDK_X5/.cache/mapper/bin/hb_mapper")
    parser.add_argument("--only-2cls", action="store_true", help="Only compile decoupled 2-class BPU models")
    args = parser.parse_args()

    repo = Path(args.repo)
    hb_mapper = Path(args.hb_mapper)
    calib_jpgs = sorted((repo / "calib_640").glob("*.jpg"))
    assert len(calib_jpgs) >= 16, "Need calib_640 images"

    # Build raw uint8 RGB calibration directory (640x640x3 .rgb files)
    calib_rgb_dir = Path("/data/rm2027_armor_pipeline/_bpu_calib_rgb")
    if calib_rgb_dir.exists():
        shutil.rmtree(calib_rgb_dir)
    calib_rgb_dir.mkdir(parents=True)
    for i, p in enumerate(calib_jpgs[:64]):
        bgr = cv2.imread(str(p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        assert rgb.shape == (640, 640, 3) and rgb.dtype == np.uint8
        rgb.tofile(calib_rgb_dir / f"calib_{i:04d}.rgb")
    print(f"Prepared {len(list(calib_rgb_dir.glob('*.rgb')))} raw RGB calibration tensors.", flush=True)

    targets = [
        (
            "rm2027_yolo11n_pose_2cls_x5",
            repo / "weights/yolo11n_pose_2cls/rm2027_yolo11n_pose_2cls_rdkx5_bpu_opset11.onnx",
            repo / "weights/yolo11n_pose_2cls/rm2027_yolo11n_pose_2cls_rdkx5_9head.onnx",
            repo / "weights/yolo11n_pose_2cls/rm2027_yolo11n_pose_2cls_x5.bin",
        ),
        (
            "rm2027_yolo11s_pose_2cls_x5",
            repo / "weights/yolo11s_pose_2cls/rm2027_yolo11s_pose_2cls_rdkx5_bpu_opset11.onnx",
            repo / "weights/yolo11s_pose_2cls/rm2027_yolo11s_pose_2cls_rdkx5_9head.onnx",
            repo / "weights/yolo11s_pose_2cls/rm2027_yolo11s_pose_2cls_x5.bin",
        ),
    ]
    if not args.only_2cls:
        targets += [
            (
                "rm2027_yolo11n_pose_x5",
                repo / "weights/yolo11n_pose/rm2027_yolo11n_pose_rdkx5_bpu_opset11.onnx",
                repo / "weights/yolo11n_pose/rm2027_yolo11n_pose_rdkx5_9head.onnx",
                repo / "weights/yolo11n_pose/rm2027_yolo11n_pose_x5.bin",
            ),
            (
                "rm2027_yolo11s_pose_x5",
                repo / "weights/yolo11s_pose/rm2027_yolo11s_pose_rdkx5_bpu_opset11.onnx",
                repo / "weights/yolo11s_pose/rm2027_yolo11s_pose_rdkx5_9head.onnx",
                repo / "weights/yolo11s_pose/rm2027_yolo11s_pose_x5.bin",
            ),
        ]

    for prefix, orig_onnx, bpu_onnx, out_bin in targets:
        if not orig_onnx.is_file():
            print(f"[SKIP] Missing {orig_onnx}", flush=True)
            continue
        nc = build_bpu_9head_onnx(orig_onnx, bpu_onnx)
        verify_equivalence(orig_onnx, bpu_onnx, calib_jpgs[0], nc)
        compile_x5_bin(bpu_onnx, calib_rgb_dir, out_bin, prefix, hb_mapper)

    shutil.rmtree(calib_rgb_dir, ignore_errors=True)
    print("\nALL_RDKX5_BPU_DONE", flush=True)


if __name__ == "__main__":
    main()
