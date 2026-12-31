#!/usr/bin/env python3
"""Split YOLO11-Pose ONNX into 9 BPU-friendly raw Conv heads, verify numerical equivalence, and compile RDK X5 .bin."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .calibration import MANIFEST, calibration_images
else:
    from calibration import MANIFEST, calibration_images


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
    import onnx

    m = onnx.load(str(src_onnx))
    out_dim = m.graph.output[0].type.tensor_type.shape.dim[1].dim_value
    nc = int(out_dim) - 16  # 4 box + nc cls + 12 kpt
    if nc not in (2, 8):
        raise ValueError(f"Unexpected output channels {out_dim} (nc={nc}) in {src_onnx}")
    return nc


def build_bpu_9head_onnx(src_onnx: Path, dst_onnx: Path) -> int:
    """Extract subgraph ending at the 9 pure-Conv heads and accept NHWC input for RDK X5 hb_mapper."""
    import onnx
    from onnx import TensorProto, helper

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

    # Preserve the source opset. The static V3 export uses opset 12.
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
    """Compare a single image or every RGB tensor in a calibration directory on CPU."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    s_orig = ort.InferenceSession(str(orig_onnx), opts, providers=["CPUExecutionProvider"])
    s_bpu = ort.InferenceSession(str(bpu_onnx), opts, providers=["CPUExecutionProvider"])
    outputs = [(p.name, p.shape) for p in s_bpu.get_outputs()]
    if outputs != [(name, shape) for _, name, shape in make_raw_heads(nc)]:
        raise ValueError(f"Unexpected RDK output layout: {outputs}")
    images = sorted(sample_img.glob("*.rgb")) if sample_img.is_dir() else [sample_img]
    if not images:
        raise ValueError(f"No calibration tensors in {sample_img}")
    maxima = np.zeros(3)
    for path in images:
        if path.suffix == ".rgb":
            rgb = np.fromfile(path, dtype=np.uint8).reshape(640, 640, 3)
        else:
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        nhwc = (rgb.astype(np.float32) / 255.0)[None, ...]
        nchw = np.ascontiguousarray(nhwc.transpose(0, 3, 1, 2))
        ref = s_orig.run(None, {"images": nchw})[0]
        dec = decode_9heads_to_yolo(s_bpu.run(None, {"images": nhwc}), nc)
        if ref.shape != dec.shape:
            raise ValueError(f"Unexpected YOLO shape: {ref.shape} != {dec.shape}")
        diff = np.abs(ref - dec)
        errors = [diff[:, :4].max(), diff[:, 4:4 + nc].max(), diff[:, 4 + nc:].max()]
        if not np.all(np.less(errors, [1e-3, 1e-4, 1e-3])):
            raise RuntimeError(f"Numerical mismatch for {path.name} (box, cls, kpt): {errors}")
        maxima = np.maximum(maxima, errors)
    print(f"[VERIFY] {bpu_onnx.name} n={len(images)} max abs diff: "
          f"box={maxima[0]:.6f} cls={maxima[1]:.6f} kpt={maxima[2]:.6f}", flush=True)
    return {
        "provider": "CPUExecutionProvider", "samples": len(images), "classes": nc,
        "outputs": dict(outputs), "max_abs_diff": dict(zip(("box", "cls", "kpt"), maxima.tolist())),
    }


def compile_x5_bin(bpu_onnx: Path, calib_rgb_dir: Path, out_bin: Path, prefix: str, hb_mapper: Path):
    with tempfile.TemporaryDirectory(prefix=f"x5_{prefix}_", dir=out_bin.parent) as tmp:
        work = Path(tmp).resolve()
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
        env["MPLCONFIGDIR"] = str(work / "mpl_cache")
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
        keywords = ("BPU", "CPU", "FPS", "latency", "cosine", "ERROR", "Error", "Convert to runtime", "quantized_model")
        for line in log_txt.splitlines():
            if len(line) < 220 and any(k in line for k in keywords):
                print("  " + line, flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"hb_mapper failed (rc={proc.returncode}), see {log_path}")
        log_path.unlink(missing_ok=True)

        built_bin = out_dir / f"{prefix}.bin"
        if not built_bin.is_file():
            raise FileNotFoundError(f"Expected compiled bin not found: {built_bin}")
        shutil.copy2(built_bin, out_bin)
        print(f"[OK] Compiled RDK X5 BPU binary -> {out_bin} ({out_bin.stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--calib-dir", required=True, type=Path, help="Train-only set built by calibration.py")
    parser.add_argument("--dataset", type=Path, help="Additionally check current split and source frames")
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for 9-head ONNX and X5 binaries")
    parser.add_argument("--hb-mapper", default=os.environ.get("HB_MAPPER", "hb_mapper"))
    parser.add_argument("--verify-only", action="store_true",
                        help="Verify the split with ONNX Runtime CPU and keep calib_rgb/ without calling hb_mapper")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--only-2cls", action="store_true", help="Only compile decoupled 2-class BPU models")
    modes.add_argument("--onnx", type=Path, help="Single static 640x640 ONNX model to split")
    args = parser.parse_args()

    mapper = None if args.verify_only else shutil.which(args.hb_mapper)
    if not args.verify_only and not mapper:
        parser.error("Missing hb_mapper. Set --hb-mapper or HB_MAPPER.")
    if args.verify_only and (args.out_dir / "calib_rgb").exists():
        parser.error("Refusing to overwrite an existing calib_rgb directory")
    if args.onnx:
        targets = [(args.onnx, args.out_dir, args.onnx.stem.removesuffix("_rdkx5_bpu_opset11"))]
    else:
        names = ["yolo11n_pose_2cls", "yolo11s_pose_2cls"]
        if not args.only_2cls:
            names.extend(["yolo11n_pose", "yolo11s_pose"])
        targets = [(args.repo / "weights" / name / f"rm2027_{name}_rdkx5_bpu_opset11.onnx",
                    args.out_dir / name, f"rm2027_{name}") for name in names]
    for model, directory, _ in targets:
        if not model.is_file():
            parser.error(f"Missing ONNX: {model}")
        if directory.exists() and any(directory.iterdir()):
            parser.error(f"Refusing to overwrite files in {directory}; choose a new --out-dir")

    # Select eight per class across source videos, including R7. Do not slice sorted filenames.
    images = calibration_images(args.calib_dir, count=64, dataset=args.dataset)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix="x5_rgb_") as tmp:
        rgb_dir = Path(tmp) / "calib_rgb"
        rgb_dir.mkdir()
        for i, p in enumerate(images):
            bgr = cv2.imread(str(p))
            if bgr is None or bgr.shape != (640, 640, 3):
                raise ValueError(f"Expected a readable 640x640 image: {p}")
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tofile(rgb_dir / f"calib_{i:04d}.rgb")

        info = json.loads((args.calib_dir / MANIFEST).read_text(encoding="utf-8"))
        info["samples"] = {p.name: info["samples"][p.name] for p in images}
        for orig_onnx, directory, name in targets:
            directory.mkdir(exist_ok=True)
            (directory / MANIFEST).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            bpu_onnx = directory / f"{name}_rdkx5_9head.onnx"
            out_bin = directory / f"{name}_x5.bin"
            nc = build_bpu_9head_onnx(orig_onnx, bpu_onnx)
            result = verify_equivalence(orig_onnx, bpu_onnx, rgb_dir, nc)
            result["source_images"] = {f"calib_{i:04d}.rgb": p.name for i, p in enumerate(images)}
            (directory / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            if not args.verify_only:
                compile_x5_bin(bpu_onnx, rgb_dir, out_bin, f"{name}_x5", Path(mapper).resolve())
        if args.verify_only:
            rgb_dir.rename(args.out_dir / "calib_rgb")

    print("RDKX5_ONNX_VERIFIED" if args.verify_only else "ALL_RDKX5_BPU_DONE", flush=True)


if __name__ == "__main__":
    main()
