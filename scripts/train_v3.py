#!/usr/bin/env python3
"""Fine-tune a reviewed V3 dataset in a new run directory, without mutating V2."""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from train_p1_decoupled import build_2cls_dataset, train_digit_cnn

REPO = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path, help="Reviewed 8-class dataset from prepare_v3.py")
    p.add_argument("--out", required=True, type=Path, help="New, unique run directory")
    p.add_argument(
        "--base", type=Path, default=REPO / "weights/yolo11n_pose_2cls/rm2027_yolo11n_pose_2cls_best.pt"
    )
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--digit-only", action="store_true", help="Train the independent DigitCNN instead of pose")
    p.add_argument("--export-wide", action="store_true", help="Also export the same weights at 960x544")
    a = p.parse_args()
    dataset = a.dataset.resolve()
    if not (dataset / "review.json").is_file() or not (dataset / "dataset.yaml").is_file():
        p.error("Please build a reviewed dataset with prepare_v3.py first")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(out / "config"))
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.digit_only:
        device = f"cuda:{a.device}" if a.device.isdigit() else a.device
        _, metrics = train_digit_cnn(dataset, out, device=device)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        return
    from ultralytics import YOLO

    pose = out / "dataset_pose_2cls"
    build_2cls_dataset(dataset, pose)
    model = YOLO(str(a.base.resolve(strict=True)))
    model.train(
        data=str(pose / "dataset.yaml"),
        project=str(out),
        name="pose",
        epochs=a.epochs,
        imgsz=640,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        cache=False,
        seed=a.seed,
        plots=False,
        optimizer="AdamW",
        lr0=0.00045,
        lrf=0.1,
        warmup_epochs=1.0,
        warmup_bias_lr=0.00045,
        pose=14.0,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.45,
        degrees=15.0,
        translate=0.15,
        scale=0.5,
        perspective=0.0015,
        mosaic=0.45,
        close_mosaic=min(4, a.epochs // 2),
    )
    best = out / "pose/weights/best.pt"
    # The export is next to the new checkpoint, never next to a published weight.
    exported = YOLO(str(best)).export(
        format="onnx", opset=12, imgsz=640, dynamic=False, simplify=False, device="cpu"
    )
    print("Best ONNX:", exported)
    if a.export_wide:
        wide = out / "wide" / "best.pt"
        wide.parent.mkdir()
        shutil.copy2(best, wide)
        exported = YOLO(str(wide)).export(
            format="onnx", opset=12, imgsz=[544, 960], dynamic=False, simplify=False, device="cpu"
        )
        print("Wide ONNX:", exported)


if __name__ == "__main__":
    main()
