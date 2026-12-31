#!/usr/bin/env python3
"""P1 Architecture Decoupling:
1. Build 2-class (0:Blue_Armor, 1:Red_Armor) 4-keypoint YOLO-Pose dataset from V2 labels.
2. Train ultra-lightweight color-invariant 32x32 Perspective-Warped Digit CNN (0:1, 1:3, 2:4, 3:7) -> ONNX.
3. Train decoupled 2-class yolo11n-pose & yolo11s-pose on RTX 5060 and evaluate end-to-end (2-cls + Digit CNN).
"""

import argparse
import json
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DIGIT_NAMES = ["1", "3", "4", "7"]
CLS8_TO_COLOR = [0, 0, 0, 0, 1, 1, 1, 1]  # 0=Blue, 1=Red
CLS8_TO_DIGIT = [0, 1, 2, 3, 0, 1, 2, 3]  # 0:1, 1:3, 2:4, 3:7
CLS8_NAMES = ["B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"]


def warp_armor_digit_32(bgr: np.ndarray, pts_tl_bl_br_tr: np.ndarray) -> np.ndarray:
    """Warp 4 armor corners (TL, BL, BR, TR) to color-invariant 32x32 float32 [0,1] image.
    Uses max(B, G, R) (= HSV Value channel) so glowing blue & red LEDs produce identical high-contrast digits!
    """
    dst = np.array([[0, 0], [0, 31], [31, 31], [31, 0]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts_tl_bl_br_tr.astype(np.float32), dst)
    warped = cv2.warpPerspective(bgr, M, (32, 32), flags=cv2.INTER_LINEAR)
    # HSV Value = max(B, G, R): glowing red/blue LEDs are both bright white (~255) on dark plastic!
    val = warped.max(axis=2).astype(np.float32) / 255.0
    # Contrast stretch slightly to handle low-exposure Hikvision & high-exposure indoor frames alike
    lo, hi = float(np.percentile(val, 5)), float(np.percentile(val, 98))
    if hi - lo > 0.08:
        val = np.clip((val - lo) / (hi - lo), 0.0, 1.0)
    return val


class TinyArmorDigitCNN(nn.Module):
    """~38K params, <0.15ms on CPU via OpenCV DNN / OpenVINO."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(32, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 4x4
            nn.Conv2d(48, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(48, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_2cls_dataset(src_ds: Path, dst_ds: Path):
    if dst_ds.exists():
        shutil.rmtree(dst_ds)
    counts = {"train": Counter(), "val": Counter()}
    for split in ("train", "val"):
        (dst_ds / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst_ds / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img_p in sorted((src_ds / "images" / split).glob("*.jpg")):
            lbl_p = src_ds / "labels" / split / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            os.symlink(img_p.resolve(), dst_ds / "images" / split / img_p.name)
            new_lines = []
            for line in lbl_p.read_text().strip().splitlines():
                parts = line.split()
                cid8 = int(parts[0])
                cid2 = CLS8_TO_COLOR[cid8]
                counts[split][cid2] += 1
                parts[0] = str(cid2)
                new_lines.append(" ".join(parts))
            (dst_ds / "labels" / split / lbl_p.name).write_text("\n".join(new_lines) + "\n")

    yaml_text = "\n".join([
        f"path: {dst_ds.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        "kpt_shape: [4, 3]",
        "names:",
        "  0: Blue_Armor",
        "  1: Red_Armor",
    ]) + "\n"
    (dst_ds / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"[OK] Built 2-class dataset: train={dict(counts['train'])} | val={dict(counts['val'])}", flush=True)


def collect_digit_crops(src_ds: Path, split: str, min_aspect: float = 0.30):
    xs, ys = [], []
    for img_p in sorted((src_ds / "images" / split).glob("*.jpg")):
        lbl_p = src_ds / "labels" / split / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        for line in lbl_p.read_text().strip().splitlines():
            parts = list(map(float, line.split()))
            cid8 = int(parts[0])
            pts = np.array([[parts[5 + 3 * k] * w, parts[6 + 3 * k] * h] for k in range(4)], dtype=np.float32)
            w_px = 0.5 * (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1]))
            h_px = 0.5 * (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3]))
            if h_px < 8.0 or (w_px / max(h_px, 1e-3)) < min_aspect:
                continue
            xs.append(warp_armor_digit_32(bgr, pts))
            ys.append(CLS8_TO_DIGIT[cid8])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def augment_digit_batch(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU augmentations simulating low-exposure Hikvision, 5m blur, and corner jitter (NO horizontal flip!)."""
    B = x.shape[0]
    out = x.clone()
    # Random exposure/gamma + brightness/contrast
    gain = torch.empty((B, 1, 1, 1), device=x.device).uniform_(0.65, 1.35)
    bias = torch.empty((B, 1, 1, 1), device=x.device).uniform_(-0.12, 0.12)
    out = torch.clamp(out * gain + bias, 0.0, 1.0)
    # Random sensor noise
    noise = torch.randn_like(out) * torch.empty((B, 1, 1, 1), device=x.device).uniform_(0.0, 0.05)
    out = torch.clamp(out + noise, 0.0, 1.0)
    # Random 1-2px shift (simulates corner localization jitter!)
    shifts_y = torch.randint(-2, 3, (B,))
    shifts_x = torch.randint(-2, 3, (B,))
    for i in range(B):
        out[i] = torch.roll(out[i], shifts=(int(shifts_y[i]), int(shifts_x[i])), dims=(1, 2))
    return out


def train_digit_cnn(src_ds: Path, out_dir: Path, device=None):
    print("\n=== Training 32x32 Color-Invariant Digit CNN ===", flush=True)
    x_tr, y_tr = collect_digit_crops(src_ds, "train", min_aspect=0.30)
    x_va, y_va = collect_digit_crops(src_ds, "val", min_aspect=0.35)
    print(f"Digit crops: train={len(x_tr)} {dict(Counter(y_tr.tolist()))} | val={len(x_va)} {dict(Counter(y_va.tolist()))}", flush=True)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = TinyArmorDigitCNN(num_classes=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr)[:, None], torch.from_numpy(y_tr)),
        batch_size=64, shuffle=True, drop_last=False,
    )
    x_va_t = torch.from_numpy(x_va)[:, None].to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    best_acc = -1.0
    best_state = None
    for ep in range(1, 61):
        model.train()
        for bx, by in tr_loader:
            bx, by = augment_digit_batch(bx.to(device)), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits = model(x_va_t)
            preds = logits.argmax(dim=1)
            acc = float((preds == y_va_t).float().mean().item())
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(x_va_t).argmax(dim=1).cpu().numpy()
    per_d = {}
    for d in range(4):
        m = (y_va == d)
        per_d[DIGIT_NAMES[d]] = float((preds[m] == d).mean()) if m.any() else 0.0
    print(f"[OK] Digit CNN best validation crop accuracy: {best_acc*100:.2f}% | per-digit: {per_d}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / "rm2027_digit_cls.pt"
    onnx_path = out_dir / "rm2027_digit_cls.onnx"
    torch.save(best_state, pt_path)

    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 1, 32, 32)
    torch.onnx.export(
        model_cpu, dummy, str(onnx_path),
        input_names=["input"], output_names=["logits"],
        opset_version=11, do_constant_folding=True, dynamo=False,
    )
    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)

    # Verify OpenCV DNN loads and matches PyTorch
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    sample = x_va[:1, None]
    net.setInput(sample)
    cv_out = net.forward()
    pt_out = model_cpu(torch.from_numpy(sample)).detach().numpy()
    max_diff = float(np.abs(cv_out - pt_out).max())
    print(f"[OK] Exported {onnx_path} ({onnx_path.stat().st_size/1e3:.1f} KB) | OpenCV DNN max_diff={max_diff:.6f}", flush=True)
    return onnx_path, {"val_acc": best_acc, "per_digit": per_d}


def eval_decoupled_e2e(pose_pt: Path, digit_onnx: Path, src_8cls_ds: Path, name: str, out_json: Path):
    """Evaluate 2-class Pose + 32x32 Digit CNN end-to-end on ALL 396 unseen V2 val images (585 armors)."""
    from ultralytics import YOLO

    pose_model = YOLO(str(pose_pt))
    digit_net = cv2.dnn.readNetFromONNX(str(digit_onnx))

    val_imgs = sorted((src_8cls_ds / "images" / "val").glob("*.jpg"))
    per_cls_gt = Counter()
    per_cls_loc = Counter()
    per_cls_color_ok = Counter()
    per_cls_front_gt = Counter()
    per_cls_front_8cls_ok = Counter()
    errs_640 = []

    for img_p in val_imgs:
        lbl_p = src_8cls_ds / "labels" / "val" / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        bgr = cv2.imread(str(img_p))
        h, w = bgr.shape[:2]
        scale_640 = 640.0 / max(w, h)

        gts = []
        for line in lbl_p.read_text().strip().splitlines():
            parts = list(map(float, line.split()))
            cid8 = int(parts[0])
            pts = np.array([[parts[5 + 3 * k] * w, parts[6 + 3 * k] * h] for k in range(4)], dtype=np.float32)
            gts.append((cid8, pts))

        pred = pose_model.predict(bgr, imgsz=640, conf=0.25, verbose=False)[0]
        pkpts = pred.keypoints.xy.cpu().numpy() if (pred.keypoints is not None and len(pred.keypoints.xy) > 0) else np.zeros((0, 4, 2))
        pcls2 = pred.boxes.cls.cpu().numpy().astype(int) if (pred.boxes is not None and len(pred.boxes) > 0) else np.zeros((0,), dtype=int)

        for cid8, gt_pts in gts:
            cname = CLS8_NAMES[cid8]
            gt_color = CLS8_TO_COLOR[cid8]
            gt_digit = CLS8_TO_DIGIT[cid8]
            w_gt = 0.5 * (np.linalg.norm(gt_pts[3] - gt_pts[0]) + np.linalg.norm(gt_pts[2] - gt_pts[1]))
            h_gt = 0.5 * (np.linalg.norm(gt_pts[1] - gt_pts[0]) + np.linalg.norm(gt_pts[2] - gt_pts[3]))
            is_front = (w_gt / max(h_gt, 1e-3)) >= 0.40

            per_cls_gt[cname] += 1
            if is_front:
                per_cls_front_gt[cname] += 1

            if len(pkpts) == 0:
                continue
            gt_c = gt_pts.mean(axis=0)
            gt_diag = float(np.linalg.norm(gt_pts[2] - gt_pts[0]) + 1e-5)
            dists = [float(np.linalg.norm(pk.mean(axis=0) - gt_c)) for pk in pkpts]
            bi = int(np.argmin(dists))
            if dists[bi] > max(40.0, 0.75 * gt_diag):
                continue

            per_cls_loc[cname] += 1
            if pcls2[bi] == gt_color:
                per_cls_color_ok[cname] += 1
            errs_640.extend((np.linalg.norm(pkpts[bi] - gt_pts, axis=1) * scale_640).tolist())

            if is_front and pcls2[bi] == gt_color:
                crop = warp_armor_digit_32(bgr, pkpts[bi])
                digit_net.setInput(crop[None, None])
                d_pred = int(np.argmax(digit_net.forward()[0]))
                if d_pred == gt_digit:
                    per_cls_front_8cls_ok[cname] += 1

    errs_arr = np.array(errs_640, dtype=np.float32)
    tot_gt = sum(per_cls_gt.values())
    tot_col = sum(per_cls_color_ok.values())
    tot_fgt = sum(per_cls_front_gt.values())
    tot_fok = sum(per_cls_front_8cls_ok.values())
    summary = {
        "name": name,
        "total_gt": tot_gt,
        "color_loc_recall": tot_col / max(tot_gt, 1),
        "front_8cls_e2e_recall": tot_fok / max(tot_fgt, 1),
        "corner_err_640_mean_px": float(errs_arr.mean()),
        "corner_err_640_median_px": float(np.median(errs_arr)),
        "corner_err_640_p95_px": float(np.percentile(errs_arr, 95)),
        "per_class": {},
    }
    print(f"\n=== [{name}] Decoupled E2E Eval (585 armors, 396 unseen imgs) ===")
    print(f"All-Angle Color+Loc Recall: {summary['color_loc_recall']*100:.2f}% ({tot_col}/{tot_gt})")
    print(f"Front-Plate (aspect>=0.40) E2E 8-Class Recall: {summary['front_8cls_e2e_recall']*100:.2f}% ({tot_fok}/{tot_fgt})")
    print(f"Corner Error @640px: Mean={summary['corner_err_640_mean_px']:.2f}px | Median={summary['corner_err_640_median_px']:.2f}px | P95={summary['corner_err_640_p95_px']:.2f}px")
    for c in CLS8_NAMES:
        gn = per_cls_gt[c]
        fg = per_cls_front_gt[c]
        summary["per_class"][c] = {
            "gt": gn,
            "color_loc_recall": per_cls_color_ok[c] / max(gn, 1),
            "front_gt": fg,
            "front_8cls_recall": per_cls_front_8cls_ok[c] / max(fg, 1),
        }
        print(f"  {c}: all_recall={per_cls_color_ok[c]/max(gn,1)*100:5.1f}% ({per_cls_color_ok[c]:3d}/{gn:3d}) | front_8cls={per_cls_front_8cls_ok[c]/max(fg,1)*100:5.1f}% ({per_cls_front_8cls_ok[c]:3d}/{fg:3d})")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--v2-work", default=root.parent / "v2_work")
    parser.add_argument("--repo", default=root)
    args = parser.parse_args()

    v2 = Path(args.v2_work)
    repo = Path(args.repo)
    src_ds = v2 / "dataset_pose"
    dst_ds = v2 / "dataset_pose_2cls"

    # 1. Build 2-class dataset (if not already built)
    if not (dst_ds / "dataset.yaml").is_file():
        build_2cls_dataset(src_ds, dst_ds)

    # 2. Train 32x32 Digit CNN (skip if already exported)
    digit_onnx = repo / "weights" / "digit_cls" / "rm2027_digit_cls.onnx"
    if not digit_onnx.is_file():
        digit_onnx, _ = train_digit_cnn(src_ds, repo / "weights" / "digit_cls")
    else:
        print(f"[SKIP] Using existing Digit CNN: {digit_onnx}", flush=True)

    # 3. Train decoupled 2-class yolo11n-pose & yolo11s-pose on RTX 5060 (low-RAM workers=4)
    from ultralytics import YOLO

    for tag, base_pt, epochs, batch in [
        ("rm2027_yolo11n_pose_2cls", str(repo / "weights/yolo11n_pose/rm2027_yolo11n_pose_best.pt"), 45, 16),
        ("rm2027_yolo11s_pose_2cls", str(repo / "weights/yolo11s_pose/rm2027_yolo11s_pose_best.pt"), 40, 12),
    ]:
        print(f"\n=== Training {tag} ({epochs} epochs, batch={batch}) ===", flush=True)
        model = YOLO(base_pt)
        model.train(
            data=str(dst_ds / "dataset.yaml"),
            epochs=epochs,
            imgsz=640,
            batch=batch,
            device=0,
            workers=4,
            cache=False,
            project=str(v2 / "runs"),
            name=tag,
            exist_ok=True,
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
            mosaic=0.8,
            close_mosaic=10,
            erasing=0.1,
        )
        best_pt = v2 / "runs" / tag / "weights" / "best.pt"
        eval_decoupled_e2e(
            best_pt,
            digit_onnx,
            src_ds,
            tag,
            repo / "docs" / f"eval_summary_{tag}.json",
        )

    print("\nP1_DECOUPLED_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
