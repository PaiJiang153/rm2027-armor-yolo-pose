#!/usr/bin/env python3
"""Compare a deployed OpenVINO detector against reviewed labels and known training distractors."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SP = ROOT / "sp_vision_25"
CLASSES = ("B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7")
DIGIT = {"one": "1", "three": "3", "four": "4", "sentry": "7", "not_armor": "?"}


def box(cx, cy, width, height, w, h):
    return ((cx - width / 2) * w, (cy - height / 2) * h, width * w, height * h)


def iou(a, b):
    x, y, w, h = a
    u, v, p, q = b
    overlap = max(0, min(x + w, u + p) - max(x, u)) * max(0, min(y + h, v + q) - max(y, v))
    return overlap / max(w * h + p * q - overlap, 1e-9)


def match(gt, preds, threshold):
    """Descending IoU, class-agnostic. Neither box can be matched twice."""
    edges = sorted(((iou(a, b), i, j) for i, a in enumerate(gt) for j, b in enumerate(preds)), reverse=True)
    used, pairs = set(), {}
    for overlap, i, j in edges:
        if overlap >= threshold and i not in pairs and j not in used:
            pairs[i] = (j, overlap)
            used.add(j)
    return pairs


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_predictions(path, expected):
    frames = defaultdict(list)
    for row in read_csv(path):
        frames[row["file"]].append(row)
    if not frames or set(frames) != set(expected):
        raise ValueError(f"{path}: missing or unexpected frames")
    for name, rows in frames.items():
        r = rows[0]
        if any(row[k] != r[k] for row in rows for k in ("width", "height", "n", "detect_ms")):
            raise ValueError(f"{name}: inconsistent rows")
        preds = []
        for row in rows:
            if row["color"]:
                cls = {"blue": "B", "red": "R"}[row["color"]] + DIGIT[row["name"]]
                b = tuple(float(row[k]) for k in "xywh")
                pts = np.array([float(row[k + a]) for k in ("tl", "bl", "br", "tr") for a in "xy"]).reshape(
                    4, 2
                )
                if not np.isfinite(b).all() or not np.isfinite(pts).all() or min(b[2:]) <= 0:
                    raise ValueError(f"{name}: invalid prediction geometry")
                preds.append((cls, b, pts))
        if len(preds) != int(r["n"]) or len(rows) != max(1, len(preds)):
            raise ValueError(f"{name}: prediction count mismatch")
        yield name, int(r["width"]), int(r["height"]), float(r["detect_ms"]), preds


EXTRA_FIELDS = ["image", "pred", "best_iou", "x", "y", "w", "h"]


def score(dataset, pred_csv, threshold, *, review=None):
    names = [p.name for p in (dataset / "images/val").glob("*.jpg")]
    corners, latency, detail = [], [], []
    total = Counter()
    by_class = defaultdict(Counter)
    for name, w, h, ms, preds in read_predictions(pred_csv, names):
        latency.append(ms)
        gt = []
        for line in (dataset / "labels/val" / Path(name).with_suffix(".txt")).read_text().splitlines():
            if not line.strip():
                continue
            v = np.array(line.split(), dtype=float)
            pts = v[5:].reshape(4, 3)[:, :2] * [w, h]
            tl, bl, br, tr = pts
            norm = np.linalg.norm
            aspect = (norm(tl - tr) + norm(bl - br)) / max(norm(tl - bl) + norm(tr - br), 1e-6)
            gt.append((CLASSES[int(v[0])], box(*v[1:5], w, h), pts, "front" if aspect >= 0.40 else "side"))
        pairs = match([x[1] for x in gt], [x[1] for x in preds], threshold)
        matched = {j for j, _ in pairs.values()}
        if review is not None:
            for j, (label, rect, _) in enumerate(preds):
                if j not in matched:
                    nearest = max((iou(rect, item[1]) for item in gt), default=0)
                    review.append([name, label, round(nearest, 5), *rect])
        total.update(
            predictions=len(preds),
            unmatched_predictions=len(preds) - len(pairs),
            unmatched_with_id=sum(j not in matched and cls[1] != "?" for j, (cls, _, _) in enumerate(preds)),
        )
        for i, (cls, _, pts, view) in enumerate(gt):
            correct_color = False
            code, result, overlap = "", "miss", 0
            if i in pairs:
                j, overlap = pairs[i]
                code, _, k = preds[j]
                correct_color = code[0] == cls[0]
                result = (
                    "color"
                    if not correct_color
                    else "unknown"
                    if code[1] == "?"
                    else "correct"
                    if code == cls
                    else "digit"
                )
                corners.extend(np.linalg.norm(pts - k, axis=1) * 640 / max(w, h))
            counts = {
                "gt": 1,
                "color_loc": int(correct_color),
                "front": int(view == "front"),
                "front_id_ok": int(view == "front" and code == cls),
                "incorrect_id": int(bool(code) and code[1] != "?" and code != cls),
                "side": int(view == "side"),
                "side_color_loc": int(view == "side" and correct_color),
            }
            total.update(counts)
            by_class[cls].update(counts)
            detail.append(
                {
                    "image": name,
                    "line": i + 1,
                    "gt": cls,
                    "view": view,
                    "pred": code,
                    "iou": round(overlap, 5),
                    "outcome": result,
                }
            )
    if not total["gt"]:
        raise ValueError("Empty validation labels")
    duration = latency[10:] if len(latency) > 10 else latency

    def quantile(a, q):
        return round(float(np.percentile(a, q)), 4) if len(a) else None

    return dict(
        **total,
        frames=len(latency),
        corner_p95_px640=quantile(corners, 95),
        detect_p50_ms=quantile(duration, 50),
        detect_p95_ms=quantile(duration, 95),
        by_class=by_class,
    ), detail


def training_probe(distractors, path):
    """Report overlap on the same 314 reviewed crops. Not an independent test metric."""
    n, named = 0, 0
    for name, w, h, _, preds in read_predictions(path, distractors):
        gt = box(*distractors[name], w, h)
        overlap = [p for p in preds if iou(gt, p[1]) >= 0.50]
        n += int(bool(overlap))
        named += int(any(p[0][1] != "?" for p in overlap))
    return {"regions": len(distractors), "matched": n, "identified": named}


def background_probe(dataset, folder):
    """Take ten top strips per validation video, outside all reviewed foreground boxes."""
    groups = defaultdict(list)
    for path in sorted((dataset / "images/val").glob("*.jpg")):
        groups[path.name.split("_")[1]].append(path)
    names = []
    for group, files in sorted(groups.items()):
        for idx in np.linspace(0, len(files) - 1, min(len(files), 10), dtype=int):
            source = files[idx]
            label = dataset / "labels/val" / (source.stem + ".txt")
            for line in label.read_text().splitlines():
                coords = list(map(float, line.split()))
                if min(coords[2] - coords[4] / 2, *coords[6::3]) * 1080 < 420:
                    raise ValueError(f"Object in background crop: {source}")
            frame = cv2.imread(str(source))
            if frame is None or frame.shape[:2] != (1080, 1920):
                raise ValueError(f"Invalid source for {group}: {source}")
            if not cv2.imwrite(str(folder / source.name), frame[:400, 1120:]):
                raise OSError(source.name)
            names.append(source.name)
    return names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True, help="OpenVINO model XML")
    p.add_argument("--digit", type=Path, default=ROOT / "weights/digit_cls/rm2027_digit_cls.onnx")
    p.add_argument("--binary", type=Path, default=SP / "build/rm2027_verify_test")
    p.add_argument("--min-confidence", type=float, default=0.50)
    p.add_argument(
        "--digit-min-aspect",
        type=float,
        default=0.40,
        help="Gate applied to predictions. Ground truth grouping remains fixed at 0.40.",
    )
    args = p.parse_args()
    if not 0 < args.min_confidence < 1 or not 0 < args.digit_min_aspect <= 1:
        p.error("Invalid detector threshold or digit aspect ratio")
    ds, out = args.dataset.resolve(strict=True), args.out.resolve()
    model, digit = args.model.resolve(strict=True), args.digit.resolve(strict=True)
    binary = args.binary.resolve(strict=True)
    out.mkdir(parents=True, exist_ok=False)
    config = (SP / "configs/rm2027.yaml").read_text()
    for key, value in [
        ("yolo11_rm2027_model_path", str(model)),
        ("digit_cls_model_path", str(digit)),
        ("min_confidence", args.min_confidence),
        ("digit_min_aspect", args.digit_min_aspect),
        ("auto_fire", False),
    ]:
        config, n = re.subn(
            "^" + key + ":.*$",
            lambda _, key=key, value=value: key + ": " + json.dumps(value),
            config,
            flags=re.MULTILINE,
        )
        if n != 1:
            raise ValueError(f"Missing or duplicated config key: {key}")
    cfg = out / "config.yaml"
    cfg.write_text(config)

    def run(folder, name):
        with (out / (name + ".log")).open("w") as log:
            subprocess.run([binary, cfg, folder, out / (name + ".csv")], cwd=SP, check=True, stdout=log)

    run(ds / "images/val", "val")
    extras = []
    summary, detail = score(ds, out / "val.csv", 0.5, review=extras)
    summary["parameters"] = {
        key: float(re.search(rf"^{key}:\s*([0-9.]+)", config, flags=re.MULTILINE).group(1))
        for key in ("min_confidence", "digit_min_aspect", "digit_min_confidence", "nms_threshold")
    }
    summary["color_loc_iou70"] = score(ds, out / "val.csv", 0.7)[0]["color_loc"]
    with (out / "per_label.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    with (out / "unmatched.csv").open("w", newline="") as f:
        csv.writer(f).writerows([EXTRA_FIELDS, *extras])
    distractors = {
        r["image"]: tuple(float(r[k]) for k in ("cx", "cy", "w", "h"))
        for r in read_csv(ROOT / "data/v3_review.csv")
        if r["split"] == "train" and float(r["cx"]) > 0.95 and float(r["cy"]) < 0.30
    }
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for name in distractors:
            (Path(tmp) / name).symlink_to((ds / "images/train" / name).resolve(strict=True))
        run(Path(tmp), "training_probe")
    summary["training_probe"] = training_probe(distractors, out / "training_probe.csv")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        names = background_probe(ds, Path(tmp))
        run(Path(tmp), "background")
    negatives = [preds for *_, preds in read_predictions(out / "background.csv", names)]
    summary["val_background"] = {
        "crops": len(names),
        "nonempty": sum(map(bool, negatives)),
        "predictions": sum(map(len, negatives)),
    }
    summary["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (model, model.with_suffix(".bin"), digit)
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in summary.items() if k not in ("by_class", "sha256")})


if __name__ == "__main__":
    main()
