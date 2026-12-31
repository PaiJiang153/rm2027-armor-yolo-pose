#!/usr/bin/env python3
"""Apply the reviewed corrections to a NEW V2-derived dataset. Keep source data intact."""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLASSES = ("B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def pose_line(cls, points):
    p = np.asarray(points, dtype=float).reshape(4, 2)
    if not (
        np.isfinite(p).all()
        and (p >= 0).all()
        and (p < [1920, 1080]).all()
        and cv2.isContourConvex(p.astype(np.float32))
        and cv2.contourArea(p.astype(np.float32), oriented=True) < 0
    ):
        raise ValueError(f"Invalid TL BL BR TR polygon: {points}")
    p /= [1920, 1080]
    lo, hi = p.min(0), p.max(0)
    return " ".join(
        [
            str(cls),
            *(f"{v:.6f}" for v in [*((lo + hi) / 2), *(hi - lo)]),
            *(f"{x:.6f} {y:.6f} 2" for x, y in p),
        ]
    )


def clean_labels(lines, drops, additions, cls):
    for n, digest in drops.items():
        if not 1 <= n <= len(lines) or hashlib.sha256(lines[n - 1].encode()).hexdigest() != digest:
            raise ValueError(f"Stale review at line {n}, check your V2 source")
    lines = list(lines)
    original_length = len(lines)
    replaced = set()
    for row in additions:
        n = int(row["replace_line"])
        if n and (n in drops or n in replaced or not 1 <= n <= original_length):
            raise ValueError(f"Invalid replacement at line {n}")
        text = pose_line(cls, [row[k + a] for k in ("tl", "bl", "br", "tr") for a in "xy"])
        if n:
            replaced.add(n)
            lines[n - 1] = text
        else:
            lines.append(text)
    return [v for n, v in enumerate(lines, 1) if n not in drops]


def apply_errata(lines, rows, cls):
    """V3.1 entries reference the original V3 file, before any edits in this batch."""
    digest = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
    drops, edits, seen = {}, [], set()
    for row in rows:
        action, n = row["action"], int(row["line"])
        if digest != row["sha256"]:
            raise ValueError("Stale V3.1 review")
        if action not in ("add", "replace", "drop") or (action == "add") != (n == 0):
            raise ValueError("Invalid V3.1 action or line")
        if n in seen or not 0 <= n <= len(lines):
            raise ValueError("Duplicate or out-of-range V3.1 line")
        seen.add(n)
        if action == "drop":
            drops[n] = hashlib.sha256(lines[n - 1].encode()).hexdigest()
        else:
            edits.append({**row, "replace_line": str(n)})
    return clean_labels(lines, drops, edits, cls)


def build(src, out, backgrounds=False, *, errata=False):
    src, out = src.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output path: {out}")
    if src in out.parents:
        raise ValueError("Output must be outside the source dataset")
    files = {r["filename"]: r for r in read_rows(REPO / "manifest.csv") if r["needs_review"] == "0"}
    drops, fixes = defaultdict(dict), defaultdict(list)
    for r in read_rows(REPO / "data/v3_review.csv"):
        drops[r["split"], r["image"]][int(r["line"])] = r["sha256"]
    for r in read_rows(REPO / "data/v3_corners.csv"):
        fixes[r["split"], r["image"]].append(r)
    updates = defaultdict(list)
    if errata:
        for r in read_rows(REPO / "data/v31_review.csv"):
            updates[r["split"], r["image"]].append(r)
    groups, stats = {}, {}
    seen = set()
    pools = defaultdict(list)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        tmp = Path(temp) / "stage"
        tmp.mkdir()
        for split in ("train", "val"):
            counts = Counter()
            groups[split] = set()
            images, labels = tmp / "images" / split, tmp / "labels" / split
            for folder in (images, labels):
                folder.mkdir(parents=True)
            for path in sorted((src / "images" / split).glob("*.jpg")):
                key = split, path.name
                r = files.pop(path.name)
                group = r["video_group"]
                groups[split].add(group)
                orig = src / "labels" / split / (path.stem + ".txt")
                lines = orig.read_text().splitlines()
                if len(lines) != int(r["n_dets"]) or not all(
                    int(line.split()[0]) == int(r["cls_id"]) for line in lines
                ):
                    raise ValueError(f"Unexpected source labels: {orig}")
                if key in fixes or key in updates:
                    image = cv2.imread(str(path))
                    if image is None or image.shape[:2] != (1080, 1920):
                        raise ValueError(f"Unexpected source resolution: {path}")
                try:
                    lines = clean_labels(lines, drops.get(key, {}), fixes.get(key, []), int(r["cls_id"]))
                    if key in updates:
                        lines = apply_errata(lines, updates[key], int(r["cls_id"]))
                        actions = Counter(row["action"] for row in updates[key])
                        counts.update(
                            removed=actions["drop"], added=actions["add"], replaced=actions["replace"]
                        )
                except ValueError as e:
                    raise ValueError(f"{orig}: {e}") from e
                if not lines:
                    raise ValueError(f"Review left an unverified empty frame: {orig}")
                (images / path.name).symlink_to(path.resolve(strict=True))
                (labels / orig.name).write_text("\n".join(lines) + "\n")
                seen.add(key)
                counts.update(
                    images=1,
                    labels=len(lines),
                    removed=len(drops.get(key, {})),
                    added=sum(i["replace_line"] == "0" for i in fixes.get(key, [])),
                    replaced=sum(i["replace_line"] != "0" for i in fixes.get(key, [])),
                )
                if split == "train":
                    pools[group].append((path, lines))
            stats[split] = dict(counts, videos=len(groups[split]))
        if files or (set(drops) | set(fixes) | set(updates)) - seen or groups["train"] & groups["val"]:
            raise ValueError("Incomplete, stale or overlapping splits")
        negatives = []
        if backgrounds:
            # Audited fixed cameras only: the top 400 rows contain shelves and lights.
            # Sample across the training videos. Never use held-out imagery.
            for group, items in sorted(pools.items()):
                for i, idx in enumerate(np.linspace(0, len(items) - 1, min(4, len(items)), dtype=int)):
                    path, lines = items[idx]
                    if min(float(k) for line in lines for k in line.split()[6::3]) < 420 / 1080:
                        raise ValueError(f"Foreground intersects negative crop: {path}")
                    image = cv2.imread(str(path))
                    if image is None or image.shape[:2] != (1080, 1920):
                        raise ValueError(f"Unexpected image dimensions: {path}")
                    x = [0, 1120, 560, 1120][i]
                    name = path.stem + "_bg.jpg"
                    if not cv2.imwrite(str(tmp / "images/train" / name), image[:400, x : x + 800]):
                        raise OSError(name)
                    (tmp / "labels/train" / (Path(name).stem + ".txt")).touch()
                    negatives.append({"file": name, "source": path.name, "crop_xywh": [x, 0, 800, 400]})
            stats["train"]["images"] += len(negatives)
        stats["train"]["background_crops"] = len(negatives)
        config = (
            f"path: {json.dumps(str(out))}\ntrain: images/train\nval: images/val\nkpt_shape: [4, 3]\nnames:\n"
        )
        (tmp / "dataset.yaml").write_text(config + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
        (tmp / "review.json").write_text(
            json.dumps(
                {
                    "revision": "3.1" if errata else "3",
                    "stats": stats,
                    "groups": {k: sorted(v) for k, v in groups.items()},
                    "backgrounds": negatives,
                },
                indent=2,
            )
            + "\n"
        )
        tmp.rename(out)
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backgrounds", action="store_true")
    parser.add_argument(
        "--errata", action="store_true", help="Apply V3.1 review after the base V3 corrections"
    )
    args = parser.parse_args()
    build(args.src, args.out, args.backgrounds, errata=args.errata)
