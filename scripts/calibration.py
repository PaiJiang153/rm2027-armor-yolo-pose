#!/usr/bin/env python3
"""Build and validate an eight-class, train-only calibration set for OpenVINO / RDK X5."""

import argparse
import hashlib
import json
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7")
MANIFEST = "calibration.json"


def _frame(name):
    match = re.fullmatch(r"([BR][1347])_([a-zA-Z0-9-]+)_f[0-9]+(_bg)?\.jpg", name)
    if not match:
        raise ValueError(f"Cannot identify class and source video of {name!r}")
    return match.groups()


def _validate_groups(groups):
    train, val, test = (set(groups[split]) for split in ("train", "val", "test"))
    if not train or not val:
        raise ValueError("Calibration requires nonempty train and val splits")
    overlap = (train & val) | (train & test) | (val & test)
    if overlap:
        raise ValueError(f"Overlapping video groups across splits: {sorted(overlap)}")


def _dataset_groups(dataset):
    groups = {}
    for split in ("train", "val", "test"):
        folder = dataset / "images" / split
        groups[split] = sorted({_frame(p.name)[1] for p in folder.glob("*.jpg")})
    _validate_groups(groups)
    return groups


def _pick(paths, count, seed):
    """Round-robin over classes and videos, independent of directory enumeration order."""
    if count <= 0 or count % len(CLASSES):
        raise ValueError("Sample count must be a positive multiple of eight")
    pools = {cls: defaultdict(list) for cls in CLASSES}
    for p in sorted(paths):
        cls, group, background = _frame(p.name)
        if not background:
            pools[cls][group].append(p)
    rng = random.Random(seed)
    per_class = count // len(CLASSES)
    columns = []
    for cls, videos in pools.items():
        groups = list(videos)
        rng.shuffle(groups)
        for frames in videos.values():
            rng.shuffle(frames)
        selected = []
        while groups and len(selected) < per_class:
            for group in groups:
                selected.append(videos[group].pop())
            groups = [g for g in groups if videos[g]]
        if len(selected) < per_class:
            raise ValueError(f"Need {per_class} positive training frames for {cls}, got {len(selected)}")
        columns.append(selected[:per_class])
    return [p for row in zip(*columns) for p in row]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_size(width, height):
    if any(type(value) is not int or value <= 0 or value % 32 for value in (width, height)):
        raise ValueError("Input width and height must be positive multiples of 32")


def calibration_images(directory, count=None, dataset=None, *, width=640, height=640):
    """Reject legacy val caches, unexpected images, and changed calibration inputs."""
    _check_size(width, height)
    manifest = directory / MANIFEST
    if not manifest.is_file():
        raise ValueError(f"{manifest} is missing. Use scripts/calibration.py with a new output directory.")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if info.get("format") == 1:
        saved_size = (640, 640)  # The original manifest only supported 640x640.
    elif info.get("format") == 2:
        saved_size = info.get("width"), info.get("height")
        _check_size(*saved_size)
    else:
        raise ValueError(f"Unknown calibration format in {manifest}")
    if saved_size != (width, height):
        raise ValueError(
            f"Calibration size mismatch: expected {width}x{height}, got {saved_size} in {manifest}"
        )
    groups = info["groups"]
    _validate_groups(groups)
    if dataset is not None and _dataset_groups(dataset) != groups:
        raise ValueError("Calibration split differs from the current dataset")
    files = info["samples"]
    paths = {p.name: p for p in directory.glob("*.jpg")}
    if not paths or set(paths) != set(files):
        raise ValueError(f"Missing or unexpected calibration images in {directory}")
    for name, entry in files.items():
        _, group, background = _frame(name)
        if group not in groups["train"] or background or _sha(paths[name]) != entry["sha256"]:
            raise ValueError(f"Invalid calibration frame: {name}")
        frame = cv2.imread(str(paths[name]))
        if frame is None or frame.shape != (height, width, 3):
            raise ValueError(f"Expected a readable {width}x{height} calibration image: {name}")
        if dataset is not None and _sha(dataset / "images/train" / name) != entry["source_sha256"]:
            raise ValueError(f"Training image changed: {name}")
    return _pick(paths.values(), len(paths) if count is None else count, info["seed"])


def prepare_calibration(dataset, directory, count=80, seed=42, *, width=640, height=640):
    _check_size(width, height)
    dataset, directory = Path(dataset), Path(directory)
    groups = _dataset_groups(dataset)
    positive = []
    for image in (dataset / "images/train").glob("*.jpg"):
        cls, _, background = _frame(image.name)
        if background:
            continue
        label = dataset / "labels/train" / (image.stem + ".txt")
        lines = label.read_text(encoding="utf-8").strip().splitlines()
        if not lines:
            continue
        if any(int(line.split()[0]) != CLASSES.index(cls) for line in lines):
            raise ValueError(f"Expected eight-class labels matching {cls} in {label}")
        positive.append(image)
    picked = _pick(positive, count, seed)

    if directory.exists() and any(directory.iterdir()):
        existing = calibration_images(directory, dataset=dataset, width=width, height=height)
        manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
        if manifest["seed"] != seed or {p.name for p in picked} != {p.name for p in existing}:
            raise ValueError(f"Calibration selection changed. Choose a new directory instead of {directory}.")
        print(f"[OK] Verified existing calibration set in {directory}")
        return existing

    # Never leave a partial cache that a subsequent export might accept.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as work:
        dest = Path(work) / "calib"
        dest.mkdir()
        samples = {}
        for src in picked:
            image = cv2.imread(str(src))
            if image is None:
                raise ValueError(f"Unreadable training image: {src}")
            h, w = image.shape[:2]
            scale = min(width / w, height / h)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            canvas[:nh, :nw] = cv2.resize(image, (nw, nh))
            out = dest / src.name
            if not cv2.imwrite(str(out), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise OSError(f"Could not write {out}")
            samples[src.name] = {"sha256": _sha(out), "source_sha256": _sha(src)}
        info = {
            "format": 2,
            "width": width,
            "height": height,
            "groups": groups,
            "seed": seed,
            "samples": samples,
        }
        (dest / MANIFEST).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        dest.rename(directory)
    print(f"[OK] {count} calibration images from train ({count // 8} per class) -> {directory}")
    return calibration_images(directory, width=width, height=height)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Eight-class dataset_pose directory")
    parser.add_argument("--out", required=True, type=Path, help="New calibration directory")
    parser.add_argument("--count", type=int, default=80, help="Positive multiple of eight")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    args = parser.parse_args()
    prepare_calibration(args.dataset, args.out, args.count, args.seed, width=args.width, height=args.height)
