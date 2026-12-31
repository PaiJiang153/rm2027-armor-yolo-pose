#!/usr/bin/env python3
"""Render an annotated inference demo video on an unseen held-out validation video."""

import csv
import hashlib
import random
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from rm2027_pipeline import CLASS_NAMES, list_remote_zip_videos, stream_download_video

WORKDIR = Path("/root/autodl-tmp/rm2027_armor_pipeline")
WEIGHTS = WORKDIR / "runs" / "rm2027_yolo11s_pose" / "weights" / "best.pt"
OUT_MP4 = WORKDIR / "exports" / "demo_val_unseen_yolo11s_pose.mp4"


def main():
    # Find which video_groups are in held-out val
    val_groups = set()
    for p in (WORKDIR / "dataset_pose" / "images" / "val").glob("*.jpg"):
        # filename format: {cls}_{vgroup}_f{frame}.jpg
        parts = p.stem.split("_")
        if len(parts) >= 3:
            val_groups.add(parts[1])

    videos = list_remote_zip_videos()
    val_videos = []
    for v in videos:
        vg = hashlib.md5(v["path"].encode("utf-8")).hexdigest()[:10]
        if vg in val_groups:
            val_videos.append(v)

    # Pick a representative medium-size unseen val video (e.g., 3m or 2m so armor plates are clearly visible)
    val_videos.sort(key=lambda x: x["comp_sz"])
    # Prefer a ~140-260MB 3m/2m video for fast download + crisp visual showcase
    chosen = val_videos[min(1, len(val_videos) - 1)]
    for v in val_videos:
        if "距离≈3m" in v["path"] or "距离≈2m" in v["path"]:
            chosen = v
            break

    print(f"Chosen unseen VAL video: {chosen['path']} ({chosen['comp_sz']/1e6:.1f} MB)", flush=True)
    tmp_mp4 = WORKDIR / "tmp_videos" / "demo_src.mp4"
    tmp_mp4.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stream_download_video(chosen, tmp_mp4)
    print(f"Downloaded in {time.time() - t0:.1f}s", flush=True)

    model = YOLO(str(WEIGHTS))
    cap = cv2.VideoCapture(str(tmp_mp4))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # Output smooth 30fps 1280x720 video (stride 2 for 60fps source)
    stride = max(1, int(round(src_fps / 30.0)))
    out_fps = src_fps / stride
    out_w, out_h = 1280, 720

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    raw_out = WORKDIR / "tmp_videos" / "demo_raw.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_out), fourcc, out_fps, (out_w, out_h))

    corner_colors = [(0, 0, 255), (0, 255, 255), (255, 255, 0), (255, 0, 255)]
    idx, written, det_frames = 0, 0, 0
    infer_ms = []

    while True:
        if idx % stride != 0:
            if not cap.grab():
                break
            idx += 1
            continue
        ret, frame = cap.read()
        if not ret:
            break

        vis = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        t_inf = time.perf_counter()
        res = model.predict(vis, imgsz=640, conf=0.35, verbose=False)[0]
        dt = (time.perf_counter() - t_inf) * 1000.0
        infer_ms.append(dt)

        n_det = 0
        if res.keypoints is not None and len(res.keypoints.xy) > 0:
            kpts_all = res.keypoints.xy.cpu().numpy()
            cls_all = res.boxes.cls.cpu().numpy().astype(int)
            conf_all = res.boxes.conf.cpu().numpy()
            n_det = len(kpts_all)
            det_frames += 1

            for kpts, cid, conf in zip(kpts_all, cls_all, conf_all):
                cname = CLASS_NAMES[cid]
                quad_col = (255, 180, 0) if cname.startswith("B") else (0, 120, 255)
                pts_i = kpts.astype(np.int32)
                cv2.polylines(vis, [pts_i], True, (0, 255, 0), 2, cv2.LINE_AA)
                for k, (px, py) in enumerate(pts_i):
                    cv2.circle(vis, (int(px), int(py)), 4, corner_colors[k], -1, cv2.LINE_AA)
                    cv2.putText(vis, str(k), (int(px) + 4, int(py) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, corner_colors[k], 1, cv2.LINE_AA)
                txt = f"{cname} {conf:.2f}"
                tx, ty = int(pts_i[0][0]), max(22, int(pts_i[0][1]) - 8)
                cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, quad_col, 2, cv2.LINE_AA)

        hud = f"RM2027 YOLO11s-Pose (Unseen Val) | Frame {written:04d} | Dets: {n_det} | GPU: {dt:.1f}ms"
        cv2.putText(vis, hud, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, hud, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(vis)
        written += 1
        idx += 1

    cap.release()
    writer.release()
    tmp_mp4.unlink(missing_ok=True)

    # Re-encode to H.264 if ffmpeg is available so browsers/Ubuntu player play smoothly
    import shutil, subprocess
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_out), "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", str(OUT_MP4)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw_out.unlink(missing_ok=True)
    else:
        raw_out.rename(OUT_MP4)

    print(
        f"DEMO_VIDEO_DONE: {OUT_MP4} ({OUT_MP4.stat().st_size/1e6:.2f} MB) | "
        f"frames={written} | det_rate={det_frames/max(written,1)*100:.1f}% | mean_infer={np.mean(infer_ms):.2f}ms | src={chosen['path']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
