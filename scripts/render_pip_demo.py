#!/usr/bin/env python3
"""Render a sleek top-right stabilized 4K-cropped PiP demo video on an unseen 5m validation video using OpenVINO."""

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from PIL import Image, ImageDraw, ImageFont

from rm2027_pipeline import CLASS_NAMES, list_remote_zip_videos, stream_download_video

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
]


def load_font(size: int):
    for fp in FONT_CANDIDATES:
        if Path(fp).is_file():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def ov_predict(compiled_model, bgr: np.ndarray, conf_thresh: float = 0.35, nms_thresh: float = 0.35):
    h, w = bgr.shape[:2]
    scale = 640.0 / max(h, w)
    nw, nh = int(w * scale), int(h * scale)
    canvas = np.zeros((640, 640, 3), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
    nchw = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None, ...]

    out = compiled_model([nchw])[0][0].T  # [8400, 24]
    cls_scores = out[:, 4:12]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(out)), cls_ids]
    keep_mask = confs >= conf_thresh
    if not np.any(keep_mask):
        return []

    sub = out[keep_mask]
    sub_cls = cls_ids[keep_mask]
    sub_conf = confs[keep_mask]

    cx, cy, bw, bh = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
    x1 = ((cx - 0.5 * bw) / scale).astype(int)
    y1 = ((cy - 0.5 * bh) / scale).astype(int)
    ww = (bw / scale).astype(int)
    hh = (bh / scale).astype(int)
    boxes = np.stack([x1, y1, ww, hh], axis=1).tolist()

    indices = cv2.dnn.NMSBoxes(boxes, sub_conf.tolist(), conf_thresh, nms_thresh)
    dets = []
    for i in np.asarray(indices).ravel():
        kpts_raw = sub[i, 12:24].reshape(4, 3)
        pts = np.stack([kpts_raw[:, 0] / scale, kpts_raw[:, 1] / scale], axis=1).astype(np.float32)
        dets.append({
            "cls_id": int(sub_cls[i]),
            "cls_name": CLASS_NAMES[int(sub_cls[i])],
            "conf": float(sub_conf[i]),
            "pts": pts,  # 0:TL, 1:BL, 2:BR, 3:TR
        })
    dets.sort(key=lambda d: d["conf"], reverse=True)
    return dets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/data/rm2027_armor_pipeline/rm2027-armor-yolo-pose")
    parser.add_argument("--model", default="weights/yolo11s_pose/openvino_fp16/best.xml")
    parser.add_argument("--video-substr", default="距离≈5m、相机高度≈60cm平视/红方/7号/2.mp4")
    parser.add_argument("--out", default="docs/demo_pip_5m_unseen_R7.mp4")
    parser.add_argument("--max-sec", type=float, default=14.0)
    args = parser.parse_args()

    repo = Path(args.repo)
    model_xml = repo / args.model
    out_mp4 = repo / args.out

    # 1. Stream unseen 5m validation video from official RoboMaster archive
    videos = list_remote_zip_videos()
    matched = [v for v in videos if args.video_substr in v["path"]]
    if not matched:
        raise FileNotFoundError(f"Video matching '{args.video_substr}' not found")
    chosen = matched[0]
    tmp_src = Path("/data/rm2027_armor_pipeline/_pip_src.mp4")
    if not tmp_src.is_file():
        print(f"Downloading unseen 5m video ({chosen['comp_sz']/1e6:.1f} MB): {chosen['path']}", flush=True)
        t0 = time.time()
        stream_download_video(chosen, tmp_src)
        print(f"Downloaded in {time.time() - t0:.1f}s", flush=True)

    # 2. Compile OpenVINO FP16 model on CPU (THROUGHPUT/multi-thread)
    core = ov.Core()
    ov_model = core.read_model(str(model_xml))
    compiled = core.compile_model(ov_model, "CPU")
    print(f"Loaded OpenVINO model: {model_xml}", flush=True)

    cap = cv2.VideoCapture(str(tmp_src))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    stride = max(1, int(round(src_fps / 30.0)))
    out_fps = src_fps / stride
    max_frames = int(args.max_sec * out_fps)

    out_w, out_h = 1280, 720
    pip_w, pip_h = 440, 290
    bar_h = 44
    margin = 16
    pip_x0 = out_w - pip_w - margin
    pip_y0 = margin

    raw_mp4 = Path("/data/rm2027_armor_pipeline/_pip_raw.mp4")
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))

    font_lbl = load_font(17)
    font_bar = load_font(20)
    font_tag = load_font(14)

    ema_cx, ema_cy, ema_half = None, None, None
    last_det = None
    frame_idx, written, hits = 0, 0, 0
    t_start = time.time()

    while written < max_frames:
        if frame_idx % stride != 0:
            if not cap.grab():
                break
            frame_idx += 1
            continue
        ret, frame_4k = cap.read()
        if not ret:
            break

        h4k, w4k = frame_4k.shape[:2]
        dets = ov_predict(compiled, frame_4k, conf_thresh=0.35)
        det = dets[0] if dets else None
        if det is not None:
            hits += 1
            last_det = det
            pts = det["pts"]
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            span = max(float(pts[:, 0].max() - pts[:, 0].min()), float(pts[:, 1].max() - pts[:, 1].min()))
            target_half = max(65.0, span * 1.45)
            if ema_cx is None:
                ema_cx, ema_cy, ema_half = cx, cy, target_half
            else:
                ema_cx = 0.72 * ema_cx + 0.28 * cx
                ema_cy = 0.72 * ema_cy + 0.28 * cy
                ema_half = 0.85 * ema_half + 0.15 * target_half

        # Base clean 1280x720 frame
        base = cv2.resize(frame_4k, (out_w, out_h), interpolation=cv2.INTER_AREA)

        # Build stabilized high-res PiP crop from original 4K frame
        if ema_cx is not None:
            half_w = ema_half * (pip_w / float(pip_h))
            half_h = ema_half
            x1 = int(round(ema_cx - half_w))
            y1 = int(round(ema_cy - half_h))
            x2 = int(round(ema_cx + half_w))
            y2 = int(round(ema_cy + half_h))
            # Clamp while keeping aspect
            x1 = max(0, min(x1, w4k - 10))
            y1 = max(0, min(y1, h4k - 10))
            x2 = max(x1 + 10, min(x2, w4k))
            y2 = max(y1 + 10, min(y2, h4k))

            crop_4k = frame_4k[y1:y2, x1:x2]
            pip_img = cv2.resize(crop_4k, (pip_w, pip_h), interpolation=cv2.INTER_CUBIC)

            # Subtle indicator rectangle on main arena view showing where PiP is zoomed from
            sx_main, sy_main = out_w / float(w4k), out_h / float(h4k)
            cv2.rectangle(
                base,
                (int(x1 * sx_main), int(y1 * sy_main)),
                (int(x2 * sx_main), int(y2 * sy_main)),
                (180, 220, 255),
                1,
                cv2.LINE_AA,
            )

            # Draw razor-sharp 4-point quad inside PiP
            if det is not None:
                sx_pip = pip_w / float(x2 - x1)
                sy_pip = pip_h / float(y2 - y1)
                ppts = np.stack([
                    (det["pts"][:, 0] - x1) * sx_pip,
                    (det["pts"][:, 1] - y1) * sy_pip,
                ], axis=1)
                is_blue = det["cls_name"].startswith("B")
                quad_bgr = (255, 220, 60) if is_blue else (80, 235, 120)
                pts_i = np.round(ppts).astype(np.int32)
                cv2.polylines(pip_img, [pts_i], True, quad_bgr, 2, cv2.LINE_AA)
                for px, py in pts_i:
                    cv2.circle(pip_img, (int(px), int(py)), 4, (0, 230, 255), -1, cv2.LINE_AA)
                    cv2.circle(pip_img, (int(px), int(py)), 4, (20, 20, 20), 1, cv2.LINE_AA)

            # Composite PiP + sleek dark footer using Pillow for crisp anti-aliased typography
            base[pip_y0:pip_y0 + pip_h, pip_x0:pip_x0 + pip_w] = pip_img
            pil_img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img, "RGBA")

            # Outer subtle border around PiP + status bar
            draw.rectangle(
                [pip_x0, pip_y0 + pip_h, pip_x0 + pip_w, pip_y0 + pip_h + bar_h],
                fill=(22, 26, 32, 235),
            )
            draw.rectangle(
                [pip_x0 - 1, pip_y0 - 1, pip_x0 + pip_w, pip_y0 + pip_h + bar_h],
                outline=(220, 225, 235, 200),
                width=2,
            )

            # Corner labels (0 TL, 1 BL, 2 BR, 3 TR) placed cleanly outside the armor box
            if det is not None:
                labels = ["0 TL", "1 BL", "2 BR", "3 TR"]
                offsets = [(-50, -24), (-50, 8), (10, 8), (10, -24)]
                for k, (lbl, (ox, oy)) in enumerate(zip(labels, offsets)):
                    lx = int(np.clip(pip_x0 + ppts[k, 0] + ox, pip_x0 + 6, pip_x0 + pip_w - 54))
                    ly = int(np.clip(pip_y0 + ppts[k, 1] + oy, pip_y0 + 6, pip_y0 + pip_h - 24))
                    draw.text((lx + 1, ly + 1), lbl, font=font_lbl, fill=(0, 0, 0, 220))
                    draw.text((lx, ly), lbl, font=font_lbl, fill=(255, 235, 90, 255))

            # Status footer telemetry
            by = pip_y0 + pip_h + 10
            draw.text((pip_x0 + 14, by), f"Frame {frame_idx:04d}", font=font_bar, fill=(235, 238, 242, 255))
            if det is not None:
                is_blue = det["cls_name"].startswith("B")
                accent = (95, 195, 255, 255) if is_blue else (255, 105, 95, 255)
                draw.text((pip_x0 + 210, by), det["cls_name"], font=font_bar, fill=accent)
                draw.text((pip_x0 + 275, by), f"{det['conf']:.3f}", font=font_bar, fill=accent)
            else:
                draw.text((pip_x0 + 210, by), "--", font=font_bar, fill=(140, 145, 155, 255))

            # Subtle top-left badge noting unseen 5m val test
            draw.rounded_rectangle([16, 16, 368, 46], radius=6, fill=(18, 22, 28, 185))
            draw.text((26, 22), "RM2027 YOLO11s-Pose · Unseen 5m Val (OpenVINO FP16)", font=font_tag, fill=(230, 235, 242, 255))

            base = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        writer.write(base)
        written += 1
        frame_idx += 1

    cap.release()
    writer.release()
    tmp_src.unlink(missing_ok=True)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", str(out_mp4)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw_mp4.unlink(missing_ok=True)
    else:
        shutil.move(str(raw_mp4), str(out_mp4))

    print(
        f"PIP_DEMO_DONE: {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB) | "
        f"frames={written} | hit={hits}/{written} ({100.0*hits/max(written,1):.1f}%) | elapsed={time.time()-t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
