#!/usr/bin/env python3
"""RMU 2027 New Armor 4-Point YOLO Full Pipeline (Parallel Extract, Audit, Train, Eval, 3-Target Export)."""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

OFFICIAL_ZIP_URL = (
    "https://bbs-web-static.robomaster.com/upload/39696/"
    "d6ece5ff7b074ba69a902fd5429feed8/"
    "%E6%96%B0%E8%A3%85%E7%94%B2%E6%9D%BF%E8%A7%86%E9%A2%91%E7%B4%A0%E6%9D%90-%E6%97%A0%E5%A3%B0%E9%9F%B3.zip"
)
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0 Safari/537.36"

CLASS_NAMES = ["B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
POINT_ORDER = "tl_bl_br_tr"  # 0:TL -> 1:BL -> 2:BR -> 3:TR


def fetch_range(start: int, end: int, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                OFFICIAL_ZIP_URL,
                headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except Exception as e:
            wait = min(30, 2 * (attempt + 1))
            print(f"[WARN] Range {start}-{end} attempt {attempt+1} failed ({e}), retry in {wait}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Range {start}-{end} failed after retries")


def list_remote_zip_videos():
    req = urllib.request.Request(OFFICIAL_ZIP_URL, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        total_size = int(resp.headers["Content-Length"])

    tail_len = min(262144, total_size)
    tail = fetch_range(total_size - tail_len, total_size - 1)
    z64_loc = tail.rfind(b"PK\x06\x07")
    if z64_loc != -1:
        z64_eocd_off = struct.unpack_from("<Q", tail, z64_loc + 8)[0]
        z64 = fetch_range(z64_eocd_off, z64_eocd_off + 55)
        cd_size, cd_offset = struct.unpack_from("<QQ", z64, 40)
    else:
        eocd_pos = tail.rfind(b"PK\x05\x06")
        cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)

    cd = fetch_range(cd_offset, cd_offset + cd_size - 1)
    pos, videos = 0, []
    while pos < len(cd):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            break
        method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack_from("<IIHHH", cd, pos + 20)
        local_off = struct.unpack_from("<I", cd, pos + 42)[0]
        fn_bytes = cd[pos + 46:pos + 46 + fn_len]
        extra = cd[pos + 46 + fn_len:pos + 46 + fn_len + ex_len]
        ep = 0
        while ep + 4 <= len(extra):
            eid, esz = struct.unpack_from("<HH", extra, ep)
            if eid == 0x0001:
                ed = extra[ep + 4:ep + 4 + esz]
                idx = 0
                if uncomp_sz == 0xFFFFFFFF:
                    uncomp_sz = struct.unpack_from("<Q", ed, idx)[0]; idx += 8
                if comp_sz == 0xFFFFFFFF:
                    comp_sz = struct.unpack_from("<Q", ed, idx)[0]; idx += 8
                if local_off == 0xFFFFFFFF:
                    local_off = struct.unpack_from("<Q", ed, idx)[0]; idx += 8
                break
            ep += 4 + esz
        fn = fn_bytes.decode("utf-8", errors="replace")
        if fn.lower().endswith(".mp4"):
            videos.append({
                "path": fn,
                "method": method,
                "comp_sz": comp_sz,
                "uncomp_sz": uncomp_sz,
                "local_off": local_off,
            })
        pos += 46 + fn_len + ex_len + cm_len
    return videos


def parse_gt_from_path(rel_path: str):
    color = "red" if "红方" in rel_path else "blue"
    m = re.search(r"([1-8])号", rel_path)
    num = m.group(1) if m else "7"
    cls_name = f"{'R' if color == 'red' else 'B'}{num}"
    return color, cls_name, CLASS_TO_ID[cls_name]


def order_four_points(pts: np.ndarray, mode: str = "tl_bl_br_tr") -> np.ndarray:
    """Sort by Y first (top 2 vs bottom 2), then by X within each pair.
    Crucial for skinny tilted side armors where X(TL) > X(BR) under perspective slant!
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    idx_y = np.argsort(pts[:, 1])
    top_pts, bot_pts = pts[idx_y[:2]], pts[idx_y[2:]]
    tl, tr = top_pts[np.argsort(top_pts[:, 0])]
    bl, br = bot_pts[np.argsort(bot_pts[:, 0])]
    if mode == "tl_bl_br_tr":
        return np.array([tl, bl, br, tr], dtype=np.float32)
    return np.array([tl, tr, br, bl], dtype=np.float32)


def fit_perspective_quad(hull: np.ndarray) -> np.ndarray:
    """Fit a true perspective quadrilateral (handles oblique slanted parallelograms cleanly)."""
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)

    # Fallback: top/bottom y-strip extremes preserve tilted parallelogram geometry
    pts = hull.reshape(-1, 2).astype(np.float32)
    ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
    if ymax - ymin < 4.0:
        return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    top_band = pts[pts[:, 1] <= ymin + 0.35 * (ymax - ymin)]
    bot_band = pts[pts[:, 1] >= ymax - 0.35 * (ymax - ymin)]
    if len(top_band) >= 2 and len(bot_band) >= 2:
        tl = top_band[int(np.argmin(top_band[:, 0]))]
        tr = top_band[int(np.argmax(top_band[:, 0]))]
        bl = bot_band[int(np.argmin(bot_band[:, 0]))]
        br = bot_band[int(np.argmax(bot_band[:, 0]))]
        cand = np.array([tl, bl, br, tr], dtype=np.float32)
        if cv2.contourArea(cand) > 10.0:
            return cand
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def quad_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    x1a, y1a = q1[:, 0].min(), q1[:, 1].min()
    x2a, y2a = q1[:, 0].max(), q1[:, 1].max()
    x1b, y1b = q2[:, 0].min(), q2[:, 1].min()
    x2b, y2b = q2[:, 0].max(), q2[:, 1].max()
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-5, (x2a - x1a) * (y2a - y1a))
    area_b = max(1e-5, (x2b - x1b) * (y2b - y1b))
    return float(inter / (area_a + area_b - inter + 1e-5))


def detect_new_armor_quads(bgr: np.ndarray, target_color: str):
    """V2 RMU 2027 closed-LED armor quad detector:
    Pass 1: Strict closed-LED primary armor detector (zero background FP).
    Pass 2: Primary-anchored extreme-yaw narrow side-armor recovery (aspect down to 0.12)
            for dual-armor whole-robot EKF modeling during spinning!
    """
    h, w = bgr.shape[:2]
    b, g, r = cv2.split(bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    if target_color == "blue":
        color_diff = cv2.subtract(b, r)
        hue_ok = (h_ch >= 92) & (h_ch <= 138)
        glow_mask = (
            hue_ok & (
                ((v_ch >= 195) & (color_diff >= 45))
                | ((v_ch >= 150) & (color_diff >= 85) & (s_ch >= 130))
            )
        ).astype(np.uint8) * 255
    else:
        color_diff = cv2.subtract(r, b)
        rg_diff = cv2.subtract(r, g)
        hue_ok = (h_ch <= 18) | (h_ch >= 162)
        glow_mask = (
            hue_ok & (rg_diff >= 20) & (
                ((v_ch >= 195) & (color_diff >= 45))
                | ((v_ch >= 155) & (color_diff >= 85) & (s_ch >= 120))
            )
        ).astype(np.uint8) * 255

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    mask = cv2.morphologyEx(cv2.morphologyEx(glow_mask, cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    scale_ref = (w / 3840.0) ** 2
    min_area = max(160.0, 320.0 * scale_ref)
    min_side = max(10.0, 16.0 * (w / 3840.0))

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > h * w * 0.20:
            continue
        hull = cv2.convexHull(cnt)
        if cv2.arcLength(hull, True) < 1e-3:
            continue

        quad = fit_perspective_quad(hull)
        ordered_std = order_four_points(quad, "tl_bl_br_tr")
        w_px = 0.5 * (np.linalg.norm(ordered_std[3] - ordered_std[0]) + np.linalg.norm(ordered_std[2] - ordered_std[1]))
        h_px = 0.5 * (np.linalg.norm(ordered_std[1] - ordered_std[0]) + np.linalg.norm(ordered_std[2] - ordered_std[3]))
        if h_px < min_side or w_px < min_side * 0.55:
            continue
        aspect = float(w_px / h_px)
        if not (0.26 <= aspect <= 2.2):
            continue

        dst = np.array([[0, 0], [0, 64], [64, 64], [64, 0]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(ordered_std, dst)
        warped_v = cv2.warpPerspective(v_ch, M, (64, 64))
        warped_glow = cv2.warpPerspective(glow_mask, M, (64, 64))

        border = np.zeros((64, 64), dtype=bool)
        border[:10, :] = border[-10:, :] = border[:, :10] = border[:, -10:] = True
        inner = np.zeros((64, 64), dtype=bool)
        inner[12:52, 12:52] = True

        border_glow = float((warped_glow[border] > 0).mean())
        border_v95 = float(np.percentile(warped_v[border], 95))
        inner_dark_abs = float((warped_v[inner] < 125).mean())
        inner_dark_rel = float((warped_v[inner] < min(195.0, border_v95 - 40.0)).mean())
        inner_non_glow = float((warped_glow[inner] == 0).mean())

        if border_v95 < 205 or border_glow < 0.28:
            continue
        if inner_dark_abs < 0.12 and not (inner_dark_rel >= 0.18 and inner_non_glow >= 0.28):
            continue
        if inner_non_glow < 0.20:
            continue

        side_glows = [
            float((warped_glow[:10, :] > 0).mean()),
            float((warped_glow[-10:, :] > 0).mean()),
            float((warped_glow[:, :10] > 0).mean()),
            float((warped_glow[:, -10:] > 0).mean()),
        ]
        if sum(sg >= 0.15 for sg in side_glows) < 3:
            continue

        fill_score = min(1.0, cv2.contourArea(hull) / (cv2.contourArea(ordered_std) + 1e-5))
        # Relax slightly for oblique plates so dual-armor frames stay in training set
        needs_review = (fill_score < 0.72) or (border_glow < 0.32)
        dets.append({
            "corners": order_four_points(quad, POINT_ORDER),
            "h_px": float(h_px),
            "w_px": float(w_px),
            "fill_score": fill_score,
            "border_glow": border_glow,
            "needs_review": needs_review,
            "is_side_recovered": False,
        })

    if len(dets) > 1:
        max_h = max(d["h_px"] for d in dets)
        dets = [d for d in dets if d["h_px"] >= 0.55 * max_h]

    # === Pass 2: Primary-Anchored Extreme-Yaw Side-Armor Recovery (65°~78° yaw) ===
    if len(dets) == 1:
        primary = dets[0]
        p_pts = primary["corners"]
        p_cx, p_cy = float(p_pts[:, 0].mean()), float(p_pts[:, 1].mean())
        p_h = primary["h_px"]

        # Vertical-narrow closing kernel preserves skinny side armor borders without smearing!
        k_close_narrow = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
        mask_narrow = cv2.morphologyEx(
            cv2.morphologyEx(glow_mask, cv2.MORPH_OPEN, k_open),
            cv2.MORPH_CLOSE,
            k_close_narrow,
        )
        n_cnts, _ = cv2.findContours(mask_narrow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_side = None
        best_score = -1.0

        for cnt in n_cnts:
            area = cv2.contourArea(cnt)
            if area < max(70.0, 0.08 * p_h * p_h) or area > 1.8 * p_h * p_h:
                continue
            hull = cv2.convexHull(cnt)
            if cv2.arcLength(hull, True) < 1e-3:
                continue
            quad = fit_perspective_quad(hull)
            ordered_std = order_four_points(quad, "tl_bl_br_tr")

            # Must not overlap primary armor
            if quad_iou(ordered_std, p_pts) > 0.15:
                continue

            cx, cy = float(ordered_std[:, 0].mean()), float(ordered_std[:, 1].mean())
            dx, dy = abs(cx - p_cx), abs(cy - p_cy)
            # Same-chassis geometric neighborhood gate (blocks ALL background false positives!)
            if not (0.50 * p_h <= dx <= 3.8 * p_h and dy <= 0.60 * p_h):
                continue

            w_px = 0.5 * (np.linalg.norm(ordered_std[3] - ordered_std[0]) + np.linalg.norm(ordered_std[2] - ordered_std[1]))
            h_px = 0.5 * (np.linalg.norm(ordered_std[1] - ordered_std[0]) + np.linalg.norm(ordered_std[2] - ordered_std[3]))
            if not (0.62 * p_h <= h_px <= 1.32 * p_h):
                continue
            aspect = float(w_px / max(h_px, 1e-3))
            if not (0.12 <= aspect <= 0.55):
                continue

            dst = np.array([[0, 0], [0, 64], [64, 64], [64, 0]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(ordered_std, dst)
            warped_v = cv2.warpPerspective(v_ch, M, (64, 64))
            warped_glow = cv2.warpPerspective(glow_mask, M, (64, 64))

            border = np.zeros((64, 64), dtype=bool)
            border[:10, :] = border[-10:, :] = border[:, :10] = border[:, -10:] = True
            border_glow = float((warped_glow[border] > 0).mean())
            border_v95 = float(np.percentile(warped_v[border], 95))
            left_glow = float((warped_glow[:, :12] > 0).mean())
            right_glow = float((warped_glow[:, -12:] > 0).mean())

            if border_v95 < 190 or border_glow < 0.25 or min(left_glow, right_glow) < 0.18:
                continue

            fill_score = min(1.0, cv2.contourArea(hull) / (cv2.contourArea(ordered_std) + 1e-5))
            if fill_score < 0.62:
                continue

            cand_score = border_glow * fill_score * (h_px / p_h)
            if cand_score > best_score:
                best_score = cand_score
                best_side = {
                    "corners": order_four_points(quad, POINT_ORDER),
                    "h_px": float(h_px),
                    "w_px": float(w_px),
                    "fill_score": fill_score,
                    "border_glow": border_glow,
                    "needs_review": False,
                    "is_side_recovered": True,
                }

        if best_side is not None:
            dets.append(best_side)

    return dets


def dets_moved_enough(prev_corners_list, curr_corners_list, min_shift_px: float = 14.0) -> bool:
    if prev_corners_list is None:
        return True
    if len(prev_corners_list) != len(curr_corners_list):
        return True
    # Match each current armor to closest previous armor
    for c_pts in curr_corners_list:
        c_center = c_pts.mean(axis=0)
        best_dist = min(float(np.linalg.norm(p_pts - c_pts, axis=1).mean()) for p_pts in prev_corners_list)
        if best_dist >= min_shift_px:
            return True
    return False


def stream_download_video(vinfo: dict, out_mp4: Path):
    lhdr = fetch_range(vinfo["local_off"], vinfo["local_off"] + 29)
    lfn_len, lex_len = struct.unpack_from("<HH", lhdr, 26)
    data_start = vinfo["local_off"] + 30 + lfn_len + lex_len
    data_end = data_start + vinfo["comp_sz"] - 1

    for attempt in range(6):
        try:
            req = urllib.request.Request(
                OFFICIAL_ZIP_URL,
                headers={"User-Agent": UA, "Range": f"bytes={data_start}-{data_end}"},
            )
            decomp = zlib.decompressobj(-zlib.MAX_WBITS) if vinfo["method"] == 8 else None
            with urllib.request.urlopen(req, timeout=300) as resp, open(out_mp4, "wb") as f:
                while True:
                    chunk = resp.read(2 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(decomp.decompress(chunk) if decomp else chunk)
                if decomp:
                    f.write(decomp.flush())
            return
        except Exception as e:
            wait = min(30, 3 * (attempt + 1))
            print(f"[WARN] Video stream interrupted ({e}), retry in {wait}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed downloading video: {vinfo['path']}")


def process_single_video(args_tuple):
    idx, total, v, workdir_str, target_fps, max_width = args_tuple
    workdir = Path(workdir_str)
    frames_dir = workdir / "frames"
    labels_pose_dir = workdir / "labels_pose"
    labels_rm4_dir = workdir / "labels_rm4"
    review_dir = workdir / "need_review"
    done_dir = workdir / "done_videos"
    manifests_dir = workdir / "manifests"
    tmp_dir = workdir / "tmp_videos"

    vgroup = hashlib.md5(v["path"].encode("utf-8")).hexdigest()[:10]
    marker = done_dir / f"{vgroup}.done"
    if marker.exists():
        return {"path": v["path"], "vgroup": vgroup, "skipped": True, "kept": 0, "reviewed": 0}

    color, cls_name, cls_id = parse_gt_from_path(v["path"])
    tmp_mp4 = tmp_dir / f"{vgroup}.mp4"
    t0 = time.time()
    stream_download_video(v, tmp_mp4)
    dl_sec = time.time() - t0

    cap = cv2.VideoCapture(str(tmp_mp4))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    step = max(1, int(round(src_fps / target_fps)))

    prev_kept_corners = None
    frame_idx, kept, reviewed, scanned, no_det, deduped = 0, 0, 0, 0, 0, 0
    rows = []

    while True:
        # Fast grab skips full frame decode/conversion on non-sampled frames!
        if frame_idx % step != 0:
            if not cap.grab():
                break
            frame_idx += 1
            continue

        ret, frame = cap.read()
        if not ret:
            break
        scanned += 1

        # Downscale once to max_width (1920x1080) BEFORE LED detection:
        # 4x faster OpenCV processing, still 3x higher resolution than imgsz=640!
        h0, w0 = frame.shape[:2]
        if max_width > 0 and w0 > max_width:
            scale = max_width / float(w0)
            frame = cv2.resize(frame, (max_width, int(round(h0 * scale))), interpolation=cv2.INTER_AREA)

        h, w = frame.shape[:2]
        dets = detect_new_armor_quads(frame, color)
        if not dets:
            no_det += 1
            frame_idx += 1
            continue

        curr_corners = [d["corners"] for d in dets]
        if not dets_moved_enough(prev_kept_corners, curr_corners, min_shift_px=8.0):
            deduped += 1
            frame_idx += 1
            continue

        fname = f"{cls_name}_{vgroup}_f{frame_idx:06d}.jpg"
        any_review = any(d["needs_review"] for d in dets)

        if any_review:
            vis = frame.copy()
            for d in dets:
                pts_i = d["corners"].astype(np.int32)
                cv2.polylines(vis, [pts_i], True, (0, 255, 0), 3)
                for k, (px, py) in enumerate(pts_i):
                    cv2.circle(vis, (int(px), int(py)), 6, (0, 0, 255), -1)
                    cv2.putText(vis, str(k), (int(px) + 6, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                lbl_txt = f"{cls_name} fill={d['fill_score']:.2f} glow={d['border_glow']:.2f}"
                cv2.putText(vis, lbl_txt, (int(pts_i[0][0]), max(25, int(pts_i[0][1]) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imwrite(str(review_dir / fname), cv2.resize(vis, (1280, 720)), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            reviewed += 1
        else:
            cv2.imwrite(str(frames_dir / fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            pose_lines, rm4_lines = [], []
            for d in dets:
                pts = d["corners"].copy()
                pts[:, 0] = np.clip(pts[:, 0] / w, 0.0, 1.0)
                pts[:, 1] = np.clip(pts[:, 1] / h, 0.0, 1.0)
                xmin, ymin = pts[:, 0].min(), pts[:, 1].min()
                xmax, ymax = pts[:, 0].max(), pts[:, 1].max()
                cx, cy, bw, bh = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), xmax - xmin, ymax - ymin
                kpts_pose = " ".join(f"{x:.6f} {y:.6f} 2" for x, y in pts)
                kpts_rm4 = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
                pose_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kpts_pose}")
                rm4_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kpts_rm4}")
            (labels_pose_dir / f"{Path(fname).stem}.txt").write_text("\n".join(pose_lines) + "\n")
            (labels_rm4_dir / f"{Path(fname).stem}.txt").write_text("\n".join(rm4_lines) + "\n")
            kept += 1
            prev_kept_corners = curr_corners

        rows.append({
            "filename": fname,
            "video_group": vgroup,
            "source_video": v["path"],
            "cls_name": cls_name,
            "cls_id": cls_id,
            "n_dets": len(dets),
            "needs_review": int(any_review),
        })
        frame_idx += 1

    cap.release()
    tmp_mp4.unlink(missing_ok=True)

    mpath = manifests_dir / f"{vgroup}.csv"
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "video_group", "source_video", "cls_name", "cls_id", "n_dets", "needs_review"]
        )
        writer.writeheader()
        writer.writerows(rows)

    marker.write_text(json.dumps({
        "path": v["path"], "cls": cls_name, "kept": kept, "reviewed": reviewed,
        "no_det": no_det, "deduped": deduped, "scanned": scanned,
    }, ensure_ascii=False))
    tot_sec = time.time() - t0
    print(f"[{idx}/{total}] [{cls_name}] {v['path']} | dl={dl_sec:.1f}s dec={tot_sec-dl_sec:.1f}s | scanned={scanned} kept={kept} review={reviewed} dedup={deduped} no_det={no_det}", flush=True)
    return {"path": v["path"], "vgroup": vgroup, "cls": cls_name, "skipped": False, "kept": kept, "reviewed": reviewed}


def rebuild_manifest(workdir: Path):
    manifests_dir = workdir / "manifests"
    all_rows = []
    for p in sorted(manifests_dir.glob("*.csv")):
        with open(p, "r", encoding="utf-8") as f:
            all_rows.extend(list(csv.DictReader(f)))
    manifest_path = workdir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "video_group", "source_video", "cls_name", "cls_id", "n_dets", "needs_review"]
        )
        writer.writeheader()
        writer.writerows(all_rows)
    return all_rows


def draw_kept_audit_grid(workdir: Path, out_path: Path, n_samples: int = 12):
    rows = rebuild_manifest(workdir)
    kept_rows = [r for r in rows if r["needs_review"] == "0"]
    if not kept_rows:
        print("[WARN] No kept frames for audit grid.")
        return

    by_cls = defaultdict(list)
    for r in kept_rows:
        by_cls[r["cls_name"]].append(r)

    rng = random.Random(42)
    selected = []
    classes = sorted(by_cls.keys())
    per_cls = max(1, (n_samples + len(classes) - 1) // len(classes))
    for c in classes:
        pool = by_cls[c]
        rng.shuffle(pool)
        selected.extend(pool[:per_cls])
    selected = selected[:n_samples]

    tiles = []
    tw, th = 640, 360
    colors = [(0, 0, 255), (0, 255, 255), (255, 255, 0), (255, 0, 255)]
    for r in selected:
        img = cv2.imread(str(workdir / "frames" / r["filename"]))
        lbl = workdir / "labels_pose" / f"{Path(r['filename']).stem}.txt"
        if img is None or not lbl.exists():
            continue
        h, w = img.shape[:2]
        vis = img.copy()
        first_pts = None
        for line in lbl.read_text().strip().splitlines():
            parts = list(map(float, line.split()))
            cid = int(parts[0])
            pts = np.array([[parts[5 + 3 * k] * w, parts[6 + 3 * k] * h] for k in range(4)], dtype=np.float32)
            if first_pts is None:
                first_pts = pts
            pts_i = pts.astype(np.int32)
            cv2.polylines(vis, [pts_i], True, (0, 255, 0), 3)
            for k, (px, py) in enumerate(pts_i):
                cv2.circle(vis, (int(px), int(py)), 6, colors[k], -1)
                cv2.putText(vis, str(k), (int(px) + 5, int(py) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[k], 2)
            cv2.putText(vis, CLASS_NAMES[cid], (int(pts_i[0][0]), max(25, int(pts_i[0][1]) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        tile = cv2.resize(vis, (tw, th))
        if first_pts is not None:
            xmin, ymin = first_pts.min(axis=0)
            xmax, ymax = first_pts.max(axis=0)
            pad = max(20.0, 0.45 * max(xmax - xmin, ymax - ymin))
            x1 = max(0, int(xmin - pad))
            y1 = max(0, int(ymin - pad))
            x2 = min(w, int(xmax + pad))
            y2 = min(h, int(ymax + pad))
            crop = img[y1:y2, x1:x2].copy()
            if crop.size > 0:
                ch, cw = crop.shape[:2]
                zoom = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_LINEAR)
                sx, sy = 160.0 / cw, 160.0 / ch
                zpts = np.stack([(first_pts[:, 0] - x1) * sx, (first_pts[:, 1] - y1) * sy], axis=1).astype(np.int32)
                cv2.polylines(zoom, [zpts], True, (0, 255, 0), 2)
                for k, (px, py) in enumerate(zpts):
                    cv2.circle(zoom, (int(px), int(py)), 4, colors[k], -1)
                    cv2.putText(zoom, str(k), (int(px) + 3, int(py) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[k], 1)
                cv2.rectangle(zoom, (0, 0), (159, 159), (255, 255, 255), 2)
                tile[8:168, tw - 168:tw - 8] = zoom

        cv2.putText(tile, f"{r['cls_name']} dets={r['n_dets']} {r['filename'][:24]}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(tile, f"{r['cls_name']} dets={r['n_dets']} {r['filename'][:24]}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(tile)

    if not tiles:
        return
    cols = 3
    grid_rows = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((grid_rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, t in enumerate(tiles):
        rr, cc = divmod(idx, cols)
        canvas[rr * th:(rr + 1) * th, cc * tw:(cc + 1) * tw] = t
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"Saved audit grid ({len(tiles)} tiles) -> {out_path}", flush=True)


def draw_review_grid(workdir: Path, out_path: Path, n_samples: int = 9):
    review_imgs = sorted((workdir / "need_review").glob("*.jpg"))
    if not review_imgs:
        return
    rng = random.Random(42)
    rng.shuffle(review_imgs)
    selected = review_imgs[:n_samples]
    tw, th = 640, 360
    tiles = []
    for p in selected:
        img = cv2.imread(str(p))
        if img is None:
            continue
        tile = cv2.resize(img, (tw, th))
        cv2.putText(tile, f"REVIEW: {p.name[:28]}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(tile, f"REVIEW: {p.name[:28]}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        tiles.append(tile)
    if not tiles:
        return
    cols = 3
    grid_rows = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((grid_rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, t in enumerate(tiles):
        rr, cc = divmod(idx, cols)
        canvas[rr * th:(rr + 1) * th, cc * tw:(cc + 1) * tw] = t
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"Saved review grid ({len(tiles)} tiles) -> {out_path}", flush=True)


def cmd_list(args):
    videos = list_remote_zip_videos()
    total_gb = sum(v["comp_sz"] for v in videos) / 1e9
    by_cls = Counter()
    print(f"Total videos: {len(videos)} ({total_gb:.2f} GB compressed)")
    for i, v in enumerate(videos, 1):
        color, cls_name, _ = parse_gt_from_path(v["path"])
        by_cls[cls_name] += 1
        print(f"  {i:2d}. [{cls_name}] ({v['comp_sz']/1e6:6.1f} MB) {v['path']}")
    print("Per-class video counts:", dict(sorted(by_cls.items())))


def cmd_extract(args):
    workdir = Path(args.workdir)
    for sub in ("frames", "labels_pose", "labels_rm4", "need_review", "done_videos", "manifests", "tmp_videos"):
        (workdir / sub).mkdir(parents=True, exist_ok=True)

    videos = list_remote_zip_videos()
    if args.pilot > 0:
        by_cls = defaultdict(list)
        for v in videos:
            _, cls_name, _ = parse_gt_from_path(v["path"])
            by_cls[cls_name].append(v)
        for c in by_cls:
            by_cls[c].sort(key=lambda x: x["comp_sz"])
        picked = []
        order = ["B1", "R1", "B3", "R3", "B4", "R4", "B7", "R7"]
        for c in order:
            if by_cls[c] and len(picked) < args.pilot:
                picked.append(by_cls[c][0])
        videos = picked
        print(f"PILOT mode: selected {len(videos)} diverse videos:", flush=True)
        for v in videos:
            print(f"  - {v['path']} ({v['comp_sz']/1e6:.1f} MB)", flush=True)
    else:
        print(f"FULL mode: processing all {len(videos)} videos with {args.workers} workers...", flush=True)

    t0 = time.time()
    tasks = [(i, len(videos), v, str(workdir), args.target_fps, args.max_width) for i, v in enumerate(videos, 1)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_single_video, t) for t in tasks]
        for fut in as_completed(futs):
            results.append(fut.result())

    rows = rebuild_manifest(workdir)
    kept_cls = Counter(r["cls_name"] for r in rows if r["needs_review"] == "0")
    rev_cls = Counter(r["cls_name"] for r in rows if r["needs_review"] == "1")
    print(f"\nExtraction finished in {time.time() - t0:.1f}s")
    print(f"Total auto-kept frames: {sum(kept_cls.values())} | breakdown: {dict(sorted(kept_cls.items()))}")
    print(f"Total need_review frames: {sum(rev_cls.values())} | breakdown: {dict(sorted(rev_cls.items()))}")

    draw_kept_audit_grid(workdir, workdir / "audit_kept.jpg", n_samples=12)
    draw_review_grid(workdir, workdir / "audit_review.jpg", n_samples=9)


def cmd_split(args):
    workdir = Path(args.workdir)
    dataset_dir = workdir / "dataset_pose"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    rows = rebuild_manifest(workdir)
    rows = [r for r in rows if r["needs_review"] == "0"]

    by_cls_groups = defaultdict(set)
    for r in rows:
        by_cls_groups[r["cls_name"]].add(r["video_group"])

    rng = random.Random(42)
    val_groups = set()
    for cls_name, grp_set in sorted(by_cls_groups.items()):
        grps = sorted(grp_set)
        rng.shuffle(grps)
        n_val = max(1, int(round(len(grps) * args.val_ratio))) if len(grps) > 1 else 0
        val_groups.update(grps[:n_val])

    split_counts = {"train": Counter(), "val": Counter()}
    for r in rows:
        split = "val" if r["video_group"] in val_groups else "train"
        src_img = (workdir / "frames" / r["filename"]).resolve()
        src_lbl = (workdir / "labels_pose" / f"{Path(r['filename']).stem}.txt").resolve()
        if not src_img.exists() or not src_lbl.exists():
            continue
        os.symlink(src_img, dataset_dir / "images" / split / r["filename"])
        os.symlink(src_lbl, dataset_dir / "labels" / split / src_lbl.name)
        split_counts[split][r["cls_name"]] += 1

    yaml_text = "\n".join([
        f"path: {dataset_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        "kpt_shape: [4, 3]",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]) + "\n"

    dataset_yaml = dataset_dir / "dataset.yaml"
    dataset_yaml.write_text(yaml_text, encoding="utf-8")
    print("Val video groups:", len(val_groups))
    print("Train distribution:", dict(sorted(split_counts["train"].items())), "total:", sum(split_counts["train"].values()))
    print("Val   distribution:", dict(sorted(split_counts["val"].items())), "total:", sum(split_counts["val"].values()))
    print("Wrote:", dataset_yaml)


def cmd_train(args):
    from ultralytics import YOLO

    workdir = Path(args.workdir)
    dataset_yaml = workdir / "dataset_pose" / "dataset.yaml"
    model = YOLO(args.model)
    model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=args.workers,
        cache=False if str(args.cache).lower() == "false" else args.cache,
        project=str(workdir / "runs"),
        name=args.name,
        exist_ok=True,
        lr0=args.lr0,
        pose=args.pose_gain,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.45,
        degrees=args.degrees,
        translate=0.15,
        scale=0.5,
        perspective=args.perspective,
        mosaic=0.8,
        close_mosaic=args.close_mosaic,
        erasing=0.1,
    )
    best_pt = workdir / "runs" / args.name / "weights" / "best.pt"
    print("Training complete! Best weights:", best_pt, flush=True)


def cmd_eval(args):
    from ultralytics import YOLO

    workdir = Path(args.workdir)
    best_pt = Path(args.weights)
    dataset_yaml = workdir / "dataset_pose" / "dataset.yaml"
    model = YOLO(str(best_pt))

    metrics = model.val(data=str(dataset_yaml), imgsz=args.imgsz, batch=32, verbose=False)
    print(f"=== [{args.name}] Official Val Metrics ===")
    print(f"Box  Precision: {metrics.box.mp:.4f} | Recall: {metrics.box.mr:.4f} | mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")
    print(f"Pose Precision: {metrics.pose.mp:.4f} | Recall: {metrics.pose.mr:.4f} | mAP50: {metrics.pose.map50:.4f} | mAP50-95: {metrics.pose.map:.4f}")

    val_imgs = sorted((workdir / "dataset_pose" / "images" / "val").glob("*.jpg"))
    per_cls_gt = Counter()
    per_cls_matched = Counter()
    per_cls_correct_cls = Counter()
    per_cls_errs_640 = defaultdict(list)
    all_errs_native = []
    all_errs_640 = []
    t_infer = []

    vis_samples = []
    for img_p in val_imgs:
        lbl_p = workdir / "dataset_pose" / "labels" / "val" / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        img = cv2.imread(str(img_p))
        h, w = img.shape[:2]
        scale_to_640 = 640.0 / max(w, h)

        gts = []
        for line in lbl_p.read_text().strip().splitlines():
            parts = list(map(float, line.split()))
            cid = int(parts[0])
            pts = np.array([[parts[5 + 3 * k] * w, parts[6 + 3 * k] * h] for k in range(4)], dtype=np.float32)
            gts.append((cid, pts))

        t0 = time.perf_counter()
        pred = model.predict(img, imgsz=args.imgsz, conf=0.25, verbose=False)[0]
        t_infer.append((time.perf_counter() - t0) * 1000.0)

        pred_kpts = pred.keypoints.xy.cpu().numpy() if (pred.keypoints is not None and len(pred.keypoints.xy) > 0) else np.zeros((0, 4, 2))
        pred_cls = pred.boxes.cls.cpu().numpy().astype(int) if (pred.boxes is not None and len(pred.boxes) > 0) else np.zeros((0,), dtype=int)

        for gt_cid, gt_pts in gts:
            cname = CLASS_NAMES[gt_cid]
            per_cls_gt[cname] += 1
            if len(pred_kpts) == 0:
                continue
            gt_c = gt_pts.mean(axis=0)
            gt_diag = float(np.linalg.norm(gt_pts[2] - gt_pts[0]) + 1e-5)
            dists_c = [float(np.linalg.norm(pk.mean(axis=0) - gt_c)) for pk in pred_kpts]
            best_i = int(np.argmin(dists_c))
            if dists_c[best_i] > max(40.0, 0.75 * gt_diag):
                continue
            per_cls_matched[cname] += 1
            if pred_cls[best_i] == gt_cid:
                per_cls_correct_cls[cname] += 1
            errs_px = np.linalg.norm(pred_kpts[best_i] - gt_pts, axis=1)
            all_errs_native.extend(errs_px.tolist())
            all_errs_640.extend((errs_px * scale_to_640).tolist())
            per_cls_errs_640[cname].extend((errs_px * scale_to_640).tolist())

        if len(vis_samples) < 9 and len(gts) > 0 and len(pred_kpts) > 0:
            vis = img.copy()
            for _, gp in gts:
                cv2.polylines(vis, [gp.astype(np.int32)], True, (0, 255, 0), 3)
            for pi, pk in enumerate(pred_kpts):
                cv2.polylines(vis, [pk.astype(np.int32)], True, (0, 0, 255), 2)
                cv2.putText(vis, CLASS_NAMES[pred_cls[pi]], (int(pk[0][0]), max(25, int(pk[0][1]) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            vis_samples.append(cv2.resize(vis, (640, 360)))

    errs_640 = np.array(all_errs_640, dtype=np.float32)
    errs_nat = np.array(all_errs_native, dtype=np.float32)
    summary = {
        "name": args.name,
        "val_images": len(val_imgs),
        "box_precision": float(metrics.box.mp),
        "box_recall": float(metrics.box.mr),
        "box_map50": float(metrics.box.map50),
        "box_map50_95": float(metrics.box.map),
        "pose_map50": float(metrics.pose.map50),
        "pose_map50_95": float(metrics.pose.map),
        "corner_err_640_mean_px": float(errs_640.mean()) if len(errs_640) else None,
        "corner_err_640_median_px": float(np.median(errs_640)) if len(errs_640) else None,
        "corner_err_640_p95_px": float(np.percentile(errs_640, 95)) if len(errs_640) else None,
        "corner_err_native_p95_px": float(np.percentile(errs_nat, 95)) if len(errs_nat) else None,
        "gpu_infer_ms_mean": float(np.mean(t_infer)) if t_infer else None,
        "per_class": {},
    }
    print(f"Full Val ({len(val_imgs)} imgs) Corner Error @640px: Mean={summary['corner_err_640_mean_px']:.2f}px | Median={summary['corner_err_640_median_px']:.2f}px | P95={summary['corner_err_640_p95_px']:.2f}px")
    print(f"Full Val Corner Error @1080p native P95={summary['corner_err_native_p95_px']:.2f}px | GPU mean infer={summary['gpu_infer_ms_mean']:.2f}ms")
    for c in CLASS_NAMES:
        gt_n = per_cls_gt[c]
        if gt_n == 0:
            continue
        m_n = per_cls_matched[c]
        cc_n = per_cls_correct_cls[c]
        e_arr = np.array(per_cls_errs_640[c], dtype=np.float32)
        p95 = float(np.percentile(e_arr, 95)) if len(e_arr) else -1.0
        summary["per_class"][c] = {
            "gt": gt_n,
            "loc_recall": m_n / gt_n,
            "cls_recall": cc_n / gt_n,
            "p95_err_640px": p95,
        }
        print(f"  {c}: gt={gt_n:4d} | loc_recall={m_n/gt_n:.4f} | cls_recall={cc_n/gt_n:.4f} | P95@640={p95:.2f}px")

    out_dir = workdir / "exports" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if vis_samples:
        cols = 3
        rows_g = (len(vis_samples) + cols - 1) // cols
        canvas = np.zeros((rows_g * 360, cols * 640, 3), dtype=np.uint8)
        for i, tile in enumerate(vis_samples):
            rr, cc = divmod(i, cols)
            canvas[rr * 360:(rr + 1) * 360, cc * 640:(cc + 1) * 640] = tile
        cv2.imwrite(str(out_dir / "eval_vis.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def cmd_export(args):
    import onnx
    from ultralytics import YOLO

    workdir = Path(args.workdir)
    best_pt = Path(args.weights)
    out_dir = workdir / "exports" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(best_pt, out_dir / f"{args.name}_best.pt")

    # 1. TensorRT-friendly ONNX (opset 12, static 640x640, simplified) for Jetson Orin Nano Super
    m1 = YOLO(str(best_pt))
    onnx12 = Path(m1.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False))
    dst_trt = out_dir / f"{args.name}_jetson_trt_opset12.onnx"
    shutil.move(str(onnx12), str(dst_trt))

    # 2. BPU-friendly ONNX (opset 11, static 640x640, simplified) for RDK X5 hb_mapper
    m2 = YOLO(str(best_pt))
    onnx11 = Path(m2.export(format="onnx", imgsz=args.imgsz, opset=11, simplify=True, dynamic=False))
    dst_bpu = out_dir / f"{args.name}_rdkx5_bpu_opset11.onnx"
    shutil.move(str(onnx11), str(dst_bpu))

    # 3. OpenVINO FP16 IR for sp_vision_25 / Hasee i7-13700
    m3 = YOLO(str(best_pt))
    ov_dir = Path(m3.export(format="openvino", imgsz=args.imgsz, half=True))
    dst_ov = out_dir / f"{args.name}_openvino_fp16"
    if dst_ov.exists():
        shutil.rmtree(dst_ov)
    shutil.move(str(ov_dir), str(dst_ov))

    # 4. Prepare 80 stratified 640x640 calibration images for RDK X5 BPU / Jetson INT8
    calib_dir = workdir / "exports" / "calib_640"
    if not calib_dir.exists():
        calib_dir.mkdir(parents=True, exist_ok=True)
        val_imgs = sorted((workdir / "dataset_pose" / "images" / "val").glob("*.jpg"))
        by_cls = defaultdict(list)
        for p in val_imgs:
            by_cls[p.name.split("_")[0]].append(p)
        rng = random.Random(42)
        picked = []
        for c in sorted(by_cls.keys()):
            pool = by_cls[c]
            rng.shuffle(pool)
            picked.extend(pool[:10])
        for p in picked:
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            scale = 640.0 / max(h, w)
            nw, nh = int(w * scale), int(h * scale)
            canvas = np.zeros((640, 640, 3), dtype=np.uint8)
            canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
            cv2.imwrite(str(calib_dir / p.name), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    for tag, p in [("Jetson TRT opset12", dst_trt), ("RDK X5 BPU opset11", dst_bpu)]:
        om = onnx.load(str(p))
        onnx.checker.check_model(om)
        ins = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in om.graph.input]
        outs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in om.graph.output]
        print(f"[OK] {tag}: {p.name} ({p.stat().st_size/1e6:.2f}MB) | in={ins} | out={outs}", flush=True)

    print(f"[OK] OpenVINO FP16 dir: {dst_ov}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", default="/root/autodl-tmp/rm2027_armor_pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list")

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--workers", type=int, default=12)
    p_ext.add_argument("--pilot", type=int, default=0, help=">0 runs balanced pilot on N videos")
    p_ext.add_argument("--target-fps", type=float, default=2.5)
    p_ext.add_argument("--max-width", type=int, default=1920)

    p_spl = sub.add_parser("split")
    p_spl.add_argument("--val-ratio", type=float, default=0.15)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--model", default="yolo11n-pose.pt")
    p_tr.add_argument("--name", default="rm2027_yolo11n_pose")
    p_tr.add_argument("--epochs", type=int, default=80)
    p_tr.add_argument("--imgsz", type=int, default=640)
    p_tr.add_argument("--batch", type=int, default=64)
    p_tr.add_argument("--workers", type=int, default=12)
    p_tr.add_argument("--cache", default="ram")
    p_tr.add_argument("--lr0", type=float, default=0.01)
    p_tr.add_argument("--pose-gain", type=float, default=12.0)
    p_tr.add_argument("--degrees", type=float, default=12.0)
    p_tr.add_argument("--perspective", type=float, default=0.0008)
    p_tr.add_argument("--close-mosaic", type=int, default=15)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--weights", required=True)
    p_ev.add_argument("--name", required=True)
    p_ev.add_argument("--imgsz", type=int, default=640)

    p_ex = sub.add_parser("export")
    p_ex.add_argument("--weights", required=True)
    p_ex.add_argument("--name", required=True)
    p_ex.add_argument("--imgsz", type=int, default=640)

    args = parser.parse_args()
    if args.cmd == "list":
        cmd_list(args)
    elif args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "split":
        cmd_split(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "export":
        cmd_export(args)


if __name__ == "__main__":
    main()
