#!/usr/bin/env python3
"""RDK X5 BPU 9-head YOLO11-Pose decoder (runs on RDK X5 via hobot_dnn, or on PC via onnxruntime)."""

import math
import time
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES_8 = ["B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7"]
CLASS_NAMES_2 = ["Blue_Armor", "Red_Armor"]
DIGIT_NAMES = ["1", "3", "4", "7"]
STRIDES = (8, 16, 32)
DFL_BINS = np.arange(16, dtype=np.float32)


def warp_armor_digit_32(bgr: np.ndarray, pts_tl_tr_br_bl: np.ndarray) -> np.ndarray:
    pts_tl_bl_br_tr = pts_tl_tr_br_bl[[0, 3, 2, 1]].astype(np.float32)
    dst = np.array([[0, 0], [0, 31], [31, 31], [31, 0]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts_tl_bl_br_tr, dst)
    warped = cv2.warpPerspective(bgr, M, (32, 32), flags=cv2.INTER_LINEAR)
    val = warped.max(axis=2).astype(np.float32) / 255.0
    lo, hi = float(np.percentile(val, 5)), float(np.percentile(val, 98))
    if hi - lo > 0.08:
        val = np.clip((val - lo) / (hi - lo), 0.0, 1.0)
    return val


def decode_bpu_9heads(outputs, scale: float, conf_thresh: float = 0.50, nms_thresh: float = 0.35, bgr=None, digit_net=None):
    """Fast sparse ARM decode: only runs DFL/keypoint math on grid cells passing class threshold!
    Automatically supports both decoupled 2-class (nc=2 + optional Digit CNN) and legacy 8-class (nc=8).
    """
    logit_thresh = math.log(conf_thresh / (1.0 - conf_thresh))
    boxes, scores, cls_ids, kpts_list = [], [], [], []
    nc = 8

    for si, stride in enumerate(STRIDES):
        box_raw = outputs[si * 3 + 0]  # [1, 64, H, W]
        cls_raw = outputs[si * 3 + 1]  # [1, nc, H, W]
        kpt_raw = outputs[si * 3 + 2]  # [1, 12, H, W]

        # Handle either NCHW [1, C, H, W] or squeezed [C, H, W]
        if box_raw.ndim == 4:
            box_raw, cls_raw, kpt_raw = box_raw[0], cls_raw[0], kpt_raw[0]
        nc = cls_raw.shape[0]

        max_logits = cls_raw.max(axis=0)  # [H, W]
        ys, xs = np.where(max_logits > logit_thresh)
        if len(xs) == 0:
            continue

        for gy, gx in zip(ys, xs):
            c_vec = cls_raw[:, gy, gx]
            cid = int(np.argmax(c_vec))
            score = 1.0 / (1.0 + math.exp(-float(c_vec[cid])))

            # 4 x 16 DFL softmax on just this winning cell
            b = box_raw[:, gy, gx].reshape(4, 16)
            b = b - b.max(axis=1, keepdims=True)
            e = np.exp(b)
            ltrb = ((e / e.sum(axis=1, keepdims=True)) * DFL_BINS[None, :]).sum(axis=1)

            x1 = (gx + 0.5 - ltrb[0]) * stride / scale
            y1 = (gy + 0.5 - ltrb[1]) * stride / scale
            x2 = (gx + 0.5 + ltrb[2]) * stride / scale
            y2 = (gy + 0.5 + ltrb[3]) * stride / scale

            # 4 keypoints: TL, BL, BR, TR -> clockwise TL, TR, BR, BL for sp_vision PnP
            k = kpt_raw[:, gy, gx].reshape(4, 3)
            pts = np.stack([
                (k[:, 0] * 2.0 + gx) * stride / scale,
                (k[:, 1] * 2.0 + gy) * stride / scale,
            ], axis=1)
            pts_cw = pts[[0, 3, 2, 1]]

            boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
            scores.append(score)
            cls_ids.append(cid)
            kpts_list.append(pts_cw)

    if not boxes:
        return []

    keep = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, nms_thresh)
    results = []
    for i in np.asarray(keep).ravel():
        cid = cls_ids[i]
        pts_cw = kpts_list[i]
        if nc == 2:
            color_prefix = "B" if cid == 0 else "R"
            w_px = 0.5 * (np.linalg.norm(pts_cw[1] - pts_cw[0]) + np.linalg.norm(pts_cw[2] - pts_cw[3]))
            h_px = 0.5 * (np.linalg.norm(pts_cw[3] - pts_cw[0]) + np.linalg.norm(pts_cw[2] - pts_cw[1]))
            aspect = w_px / max(h_px, 1e-3)
            if digit_net is not None and bgr is not None and aspect >= 0.40:
                crop = warp_armor_digit_32(bgr, pts_cw)
                digit_net.setInput(crop[None, None])
                d_idx = int(np.argmax(digit_net.forward()[0]))
                cname = f"{color_prefix}{DIGIT_NAMES[d_idx]}"
            else:
                cname = f"{CLASS_NAMES_2[cid]}(side)" if aspect < 0.40 else CLASS_NAMES_2[cid]
        else:
            cname = CLASS_NAMES_8[cid]
        results.append({
            "cls_id": cid,
            "cls_name": cname,
            "conf": scores[i],
            "box": boxes[i],
            "corners_tl_tr_br_bl": pts_cw,
        })
    return results


def preprocess_bgr_nhwc(bgr: np.ndarray):
    h, w = bgr.shape[:2]
    scale = 640.0 / max(h, w)
    nw, nh = int(w * scale), int(h * scale)
    canvas = np.zeros((640, 640, 3), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh))
    return canvas, scale


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .bin (RDK X5 hobot_dnn) or _9head.onnx (PC test)")
    parser.add_argument("--image", required=True)
    parser.add_argument("--digit-onnx", default="", help="Optional 32x32 Digit CNN ONNX for 2-class decoupled models")
    args = parser.parse_args()

    bgr = cv2.imread(args.image)
    canvas, scale = preprocess_bgr_nhwc(bgr)
    digit_net = cv2.dnn.readNetFromONNX(args.digit_onnx) if args.digit_onnx else None

    if args.model.endswith(".bin"):
        from hobot_dnn import pyeasy_dnn as dnn
        models = dnn.load(args.model)
        t0 = time.perf_counter()
        raw_tensors = models[0].forward(canvas)
        outs = []
        for t in raw_tensors:
            buf = t.buffer
            if buf.dtype != np.float32:
                # remove_node_type: Dequantize returns int8/int32 with per-channel scale_data
                scales = np.asarray(t.properties.scale_data, dtype=np.float32)
                if scales.ndim == 1 and scales.size == buf.shape[1]:
                    scales = scales.reshape(1, -1, 1, 1)
                elif scales.ndim == 1 and scales.size == buf.shape[-1]:
                    scales = scales.reshape(1, 1, 1, -1)
                buf = buf.astype(np.float32) * scales
            # Handle NHWC output layout if BPU returns [1, H, W, C]
            if buf.ndim == 4 and buf.shape[-1] in (2, 8, 12, 64) and buf.shape[1] not in (2, 8, 12, 64):
                buf = np.transpose(buf, (0, 3, 1, 2))
            outs.append(buf)
        dt = (time.perf_counter() - t0) * 1000.0
    else:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
        rgb_f32 = (canvas[:, :, ::-1].astype(np.float32) / 255.0)[None, ...]
        t0 = time.perf_counter()
        outs = sess.run(None, {"images": rgb_f32})
        dt = (time.perf_counter() - t0) * 1000.0

    dets = decode_bpu_9heads(outs, scale, bgr=bgr, digit_net=digit_net)
    print(f"Infer+Decode: {dt:.2f}ms | dets={len(dets)}")
    for d in dets:
        print(f"  {d['cls_name']} conf={d['conf']:.3f} box={d['box']}")
