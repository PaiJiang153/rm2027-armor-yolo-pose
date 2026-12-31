#!/usr/bin/env bash
# 一键在 Jetson Orin Nano Super 8G (JetPack 6.x / TensorRT 10.x) 上编译 FP16 TensorRT 引擎与 sp_vision_25
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"

if [[ ! -x "$TRTEXEC" ]]; then
  echo "未找到 trtexec ($TRTEXEC)，请确认在 Jetson JetPack 6 环境运行。" >&2
  exit 1
fi

echo "=== [1/3] 锁定 Jetson 25W 高性能模式（如未 root 可手动执行）==="
sudo nvpmodel -m 0 2>/dev/null || true
sudo jetson_clocks 2>/dev/null || true

echo "=== [2/3] 编译 YOLO11s-pose & YOLO11n-pose TensorRT FP16 引擎 ==="
"$TRTEXEC" \
  --onnx="$ROOT/weights/yolo11s_pose/rm2027_yolo11s_pose_jetson_trt_opset12.onnx" \
  --saveEngine="$ROOT/weights/yolo11s_pose/rm2027_yolo11s_pose_fp16.engine" \
  --fp16 \
  --shapes=images:1x3x640x640 \
  --avgRuns=50

"$TRTEXEC" \
  --onnx="$ROOT/weights/yolo11n_pose/rm2027_yolo11n_pose_jetson_trt_opset12.onnx" \
  --saveEngine="$ROOT/weights/yolo11n_pose/rm2027_yolo11n_pose_fp16.engine" \
  --fp16 \
  --shapes=images:1x3x640x640 \
  --avgRuns=50

echo "=== [3/3] 编译 sp_vision_25（自动开启 TensorRT 后端，-j4 防 8G 内存 OOM）==="
cd "$ROOT/sp_vision_25"
cmake -B build
cmake --build build --target rm2027_verify_test detector_video_test standard -j4

echo "=== 端到端验证 TensorRT FP16 推理 + Solver PnP ==="
./build/rm2027_verify_test configs/rm2027_jetson_trt.yaml ../calib_640
