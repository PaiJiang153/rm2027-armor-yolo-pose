#!/usr/bin/env bash
# Jetson / TensorRT 10.x，编译 C++、生成本机引擎并离线验证，不启动设备。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
BUILD_DIR="${BUILD_DIR:-build/jetson}"
BUILD_STANDARD="${BUILD_STANDARD:-ON}"
JOBS="${JOBS:-2}"

if [[ ! -f "$TRTEXEC" || ! -x "$TRTEXEC" ]]; then
  echo "未找到 trtexec ($TRTEXEC)，请设置 TRTEXEC 指向可执行文件。" >&2
  exit 1
fi
if [[ "$TRTEXEC" != /* ]]; then
  TRTEXEC="$PWD/$TRTEXEC"
fi
if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ || ! "$BUILD_STANDARD" =~ ^(ON|OFF)$ ]]; then
  echo "JOBS 须为正整数，BUILD_STANDARD 须为 ON 或 OFF。" >&2
  exit 1
fi

cd "$ROOT/sp_vision_25"
models=(yolo11s_pose_2cls yolo11n_pose_2cls yolo11s_pose yolo11n_pose)
default_onnx="../weights/${models[0]}/rm2027_${models[0]}_jetson_trt_opset12.onnx"
for input in "$default_onnx" ../weights/digit_cls/rm2027_digit_cls.onnx configs/rm2027_jetson_trt.yaml; do
  if [[ ! -s "$input" ]]; then
    echo "默认配置所需文件缺失或为空，路径为 $input" >&2
    exit 1
  fi
done

echo "=== [1/3] 编译 RM2027 TensorRT 程序 ==="
cmake -S . -B "$BUILD_DIR" -DSP_TENSORRT_ONLY=ON -DSP_TRT_BUILD_STANDARD="$BUILD_STANDARD"
targets=(rm2027_verify_test rm2027_ekf_video_test)
if [[ "$BUILD_STANDARD" == ON ]]; then
  targets+=(standard)
fi
cmake --build "$BUILD_DIR" --parallel "$JOBS" --target "${targets[@]}"

echo "=== [2/3] 将静态 640×640 ONNX 编译为 FP16 引擎 ==="
tmp_engine=""
trap 'if [[ -n "$tmp_engine" ]]; then rm -f -- "$tmp_engine"; fi' EXIT
for model in "${models[@]}"; do
  base="../weights/$model/rm2027_$model"
  onnx="${base}_jetson_trt_opset12.onnx"
  engine="${base}_fp16.engine"
  if [[ ! -s "$onnx" ]]; then
    echo "跳过缺失的可选模型 $onnx"
    continue
  fi
  tmp_engine="$(mktemp "${engine}.XXXXXX")"
  "$TRTEXEC" --onnx="$onnx" --saveEngine="$tmp_engine" --fp16 --avgRuns=50
  if [[ ! -s "$tmp_engine" ]]; then
    echo "trtexec 未生成有效的引擎文件，模型为 $onnx" >&2
    exit 1
  fi
  mv -f -- "$tmp_engine" "$engine"
  tmp_engine=""
done

echo "=== [3/3] 在 calib_640 上离线检查默认引擎及 PnP ==="
"$BUILD_DIR/rm2027_verify_test" configs/rm2027_jetson_trt.yaml ../calib_640
