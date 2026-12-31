#!/usr/bin/env bash
# 本机（x86_64, OpenVINO 装在 ~/opt）快速构建 + 跑 demo
set -e

cd "$(dirname "$0")"

cmake -B build \
  -DCMAKE_PREFIX_PATH="$HOME/.local;$HOME/opt/openvino_2024.6.0" \
  -DOpenVINO_DIR="$HOME/opt/openvino_2024.6.0/runtime/cmake" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

make -C build -j"$(nproc)"

echo
echo "构建完成。开始跑 demo（Ctrl+C 退出，q 关闭窗口）..."
exec ./build/auto_aim_test "$@"
