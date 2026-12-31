# 本机开发环境说明（sp_vision_25）

> 本文件由配置脚本生成，记录本机（Ubuntu 22.04 / x86_64）的安装位置与改动，便于重装或迁移到 Jetson 时对照。

## 1. 目录与安装位置（全部在 $HOME，未使用 root）

| 组件 | 位置 | 说明 |
|---|---|---|
| 仓库 | `~/sp_vision_25` | `git clone --depth 1` |
| OpenVINO 2024.6.0 | `~/opt/openvino_2024.6.0` | 官方 x86_64 归档包，`runtime/cmake` 为 CMake 入口 |
| nlohmann_json 3.11.3 | `~/.local` | 头文件 `~/.local/include/nlohmann/json.hpp` |
| OpenCV / fmt / Eigen / spdlog / yaml-cpp / libusb | 系统 apt 包 | 已预装，无需处理 |

## 2. 对仓库做的改动

1. `CMakeLists.txt`、`tasks/auto_aim/CMakeLists.txt`、`tasks/auto_buff/CMakeLists.txt`、`tasks/omniperception/CMakeLists.txt`
   - 原代码硬编码 `set(OpenVINO_DIR "/opt/intel/openvino_2024.6.0/runtime/cmake")`
   - 改为：若外部未传 `-DOpenVINO_DIR`，先找 `/opt/intel/...`，再回退 `$HOME/opt/openvino_2024.6.0`
2. `CMakeLists.txt`
   - 增加 `include_directories(${SP_NLOHMANN_INCLUDE_DIRS})`，让非 `/usr/include` 安装的 nlohmann_json 可用
3. `tasks/auto_buff/CMakeLists.txt`
   - `find_package(Ceres REQUIRED)` → `QUIET`（源码中并未 include ceres，缺失不影响编译）
4. `.vscode/c_cpp_properties.json`
   - 旧路径 `/opt/intel/openvino_2023.3.0/...`、`/home/rm/sp_msg_25/...` → 改为 `${env:HOME}` 路径 + `compile_commands.json`
5. 新增 `.vscode/tasks.json`、`run_demo.sh`

## 3. 构建

```bash
cd ~/sp_vision_25
./run_demo.sh                 # 自动 configure + build + 跑 demo
# 或者
cmake -B build \
  -DCMAKE_PREFIX_PATH="$HOME/.local;$HOME/opt/openvino_2024.6.0" \
  -DOpenVINO_DIR="$HOME/opt/openvino_2024.6.0/runtime/cmake" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
make -C build -j12
```

## 4. 已验证

`./build/auto_aim_test --end-index=80`（自带 `assets/demo`，yolov5 640 / CPU）通过：

- 识别 + 分类 + PnP + EKF + 规划全链路正常
- `yolo` 推理耗时约 **10–20 ms/帧**（CPU，OpenVINO 默认线程数）
- 当前 OpenVINO 可见设备：**仅 CPU**（无 Intel GPU 插件）

> OpenVINO 的 `GPU` 指 **Intel 核显**，与本机 NVIDIA 独显无关；ARM/Jetson 上同样只有 CPU 插件，需换 TensorRT。

## 5. 需要 root 的可选项（自行执行）

```bash
# A. 想用 Intel 核显跑 OpenVINO GPU（README 第 6 步的 Neo 驱动）
#    装完后 device 才能写 GPU，否则保持 CPU
#    https://github.com/intel/compute-runtime/releases  (23.09.25812.14)
#    intel-opencl-icd / intel-level-zero-gpu / libigdgmm12

# B. 接实车时才需要
sudo apt install -y can-utils screen
sudo usermod -a -G dialout $USER     # 串口权限，重新登录生效
```

## 6. 迁移到 Jetson Orin Nano Super 时的差异

| 项 | 本机 | Jetson |
|---|---|---|
| 架构 | x86_64 | aarch64（仓库已带 `io/*/lib/arm64/*.so`） |
| OpenVINO | x86 归档包，可选 Intel GPU | 只有 CPU 插件（用 ubuntu20_arm64 包），性能不足 → 换 TensorRT |
| 模型 | `assets/*.xml` (IR) | IR 不能反导 ONNX，需从 `.pt` 重新导出后用 `trtexec --fp16` 编译 engine |
| 相机 | 走 `hikrobot/lib/amd64` | 走 `hikrobot/lib/arm64`（`CMakeSystemProcessor` 自动分支） |
| 构建参数 | `-j12` | `-j4`（8GB 内存，避免 OOM） |
