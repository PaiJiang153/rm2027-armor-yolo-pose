# Jetson 上的 RM2027 TensorRT 部署

本指南适用于 JetPack 中带 TensorRT 10.x 的 Jetson。工程提供单独的 CMake 选项 `SP_TENSORRT_ONLY=ON`，使用已有的 `YOLO11RM2027TRT` 后端。默认工程仍使用 OpenVINO，两个构建目录各自独立。

## 1. 准备环境

- 安装与本机 JetPack 匹配的 TensorRT 10.x 开发文件、`trtexec` 和 CUDA 运行时开发文件。编译这条路径只需要 C++17 编译器。
- Ubuntu 下的通用开发包包括 `g++`、`cmake`、`libopencv-dev`、`libfmt-dev`、`libeigen3-dev`、`libspdlog-dev`、`libyaml-cpp-dev` 和 `nlohmann-json3-dev`。OpenCV 需包含 DNN 和视频读写模块。
- 编译 `standard` 还需要 `libusb-1.0-0-dev` 和仓库中两套 ARM64 相机 SDK 库。只做离线验证可跳过这些依赖。
- 从仓库根目录检查模型及输入数据是否齐全。

```bash
ls -lh weights/yolo11s_pose_2cls/rm2027_yolo11s_pose_2cls_jetson_trt_opset12.onnx
ls -lh weights/digit_cls/rm2027_digit_cls.onnx
ls calib_640 | head
```

## 2. 在目标板上构建

在仓库根目录选择一种方式执行。脚本编译程序、生成引擎，再用默认配置对 `calib_640` 运行离线图片检查。它不会更改功耗模式，也不会启动 `standard`。

```bash
# 编译离线工具和 standard
bash scripts/build_jetson_engine.sh

# 只编译离线工具，适用于没有相机 SDK 的环境
BUILD_STANDARD=OFF bash scripts/build_jetson_engine.sh
```

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `JOBS` | `2` | C++ 编译并发数，内存不足时设为 `1` |
| `BUILD_STANDARD` | `ON` | 设为 `OFF` 可跳过相机和通信模块 |
| `BUILD_DIR` | `build/jetson` | 相对路径从 `sp_vision_25/` 起算 |
| `TRTEXEC` | `/usr/src/tensorrt/bin/trtexec` | 本机 trtexec 可执行文件路径 |

TensorRT 或 CUDA 安装在非默认位置时，可设置 `TENSORRT_ROOT` 和 `CUDA_HOME`。首次配置前设置这些变量，或改用新的 `BUILD_DIR` 以免复用旧的 CMake 缓存。

脚本读取 `weights/<模型>/rm2027_<模型>_jetson_trt_opset12.onnx`，生成同目录的 `rm2027_<模型>_fp16.engine`。默认配置使用 `yolo11s_pose_2cls` 和数字分类器。若存在 `yolo11n_pose_2cls`、`yolo11s_pose`、`yolo11n_pose` 的 ONNX，脚本也会依次构建对应引擎。每个引擎在 trtexec 成功且输出非空后才替换原文件。更换设备或升级 TensorRT 后，请在目标板重新生成引擎。

### 已有本机引擎时只重新编译 C++

从本节起，所有命令都在 `sp_vision_25/` 下运行。若要编译 `standard`，将下面的 `OFF` 改为 `ON`。

```bash
cd sp_vision_25
cmake -S . -B build/jetson -DSP_TENSORRT_ONLY=ON -DSP_TRT_BUILD_STANDARD=OFF
cmake --build build/jetson --parallel 2
```

该构建只提供下列程序。OpenVINO 异步检测、`mt_standard`、`detector_video_test` 以及标定工具仍属于默认工程。

| 程序 | 用途 |
|---|---|
| `rm2027_verify_test` | 读取图片目录或视频，运行检测及 PnP，支持导出 CSV |
| `rm2027_ekf_video_test` | 离线视频检测、跟踪与可视化 |
| `standard` | 可选的相机和控制板程序 |

## 3. 离线复核

请显式传入 Jetson 配置。相对模型路径基于当前工作目录。配置中的 `yolo_name` 须为 `yolo11_rm2027_trt`，`yolo11_rm2027_trt_model_path` 指向本机引擎。其他后端的 `device` 和 XML 路径不参与此构建。

```bash
./build/jetson/rm2027_verify_test configs/rm2027_jetson_trt.yaml ../calib_640 detections.csv
./build/jetson/rm2027_ekf_video_test configs/rm2027_jetson_trt.yaml input.mp4 preview.mp4 450
```

- `Nonempty` 为至少检出一个候选的帧数，`Invalid PnP` 为位姿解算失败数。程序退出成功只说明输入可被处理。评估漏检、误检或角点误差时，请使用独立带标注数据。
- `Mean detect latency` 仅覆盖检测调用。记录端到端性能时还要测量采集、通信和其他处理时间。可用 `tegrastats` 同步观察内存与温度。
- 视频示例需替换为真实输入路径。程序会将视频帧缩放至 1280×720，并假设静止机位。检查距离前请确认配置内参与该画面匹配。

## 4. 设备接入前检查

`standard` 会连接相机和控制板。先在断开执行机构的条件下核对相机权限、CAN 接口、通信协议和停用逻辑。仓库提供的配置含示例参数，需核实实际相机内参、畸变、手眼外参和装甲板物理尺寸。更换镜头或修改 ROI、输出分辨率后，应重新核对标定。

```bash
ldd io/hikrobot/lib/arm64/libMvCameraControl.so
ldd io/mindvision/lib/arm64/libMVSDK.so
ldd build/jetson/standard
```

若出现 `not found`，先补齐对应运行库。确认设备接入与安全检查均已完成后，从 `sp_vision_25/` 启动 `./build/jetson/standard configs/rm2027_jetson_trt.yaml`。仅需验证模型时请使用上一节的两个离线工具。
