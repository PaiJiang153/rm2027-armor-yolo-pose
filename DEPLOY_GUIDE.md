# RMU 2027 新装甲板四点 YOLO 三端部署指南

## 1. 模型规格与类别/角点约定

- **输入张量**：`images` — `[1, 3, 640, 640]`（RGB，归一化 `0~1`，左上角对齐黑边补齐，与 `sp_vision_25` 预处理一致；RDK X5 `.bin` 直接输入 `NHWC uint8 BGR`，由 BPU 硬件完成颜色转换与归一化）
- **输出张量**（C++ `YOLO11RM2027` / `YOLO11RM2027TRT` 与 `rdkx5_bpu_infer.py` 均**自动识别** 2 类与 8 类）：
  - **P1 解耦 2 类模型（推荐默认）**：`output0` — `[1, 18, 8400]` = `4 (cx,cy,w,h)` + `2 (0:Blue_Armor, 1:Red_Armor)` + `12 (4×(x,y,v))`
    - 配套 **161 KB 数字 CNN**：`weights/digit_cls/rm2027_digit_cls.onnx`（输入 `[1, 1, 32, 32]` 透视矫正 HSV-V 最大通道，输出 `4` 类 `[1, 3, 4, 7]`，宽高比门槛由 `digit_min_aspect` 配置，极窄侧板留给 `Tracker` 做 3D 物理空间关联）
    - RDK X5 BPU 9 头 `.bin`：`box_s{8,16,32}` `[1,64,H,W]` + `cls_s{8,16,32}` `[1,2,H,W]` + `kpt_s{8,16,32}` `[1,12,H,W]`
  - **旧 8 类端到端模型（向下兼容）**：`output0` — `[1, 24, 8400]`（`4..11` 为 `0:B1..7:R7`），RDK X5 BPU 9 头对应 `cls_s*` `[1,8,H,W]`
- **角点顺序**：训练输出 `0:TL → 1:BL → 2:BR → 3:TR`；C++ `YOLO11RM2027` / `YOLO11RM2027TRT` 与 `rdkx5_bpu_infer.py` 均已自动转为同济 `Solver` 顺时针顺序 `0:TL → 1:TR → 2:BR → 3:BL`。

---

## 2. 三端部署与验证

### A. 海康威视 + Jetson Orin Nano Super 8GB（TensorRT 10.x FP16 GPU 原生 C++ 后端）

在目标 Jetson 上准备 TensorRT 10.x、CUDA 运行时开发文件和 C++ 依赖。脚本启用 `SP_TENSORRT_ONLY=ON`，独立输出到 `sp_vision_25/build/jetson`，无需 OpenVINO。脚本按现有 ONNX 文件生成 FP16 引擎，仅用默认的 `yolo11s_pose_2cls` 和数字分类器做离线检查，不修改功耗模式、不启动相机或控制程序。

```bash
# 从仓库根目录执行，默认同时编译 standard
bash scripts/build_jetson_engine.sh

# 只需离线图片和视频工具时，可改用这一条，跳过相机 SDK
BUILD_STANDARD=OFF JOBS=2 bash scripts/build_jetson_engine.sh
```

图片检查中的 `Nonempty` 只表示有输出的帧数。准确率、延迟和相机标定需要单独验证。依赖、手动构建和运行路径见 [Jetson 部署指南](sp_vision_25/JETSON_DEPLOY.md)。

---

### B. Intel OpenVINO

[V3.1 离线入口](docs/V3_1.md)提供 640 INT8、640 FP16 和 960×544 INT8。C++ 的同步和异步路径从模型读取静态输入尺寸。矩形模型使用专用校准图，固定尺寸的 640 校准缓存不能直接复用。

仓库默认配置指向已发布的 `yolo11n_pose_2cls/openvino_fp16/best.xml` 和 `digit_cls/rm2027_digit_cls.onnx`。旧的 `calib_640` 来自验证视频，保留给旧版加载测试。请为新导出单独建校准集。每个 IR 的 XML 与同名 BIN 需要一起复制，模型路径按运行进程的工作目录解析。

1. 根据 [README](README.md) 编译并跑 CTest。离线图片检查用 `rm2027_verify_test`，第四个命令行参数可写出逐帧 CSV。
2. 根据 [V3 流程](docs/V3.md) 生成新的 FP16 和 INT8。在 YOLO11-Pose 上建议使用 `--float-scope decode`，保留浮点坐标解码，单独检查 IoU ≥ 0.70 的定位结果和额外检出。
3. 两类模型的默认检测置信度为 0.50，NMS 阈值为 0.35。数字拒识阈值是 0.55，默认预测宽高比门槛是 0.40。V3 实验也测了 0.35。旧八类分支专用的 `side_min_confidence` 不改变两类模型的检测阈值。
4. 单线程 `standard` 与异步 `mt_standard` 是硬件入口。启动前先核对相机内外参、物理尺寸、时间戳、协议与断连保护。异步检测暂不支持 ROI。打符模块可用 `enable_buff: false` 显式关闭，开启时要求 `model`、`fire_gap_time` 和 `predict_time` 齐全。

回放只统计关联与预测输出可用性。用原始 B7 3m 固定机位视频时，在 `sp_vision_25` 下运行以下命令。其他相机需要调整对应参数。

```bash
./build/rm2027_ekf_video_test configs/rm2027_demo_ekf.yaml /path/to/B7.mp4 /tmp/rm2027_replay.mp4 450
```

### C. 地平线 RDK X5

原始 ONNX 为 NCHW RGB。拆分版浮点 ONNX 的输入是 NHWC RGB，数值范围 0–1。板端编译模型接收 NHWC uint8 BGR。推理工具会对两种格式分别预处理，并单独报告预处理、推理及解码耗时。解码计时包含数字分类与板端输出反量化。

在含有 ONNX、ONNX Runtime、NumPy 和 OpenCV 的环境中，从仓库根目录执行以下命令。先按 [V3 流程](docs/V3.md) 定义工作目录并准备模型和校准集。

```bash
python scripts/build_rdkx5_bpu.py --verify-only --dataset "$W/dataset_pose" \
  --calib-dir "$W/exports/calib_640" --onnx "$W/runs/clean/pose/weights/best.onnx" \
  --out-dir "$W/exports/rdk_clean"
```

`--verify-only` 在 CPU 上核对九头输出，生成 `verification.json`、九头 ONNX、校准清单与 64 张 RGB 校准数据，每类 8 张。生成板端 BIN 还需安装兼容的 `hb_mapper`，去掉 `--verify-only`，换用新输出目录。可用 `--hb-mapper /path/to/hb_mapper` 指定路径。V3 只完成了浮点等价验证，仍需检查实际编译、量化误差、输出布局与板端耗时。

使用已发布的 V2 模型在板端做单帧加载检查时，可运行以下命令。

```bash
python3 scripts/rdkx5_bpu_infer.py \
  --model weights/yolo11n_pose_2cls/rm2027_yolo11n_pose_2cls_x5.bin \
  --digit-onnx weights/digit_cls/rm2027_digit_cls.onnx \
  --image calib_640/R3_7de94c52bd_f002280.jpg
```
