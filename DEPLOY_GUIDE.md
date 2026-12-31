# RMU 2027 新装甲板四点 YOLO 部署指南

## 1. 模型规格与类别/角点约定

- **输入张量**：`images` — `[1, 3, 640, 640]`（RGB，归一化 `0~1`，左上角对齐黑边补齐，与 `sp_vision_25` 预处理一致）
- **输出张量**：`output0` — `[1, 24, 8400]`
  - `0..3`：`cx, cy, w, h`（640 像素尺度）
  - `4..11`：8 类概率（`0:B1, 1:B3, 2:B4, 3:B7, 4:R1, 5:R3, 6:R4, 7:R7`）
  - `12..23`：4 个角点 `(x0, y0, v0, x1, y1, v1, x2, y2, v2, x3, y3, v3)`
- **角点顺序**：`0:TL(左上) → 1:BL(左下) → 2:BR(右下) → 3:TR(右上)`

## 2. 三端部署选型与命令

### A. 海康威视 + Jetson Orin Nano Super 8GB（推荐 `yolo11s_pose`）
将 `weights/yolo11s_pose/rm2027_yolo11s_pose_jetson_trt_opset12.onnx` 拷到 Jetson 上，本机编译 TensorRT FP16 引擎：
```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=rm2027_yolo11s_pose_jetson_trt_opset12.onnx \
  --saveEngine=rm2027_yolo11s_pose_fp16.engine \
  --fp16 \
  --shapes=images:1x3x640x640
```

### B. Intel i7-13700 / `sp_vision_25`（OpenVINO FP16）
- 优先使用 `weights/yolo11s_pose/openvino_fp16/best.xml`（+ `best.bin`）；追求极限帧率可选 `weights/yolo11n_pose/openvino_fp16/`。
- 适配 `sp_vision_25/tasks/auto_aim/yolos/yolo11.hpp` & `yolo11.cpp` 的 3 处必改项：
  1. `class_num_` 从 `38` 改为 `8`（映射到 `B1/B3/B4/B7/R1/R3/R4/R7`）。
  2. 关键点切片改为 `colRange(4 + 8, 24)`，读取步长从 `i * 2 + 0/1` 改为 `i * 3 + 0/1`（跳过 visibility）。
  3. **必须更新 `solver.cpp` 中的 3D 物理尺寸**为 RMU 2027 新装甲板闭合 LED 外框真实宽高！

### C. 地平线 RDK X5 BPU（`RDK_X5`）
- 使用 `weights/yolo11n_pose/rm2027_yolo11n_pose_rdkx5_bpu_opset11.onnx`（极速轻量，最适合 BPU INT8 量化）或 `11s` 版本。
- `calib_640/` 内已准备好 80 张覆盖全 8 类的 640×640 校准图，可直接用于 `hb_mapper` PTQ 量化校准。
