# RMU 2027 新装甲板四点 YOLO 三端极致部署指南

## 1. 模型规格与类别/角点约定

- **输入张量**：`images` — `[1, 3, 640, 640]`（RGB，归一化 `0~1`，左上角对齐黑边补齐，与 `sp_vision_25` 预处理一致；RDK X5 `.bin` 直接输入 `NHWC uint8 BGR`，由 BPU 硬件完成颜色转换与归一化）
- **输出张量**（C++ `YOLO11RM2027` / `YOLO11RM2027TRT` 与 `rdkx5_bpu_infer.py` 均**自动识别** 2 类与 8 类）：
  - **P1 解耦 2 类模型（推荐默认）**：`output0` — `[1, 18, 8400]` = `4 (cx,cy,w,h)` + `2 (0:Blue_Armor, 1:Red_Armor)` + `12 (4×(x,y,v))`
    - 配套 **161 KB 数字 CNN**：`weights/digit_cls/rm2027_digit_cls.onnx`（输入 `[1, 1, 32, 32]` 透视矫正 HSV-V 最大通道，输出 `4` 类 `[1, 3, 4, 7]`，仅在 `aspect ≥ 0.40` 的正面装甲板上执行，单次 CPU 耗时 `< 0.15 ms`；极窄侧板留给 `Tracker` 做 3D 物理空间关联）
    - RDK X5 BPU 9 头 `.bin`：`box_s{8,16,32}` `[1,64,H,W]` + `cls_s{8,16,32}` `[1,2,H,W]` + `kpt_s{8,16,32}` `[1,12,H,W]`
  - **旧 8 类端到端模型（向下兼容）**：`output0` — `[1, 24, 8400]`（`4..11` 为 `0:B1..7:R7`），RDK X5 BPU 9 头对应 `cls_s*` `[1,8,H,W]`
- **角点顺序**：训练输出 `0:TL → 1:BL → 2:BR → 3:TR`；C++ `YOLO11RM2027` / `YOLO11RM2027TRT` 与 `rdkx5_bpu_infer.py` 均已自动转为同济 `Solver` 顺时针顺序 `0:TL → 1:TR → 2:BR → 3:BL`。

---

## 2. 三端极致提速部署方案

### A. 海康威视 + Jetson Orin Nano Super 8GB（TensorRT 10.x FP16 GPU 原生 C++ 后端）

已内置原生 TensorRT 10.x 异步 GPU 推理后端 `sp_vision_25/tasks/auto_aim/yolos/yolo11_rm2027_trt.{hpp,cpp}`（`enqueueV3` + pinned host memory + SIMD `cv::dnn::blobFromImage` 预处理 + 自动兼容 2 类解耦 + Digit CNN）：

```bash
# 在 Jetson 上一键锁 25W + trtexec 编译 2-Class & 8-Class FP16 .engine + 编译 sp_vision_25 + 端到端验证：
bash scripts/build_jetson_engine.sh

# 上车运行（默认已指向 2-Class 解耦引擎 + rm2027_digit_cls.onnx，请先填入实车内参、外参与装甲板实测宽高）：
cd sp_vision_25
./build/standard configs/rm2027_jetson_trt.yaml
```

---

### B. Hasee i7-13700 小电脑 / `sp_vision_25`（OpenVINO FP16 & NNCF INT8）

已提供 **P1 解耦 2-Class** 的 **FP16** 与 **NNCF PTQ INT8** OpenVINO IR，C++ `rm2027_verify_test` 全 80 张 8 类实测命中率全部 **`100.0%`**：

| 模型（+ 161KB Digit CNN） | 精度 | 体积 | 80 张 8 类图命中率 / 检出块数 | 说明 |
|---|---|---:|---:|---|
| **`yolo11n_pose_2cls`（推荐默认）** | **FP16** | **5.39 MB** | **`100.0%` (80/80) / 126** | 算力仅 11s 1/4，精度追平 11s |
| **`yolo11n_pose_2cls`（极限单核 CPU）** | **INT8** | **2.92 MB** | **`100.0%` (80/80) / 128** | 比 FP16 提速 `1.44×`，零掉点 |
| `yolo11s_pose_2cls` | FP16 | 19.49 MB | **`100.0%` (80/80) / 128** | 最高侧板召回 `98.29%` |
| **`yolo11s_pose_2cls`（高精度加速）** | **INT8** | **10.05 MB** | **`100.0%` (80/80) / 132** | 比 FP16 提速 `3.60×`，检出最多 |

在 **i7-13700** 上建议：
1. 默认 `sp_vision_25/configs/rm2027.yaml` 已指向 `../weights/yolo11n_pose_2cls/openvino_fp16/best.xml` + `../weights/digit_cls/rm2027_digit_cls.onnx`（纯 CPU 极限帧率可切 `openvino_int8/best.xml`，或设 `device: GPU` 跑 UHD 770 核显）；
2. 使用多线程异步流水线 `./build/mt_standard configs/rm2027.yaml` 跑满吞吐。

---

### C. 地平线 RDK X5 BPU（9 头纯卷积拆分 + `hb_mapper` 实编 `.bin`）

已将 **P1 解耦 2-Class** 与 **经典 8-Class** YOLO11-pose 全部拆分为 9 个纯卷积输出头（`scripts/build_rdkx5_bpu.py` 验证与原 ONNX 数值误差 `cls=0.000000, kpt=0.000000, box=0.000122`），并用 `hb_mapper 1.24.3`（`march: bayes-e`）直接编译出可上板的 `.bin`：

| RDK X5 BPU 模型 | 类别模式 | 体积 | 输出头余弦相似度 |
|---|---|---:|---:|
| **`weights/yolo11n_pose_2cls/rm2027_yolo11n_pose_2cls_x5.bin`（首推）** | **2-Class + DigitCNN** | **3.69 MB** | **`0.978 ~ 0.999+`** |
| **`weights/yolo11s_pose_2cls/rm2027_yolo11s_pose_2cls_x5.bin`** | **2-Class + DigitCNN** | **10.89 MB** | **`0.969 ~ 0.9997`** |
| `weights/yolo11n_pose/rm2027_yolo11n_pose_x5.bin` | 8-Class 端到端 | 3.62 MB | `0.969 ~ 0.9999` |
| `weights/yolo11s_pose/rm2027_yolo11s_pose_x5.bin` | 8-Class 端到端 | 10.70 MB | `0.971 ~ 0.9999` |

板端推理与稀疏 ARM 解码 + 32×32 数字 CNN 参考（实测 5m 仅 12×10 px 远距 `R3` 命中 `conf=0.884`）：
```bash
python3 scripts/rdkx5_bpu_infer.py \
  --model weights/yolo11n_pose_2cls/rm2027_yolo11n_pose_2cls_x5.bin \
  --digit-onnx weights/digit_cls/rm2027_digit_cls.onnx \
  --image calib_640/R3_7de94c52bd_f002280.jpg
```
