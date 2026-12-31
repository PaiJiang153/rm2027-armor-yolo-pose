# RMU 2027 新装甲板四点 YOLO 三端极致部署指南

## 1. 模型规格与类别/角点约定

- **输入张量**：`images` — `[1, 3, 640, 640]`（RGB，归一化 `0~1`，左上角对齐黑边补齐，与 `sp_vision_25` 预处理一致；RDK X5 `.bin` 直接输入 `NHWC uint8 BGR`，由 BPU 硬件完成颜色转换与归一化）
- **输出张量**：
  - OpenVINO / TensorRT 端到端模型：`output0` — `[1, 24, 8400]`
    - `0..3`：`cx, cy, w, h`（640 像素尺度）
    - `4..11`：8 类概率（`0:B1, 1:B3, 2:B4, 3:B7, 4:R1, 5:R3, 6:R4, 7:R7`）
    - `12..23`：4 个角点 `(x0, y0, v0, x1, y1, v1, x2, y2, v2, x3, y3, v3)`
  - RDK X5 BPU 9 头纯卷积 `.bin`：`box_s{8,16,32}` `[1,64,H,W]` + `cls_s{8,16,32}` `[1,8,H,W]` + `kpt_s{8,16,32}` `[1,12,H,W]`（配套稀疏 ARM 解码见 `scripts/rdkx5_bpu_infer.py`）
- **角点顺序**：训练输出 `0:TL → 1:BL → 2:BR → 3:TR`；C++ `YOLO11RM2027` / `YOLO11RM2027TRT` 与 `rdkx5_bpu_infer.py` 均已自动转为同济 `Solver` 顺时针顺序 `0:TL → 1:TR → 2:BR → 3:BL`。

---

## 2. 三端极致提速部署方案

### A. 海康威视 + Jetson Orin Nano Super 8GB（TensorRT 10.x FP16 GPU 原生 C++ 后端）

已内置原生 TensorRT 10.x 异步 GPU 推理后端 `sp_vision_25/tasks/auto_aim/yolos/yolo11_rm2027_trt.{hpp,cpp}`（使用 `enqueueV3` + pinned host memory + 自动检测 CUDA/nvinfer 编译）：

```bash
# 在 Jetson 上一键锁 25W + trtexec 编译 FP16 .engine + 编译 sp_vision_25 + 端到端验证：
bash scripts/build_jetson_engine.sh

# 上车运行（请先在 sp_vision_25/configs/rm2027_jetson_trt.yaml 填入实车内参、外参与 2027 新装甲板实测宽高）：
cd sp_vision_25
./build/standard configs/rm2027_jetson_trt.yaml
```

---

### B. Hasee i7-13700 小电脑 / `sp_vision_25`（OpenVINO FP16 & NNCF INT8）

已提供 **FP16** 与 **NNCF PTQ INT8** 两档 OpenVINO IR，实测（本机带后台负载单线程 CPU）对比：

| 模型 | 精度 | 体积 | 单线程 CPU 耗时 | 80 张 8 类图命中率 |
|---|---|---:|---:|---:|
| `yolo11s_pose` | FP16 | 19.0 MB | 71.85 ms | 98.8% |
| **`yolo11s_pose`** | **INT8** | **10.1 MB** | **39.46 ms (1.82×)** | **96.2%** |
| `yolo11n_pose` | FP16 | 5.2 MB | 26.65 ms | 92.5% |
| **`yolo11n_pose`** | **INT8** | **2.9 MB** | **16.50 ms (60.6 FPS)** | **93.8%** |

在 **i7-13700** 上建议：
1. 在 `sp_vision_25/configs/rm2027.yaml` 中将 `yolo11_rm2027_model_path` 指向 `../weights/yolo11s_pose/openvino_int8/best.xml`（或 `openvino_fp16` 配 `device: GPU` 跑 UHD 770 核显）；
2. 使用多线程异步流水线 `./build/mt_standard configs/rm2027.yaml` 跑满吞吐。

---

### C. 地平线 RDK X5 BPU（9 头纯卷积拆分 + `hb_mapper` 实编 `.bin`）

已将完整 YOLO11-pose 拆分为 9 个纯卷积输出头（`scripts/build_rdkx5_bpu.py` 验证与原 ONNX 数值误差 `cls=0.000000, kpt=0.000000, box=0.000122`），并用 `hb_mapper 1.24.3`（`march: bayes-e`）直接编译出可上板的 `.bin`（318 个算子中 317 个跑在 BPU INT8）：

| RDK X5 BPU 模型 | 体积 | BPU 子图合计耗时（估算） | 输出头余弦相似度 |
|---|---:|---:|---:|
| `weights/yolo11n_pose/rm2027_yolo11n_pose_x5.bin` | **3.62 MB** | **~5.7 ms（~175 FPS）** | `0.969 ~ 0.9999` |
| `weights/yolo11s_pose/rm2027_yolo11s_pose_x5.bin` | **10.70 MB** | **~13.9 ms（~72 FPS）** | `0.971 ~ 0.9999` (s8/s16) |

板端推理与稀疏 ARM 解码参考：
```bash
python3 scripts/rdkx5_bpu_infer.py \
  --model weights/yolo11n_pose/rm2027_yolo11n_pose_x5.bin \
  --image calib_640/B1_53a1f584ac_f000240.jpg
```
