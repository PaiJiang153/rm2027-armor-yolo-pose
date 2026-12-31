# RMU 2027 新装甲板四点 YOLO-Pose 全流程与三端部署模型

面向 **RoboMaster 2027 新装甲板（闭合 LED 发光外框）** 的端到端四点检测与分类模型，涵盖 **HTTP Range 流式自动标注、零泄漏视频分组训练、双尺寸模型对比，以及三端部署导出**（Intel OpenVINO FP16 / Jetson Orin Nano Super TensorRT / 地平线 RDK X5 BPU）。

![全 8 类自动标注放大复检图](docs/audit_mid_all8.jpg)

---

## 1. 数据与标注亮点

- **数据来源**：RMU 2027 官方 38 个 4K 无声实拍素材（涵盖 2m 俯拍、3m 平视、5m 远距平视，共 9.57 GB），通过 HTTP Range 流式按需拉取，不落盘整包。
- **8 类目录真值**：直接解析官方目录真值，零 OCR 误差：
  - `0: B1`, `1: B3`, `2: B4`, `3: B7`, `4: R1`, `5: R3`, `6: R4`, `7: R7`
- **抗过曝 & 抗黄灯误检的闭合 LED 四角点提取**：
  - 红/蓝严格 HSV 色相 + `R-G` / `B-R` 门限（彻底屏蔽底盘黄色反光与场边蓝箱）；
  - 64×64 透视矫正自检（四边闭合发光 + 绝对/相对内部暗度双门限，兼容强光过曝帧）；
  - 同帧相对高度过滤（`h >= 0.55 * max_h`）剔除底盘小指示灯，保留小陀螺大倾角双装甲板；
  - 按装甲板角点位移 `>= 8px` 去重，自动隔离可疑帧，最终入库 **1,973 张**高质量 1080p 标注帧。
- **零泄漏划分**：严格按原视频分组分层划分（**Train 1,615 帧 / Val 358 帧，8 个独立留出视频每类各 1 个**），训练强制 `fliplr=0.0, flipud=0.0`。

---

## 2. 未见留出视频实测对比（358 帧）

| 指标 | `rm2027_yolo11n_pose`（极速轻量） | `rm2027_yolo11s_pose`（**推荐主力**） |
|---|---:|---:|
| **Box Precision / Recall** | `88.3%` / `85.5%` | **`92.5%` / `96.0%`** |
| **Box mAP50 / mAP50-95** | `96.84%` / `86.47%` | **`96.92%` / `87.08%`** |
| **Pose 四角点 mAP50 / mAP50-95** | `97.23%` / `96.82%` | **`97.41%` / `97.01%`** |
| **四角点误差 @640px (Mean / Median / P95)** | `0.67` / `0.55` / `1.57 px` | **`0.59` / `0.47` / `1.40 px`** |
| **远距 3 号分类召回 (B3 / R3)** | `62.4%` / `47.1%` | **`90.3%` / `91.4%`** |

### 未见视频推理效果

- 留出验证集评估对比图（绿框 GT vs 红框预测）：[docs/eval_vis_11s.jpg](docs/eval_vis_11s.jpg)
- **5m 远距未见视频 + 右上角 4K 稳像放大画中画（PiP）演示**（`红方 7号 5m 平视`，OpenVINO FP16 实测 419 帧检出率 **100.0%**）：[docs/demo_pip_5m_unseen_R7.mp4](docs/demo_pip_5m_unseen_R7.mp4)
- 3m 小陀螺双装甲板未见视频推理演示（`蓝方 7号 3m 平视`，461 帧检出率 **100.0%**）：[docs/demo_val_unseen_yolo11s_pose.mp4](docs/demo_val_unseen_yolo11s_pose.mp4)

![验证集预测对比](docs/eval_vis_11s.jpg)

---

## 3. 仓库目录与三端权重说明

```text
.
├── DEPLOY_GUIDE.md                          # 三端极致提速部署清单（OpenVINO INT8 / Jetson TRT / RDK X5 BPU）
├── sp_vision_25/                            # 已完整接入 OpenVINO + Jetson TensorRT 10.x 后端的同济自瞄工程
│   ├── tasks/auto_aim/yolos/yolo11_rm2027.{hpp,cpp}      # OpenVINO FP16/INT8 8 类四点 Pose 后端
│   ├── tasks/auto_aim/yolos/yolo11_rm2027_trt.{hpp,cpp}  # Jetson TensorRT 10.x 原生 GPU 后端（自动检测编译）
│   ├── tasks/auto_aim/solver.{hpp,cpp}                   # 支持从 YAML 配置 RMU 2027 新装甲板 3D 物理尺寸
│   ├── configs/rm2027.yaml                               # Hasee i7-13700 / Intel OpenVINO 配置
│   ├── configs/rm2027_jetson_trt.yaml                    # 海康威视 + Jetson Orin Nano Super 8G TensorRT 配置
│   └── tests/rm2027_verify_test.cpp                      # 无头 C++ 端到端检测 + PnP 验证程序
├── scripts/
│   ├── rm2027_pipeline.py                   # 端到端并行抽帧、标注、划分、训练、评估、导出脚本
│   ├── render_demo_video.py                 # 未见验证视频逐帧推理渲染脚本
│   ├── quantize_openvino_int8.py            # OpenVINO NNCF INT8 量化脚本
│   ├── build_jetson_engine.sh               # Jetson 一键 trtexec FP16 编译与验证脚本
│   ├── build_rdkx5_bpu.py                   # RDK X5 9 头拆分 + 数值校验 + hb_mapper .bin 编译脚本
│   └── rdkx5_bpu_infer.py                   # RDK X5 BPU 9 头稀疏 ARM 解码参考实现
├── weights/
│   ├── yolo11s_pose/                        # 高精度主力（Jetson / i7 OpenVINO / RDK X5 BPU）
│   │   ├── rm2027_yolo11s_pose_best.pt
│   │   ├── rm2027_yolo11s_pose_jetson_trt_opset12.onnx
│   │   ├── rm2027_yolo11s_pose_rdkx5_9head.onnx          # RDK X5 纯卷积 9 头 ONNX
│   │   ├── rm2027_yolo11s_pose_x5.bin                    # RDK X5 BPU 实编二进制 (~13.9ms BPU)
│   │   ├── openvino_fp16/                                # Intel OpenVINO FP16 IR
│   │   └── openvino_int8/                                # Intel OpenVINO NNCF INT8 IR (1.82x 提速)
│   └── yolo11n_pose/                        # 极速轻量版（RDK X5 BPU / 极限帧率 OpenVINO）
│       ├── rm2027_yolo11n_pose_best.pt
│       ├── rm2027_yolo11n_pose_jetson_trt_opset12.onnx
│       ├── rm2027_yolo11n_pose_rdkx5_9head.onnx          # RDK X5 纯卷积 9 头 ONNX
│       ├── rm2027_yolo11n_pose_x5.bin                    # RDK X5 BPU 实编二进制 (~5.7ms BPU)
│       ├── openvino_fp16/                                # Intel OpenVINO FP16 IR
│       └── openvino_int8/                                # Intel OpenVINO NNCF INT8 IR (60.6 FPS 单核)
├── calib_640/                               # 80 张分层 640x640 校准图（用于 BPU / INT8 量化）
└── docs/                                    # 抽检图、评估 JSON、训练曲线与演示视频
```

### 快速编译运行已接入的 `sp_vision_25`（Intel OpenVINO）

```bash
cd sp_vision_25
cmake -B build
cmake --build build --target rm2027_verify_test detector_video_test standard mt_standard -j$(nproc)

# 无头端到端 C++ 验证（OpenVINO 检测 + Solver PnP）
./build/rm2027_verify_test configs/rm2027.yaml ../calib_640

# 视频可视化测试
./build/detector_video_test -c=configs/rm2027.yaml ../docs/demo_val_unseen_yolo11s_pose.mp4

# 实车运行（请先在 configs/rm2027.yaml 填入实车相机内参、外参与 2027 新装甲板 LED 框实测宽高）
./build/standard configs/rm2027.yaml
# 或多线程版本（MultiThreadDetector 已原生兼容 yolo11_rm2027）：
./build/mt_standard configs/rm2027.yaml
```

### 输入输出约定
- **输入**：`images` `[1, 3, 640, 640]`（RGB，0~1 归一化，左上角对齐黑边补齐）
- **输出**：`output0` `[1, 24, 8400]` = `4 (cx,cy,w,h)` + `8 (B1,B3,B4,B7,R1,R3,R4,R7)` + `12 (4×(x,y,v))`
- **角点顺序**：`0:TL(左上) → 1:BL(左下) → 2:BR(右下) → 3:TR(右上)`

详细部署命令（Jetson `trtexec --fp16`、`sp_vision_25` `yolo11.cpp` 改造要点、`solver.cpp` 3D 尺寸更新提醒、RDK X5 `hb_mapper` 校准）见 [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md)。

---

## 4. 一键复现训练

```bash
pip install ultralytics openvino onnx onnxslim opencv-python-headless
python scripts/rm2027_pipeline.py extract --workers 12 --target-fps 2.5 --max-width 1920
python scripts/rm2027_pipeline.py split --val-ratio 0.15
python scripts/rm2027_pipeline.py train --model yolo11s-pose.pt --name rm2027_yolo11s_pose --epochs 100 --batch 64
python scripts/rm2027_pipeline.py eval --weights runs/rm2027_yolo11s_pose/weights/best.pt --name rm2027_yolo11s_pose
python scripts/rm2027_pipeline.py export --weights runs/rm2027_yolo11s_pose/weights/best.pt --name rm2027_yolo11s_pose
```
