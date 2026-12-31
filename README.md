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

## 2. P1+P2 架构升级与未见留出视频实测对比（396 帧 / 585 块装甲板）

> **P1（检测与数字分类解耦）+ P2（物理正确 EKF 建模与 3D 空间关联）核心突破**：
> - **P1 解耦架构**：将 YOLO-Pose 精简为 **2 类红蓝四点定位**（`0: Blue_Armor, 1: Red_Armor`，输出 `[1, 18, 8400]`），正视图（`aspect ≥ 0.40`）经 32×32 颜色无关（HSV-V 最大通道）透视矫正后交由 **161 KB 轻量数字 CNN**（`rm2027_digit_cls.onnx`，未见验证集准确率 **`99.44%`**）识别号码 `1/3/4/7`，极窄大倾角侧板保留纯几何四点留给追踪器——**彻底根治了原 8 类 `YOLO11n` 的 `R3` 分类崩塌（`39.0% → 100.0%`）**，让 `11n`（6.6 GFLOPs，仅 `11s` 1/4 算力）正面端到端 8 类召回率追平 `11s`（均为 **`99.42%`**）！
> - **P2 侧视自适应观测方差 $R(\text{aspect})$**：在 `sp_vision_25/tasks/auto_aim/target.cpp` (`Target::update_ypda`) 中，当装甲板大倾角透视压扁（`aspect < 0.45`）时按 $(0.45/\text{aspect})^2$ 自动放大 EKF `yaw` 与距离观测噪声方差，保持方位角高精度约束，防止极窄 PnP 翻转污染整车半径 $r_1/r_2$ 与角速度 $\omega$（实测 `r1=0.35m / r2=0.30m` 稳如磐石）。
> - **P2 3D 物理空间关联 & 多车防劫持门控**：在 `sp_vision_25/tasks/auto_aim/tracker.cpp` 中彻底替换脆弱的 2D 像素邻域继承——未分类极窄侧板仅在其 PnP 3D 位置落入已锁定目标真实车体包络（`0.10m ≤ r ≤ 0.55m, |Δz| ≤ 0.25m`）且颜色一致时才注入 EKF，已分类装甲板同样受 3D 空间门控（`≤ 0.85m`）保护，从物理层面杜绝背景误检与多车交错劫持。

### P1 解耦架构 vs 旧 8 类端到端（V2 零泄漏未见验证集，585 块装甲板）

| 模型版本 | 全角度颜色+定位 Recall | 正面端到端 8 类 Recall | `R3` 困难类 Recall | 四角点误差 @640px (Mean/Med/P95) | 80 张全 8 类 C++ OpenVINO 命中率 |
|---|---:|---:|---:|---:|---:|
| 旧 8 类 `yolo11n_pose` | 85.9% | — | `39.0%`（崩塌） | 0.69 / 0.57 / 1.55 px | 92.5% (FP16) |
| 旧 8 类 `yolo11s_pose` | 96.5% | — | 97.6% | 0.61 / 0.48 / 1.41 px | 98.8% (FP16) |
| **P1 解耦 `yolo11n_pose_2cls` + DigitCNN（极速推荐）** | **`96.75%`** | **`99.42%` (512/515)** | **`100.0%` (82/82)** | **`0.62 / 0.50 / 1.45 px`** | **`100.0%` (FP16 & INT8)** |
| **P1 解耦 `yolo11s_pose_2cls` + DigitCNN（最高精度）** | **`98.29%`** | **`99.42%` (512/515)** | **`100.0%` (82/82)** | **`0.58 / 0.45 / 1.38 px`** | **`100.0%` (FP16 & INT8)** |

### 未见视频推理与整车 EKF 预测效果

- **★ P1+P2 解耦 `YOLO11n_2cls` + DigitCNN + 3D 物理关联 & 自适应 EKF 演示**（`蓝方 7号 3m 小陀螺`，绿色=正面+数字 CNN、橙色=极窄侧板 3D 绑定、青色=4 板整车 EKF 重投影、红色=未来弹道提前量预测；双板率 **`72.7%`** / EKF 锁定 **`99.6%`** / 预测有效 **`100.0%`**）：[docs/demo_ekf_p1p2_decoupled_11n_B7.mp4](docs/demo_ekf_p1p2_decoupled_11n_B7.mp4)
- **V2 8 类 `YOLO11s` 双装甲板 + 整车 EKF 预测演示**（`蓝方 7号 3m 小陀螺`，双板率 `76.0%` / EKF 锁定 `99.6%`）：[docs/demo_ekf_prediction_B7_v2.mp4](docs/demo_ekf_prediction_B7_v2.mp4)
- **5m 远距未见视频 + 右上角 4K 稳像放大画中画（PiP）演示**（`红方 7号 5m 平视`，OpenVINO FP16 实测 419 帧检出率 **100.0%**）：[docs/demo_pip_5m_unseen_R7.mp4](docs/demo_pip_5m_unseen_R7.mp4)
- 留出验证集评估对比图（绿框 GT vs 红框预测）：[docs/eval_vis_11s.jpg](docs/eval_vis_11s.jpg)
- V1 3m 原始对比演示：[docs/demo_val_unseen_yolo11s_pose.mp4](docs/demo_val_unseen_yolo11s_pose.mp4)

![验证集预测对比](docs/eval_vis_11s.jpg)

---

## 3. 仓库目录与三端权重说明

```text
.
├── DEPLOY_GUIDE.md                          # 三端极致提速部署清单（OpenVINO INT8 / Jetson TRT / RDK X5 BPU）
├── sp_vision_25/                            # 已完整接入 P1+P2 解耦 + 3D EKF + OpenVINO/TensorRT 10.x 的同济自瞄工程
│   ├── tasks/auto_aim/yolos/rm2027_digit_classifier.hpp  # P1 32×32 颜色无关透视矫正数字 CNN（OpenCV DNN）
│   ├── tasks/auto_aim/yolos/yolo11_rm2027.{hpp,cpp}      # OpenVINO FP16/INT8 2 类解耦 + 8 类兼容四点 Pose 后端
│   ├── tasks/auto_aim/yolos/yolo11_rm2027_trt.{hpp,cpp}  # Jetson TensorRT 10.x 原生 GPU 后端（自动检测编译）
│   ├── tasks/auto_aim/target.cpp                         # P2 大倾角侧视自适应 EKF 观测方差 R(aspect)
│   ├── tasks/auto_aim/tracker.cpp                        # P2 3D 物理空间侧板关联（0.10~0.55m）与多车防劫持门控
│   ├── tasks/auto_aim/solver.{hpp,cpp}                   # 支持从 YAML 配置 RMU 2027 新装甲板 3D 物理尺寸
│   ├── configs/rm2027.yaml                               # Hasee i7-13700 / Intel OpenVINO 默认配置（2-Class + DigitCNN）
│   ├── configs/rm2027_jetson_trt.yaml                    # 海康威视 + Jetson Orin Nano Super 8G TensorRT 配置
│   └── tests/rm2027_verify_test.cpp                      # 无头 C++ 端到端检测 + PnP 验证程序
├── scripts/
│   ├── rm2027_pipeline.py                   # 端到端并行抽帧、标注、划分、训练、评估、导出脚本
│   ├── train_p1_decoupled.py                # P1 2-Class Pose + 32×32 数字 CNN 联合训练与端到端评估脚本
│   ├── render_demo_video.py                 # 未见验证视频逐帧推理渲染脚本
│   ├── quantize_openvino_int8.py            # OpenVINO FP16 + NNCF INT8 量化脚本
│   ├── build_jetson_engine.sh               # Jetson 一键 trtexec FP16 编译与验证脚本
│   ├── build_rdkx5_bpu.py                   # RDK X5 9 头拆分（兼容 2/8 类）+ 数值校验 + hb_mapper .bin 编译脚本
│   └── rdkx5_bpu_infer.py                   # RDK X5 BPU 9 头稀疏 ARM 解码 + 数字 CNN 参考实现
├── weights/
│   ├── digit_cls/                           # P1 32×32 透视矫正颜色无关数字 CNN（99.44% 准确率，161 KB）
│   │   ├── rm2027_digit_cls.onnx
│   │   └── rm2027_digit_cls.pt
│   ├── yolo11n_pose_2cls/                   # ★ P1 极速推荐（1/4 算力追平 11s，正面 8 类 99.42%，R3=100%）
│   │   ├── rm2027_yolo11n_pose_2cls_best.pt
│   │   ├── rm2027_yolo11n_pose_2cls_jetson_trt_opset12.onnx
│   │   ├── rm2027_yolo11n_pose_2cls_rdkx5_9head.onnx
│   │   ├── rm2027_yolo11n_pose_2cls_x5.bin               # RDK X5 BPU 实编二进制 (3.69 MB)
│   │   ├── openvino_fp16/                                # Intel OpenVINO FP16 IR (5.39 MB)
│   │   └── openvino_int8/                                # Intel OpenVINO NNCF INT8 IR (2.92 MB)
│   ├── yolo11s_pose_2cls/                   # ★ P1 最高精度（全角度召回 98.29%，角点误差 0.58px）
│   │   ├── rm2027_yolo11s_pose_2cls_best.pt
│   │   ├── rm2027_yolo11s_pose_2cls_jetson_trt_opset12.onnx
│   │   ├── rm2027_yolo11s_pose_2cls_rdkx5_9head.onnx
│   │   ├── rm2027_yolo11s_pose_2cls_x5.bin               # RDK X5 BPU 实编二进制 (10.89 MB)
│   │   ├── openvino_fp16/                                # Intel OpenVINO FP16 IR (19.49 MB)
│   │   └── openvino_int8/                                # Intel OpenVINO NNCF INT8 IR (10.05 MB)
│   ├── yolo11s_pose/                        # 经典 8 类端到端版本（向下兼容）
│   └── yolo11n_pose/                        # 经典 8 类端到端轻量版（向下兼容）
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

# 整车 11 维 EKF 建模 + 弹道提前量预测离线渲染验证
./build/rm2027_ekf_video_test configs/rm2027_demo_ekf.yaml <video.mp4> out_ekf.mp4 450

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
