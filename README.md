# RMU 2027 装甲板四点检测与跟踪

项目使用 YOLO11-Pose 预测红蓝类别和 LED 外框四角点。数字分类器将角点对应的区域透视矫正到 32×32，识别 1、3、4、7。宽高比过小或数字置信度不足时，检测器只保留颜色与几何信息。跟踪器用已识别的装甲板初始化，再尝试关联未分类的观测。

**[V3.1 评估与复现](docs/V3_1.md)** · [推荐配置](sp_vision_25/configs/rm2027_v31.yaml) · [OpenVINO 权重](weights/v3_11n) · [部署说明](DEPLOY_GUIDE.md) · [Jetson 构建](sp_vision_25/JETSON_DEPLOY.md)

建议先用 **V3.1 640 INT8** 离线验证。与上一版使用同一组权重，检测门槛由 0.50 调到 0.38。按原有 V3 标签复测，正面识别从 509/513 提到 511/513，侧板定位从 54/69 提到 56/69，未匹配预测从 27 增至 33。另有 640 FP16 与 960×544 INT8 配置。默认 `rm2027.yaml` 仍使用 V2 权重。

[V3 训练和量化实验](docs/V3.md)与 [V3.1 逐类结果](docs/v31_results.json)记录了评估口径。V3.1 单独提供一套勘误标签，保留原数据供对照。重训需要与清单对应的 V2 图片及标签，仓库内的样例仅用于离线检查。

## 先做离线检查

以下命令从仓库根目录运行。Ubuntu 上需要 C++17、CMake、OpenCV（含 DNN）、Eigen3、fmt、spdlog、yaml-cpp、nlohmann-json、libusb 及 OpenVINO 开发文件。非默认安装路径可在配置时传入 `-DOpenVINO_DIR=/path/to/runtime/cmake`。Python 测试需要 NumPy 和 OpenCV。

```bash
python -m unittest discover -s tests -v
cmake -S sp_vision_25 -B sp_vision_25/build
cmake --build sp_vision_25/build -j2 --target rm2027_tracking_test rm2027_deploy_test rm2027_verify_test rm2027_ekf_video_test
ctest --test-dir sp_vision_25/build -R '^rm2027_' --output-on-failure

# 对仓库样例检查模型加载、检测和 PnP，并保存逐帧结果
(cd sp_vision_25 && ./build/rm2027_verify_test configs/rm2027_v31.yaml ../calib_640 /tmp/rm2027_sample.csv)
```

`Nonempty` 统计至少有一个输出的帧。它不能衡量漏检、错号、位置误差或重复检测。要评估识别效果，使用 [evaluate_v3.py](scripts/evaluate_v3.py) 在有标签的原图上运行。测试和回放工具无需连接相机或控制板。

## 数据和模型

| 路径 | 用途 |
|---|---|
| [V3.1 权重](weights/v3_11n)、[勘误表](data/v31_review.csv) | OpenVINO 640 与矩形模型、配套分类器及可选数据修订 |
| [manifest.csv](manifest.csv) | V2 视频组、抽样帧、自动标注数和待复核标记 |
| [data/v3_review.csv](data/v3_review.csv)、[data/v3_corners.csv](data/v3_corners.csv) | 按文件和标签行记录的删除、补标及角点修订 |
| [prepare_v3.py](scripts/prepare_v3.py)、[train_v3.py](scripts/train_v3.py) | 构建修订版数据集，单独训练定位模型和数字模型 |
| [calibration.py](scripts/calibration.py) | 仅从训练视频抽取校准图，验证视频分组和文件哈希 |
| `weights/yolo11{n,s}_pose_2cls/`、`weights/digit_cls/` | 已发布的两类 Pose 和数字模型 |
| `weights/yolo11{n,s}_pose/` | 兼容的旧八类模型 |
| [sp_vision_25](sp_vision_25) | C++ 检测、PnP、跟踪与回放程序 |
| [rm2027_pipeline.py](scripts/rm2027_pipeline.py) | 原始素材抽帧、自动标注及旧八类训练流程。请在新的工作目录运行 |

38 个源视频按视频组拆分，30 个训练、8 个验证。原始类别来自视频目录，顺序为 B1、B3、B4、B7、R1、R3、R4、R7。V3 保留 1,718 张训练原图与 396 张验证原图，修订后分别有 2,686 和 582 块标注。加上 V3.1 勘误后分别有 2,677 和 609 块标注。可选的 120 张背景裁图只加入训练集。这批标签仍含自动标注，验证视频参与模型选择，缺少独立场地测试。

默认输入为左上对齐补黑的 RGB `[1,3,640,640]`，像素归一化到 0–1。解耦版输出 `[1,18,8400]`，包含 4 个框参数、2 个颜色分数和 4 组 `(x,y,v)`。矩形 OpenVINO 版本的输入为 `[1,3,544,960]`，输出为 `[1,18,10710]`。八类版输出 `[1,24,8400]`。训练和评估 CSV 均按左上、左下、右下、右上排列，Solver 按左上、右上、右下、左下排列。

## 旧版演示与结果

[标注示例](docs/audit_mid_all8.jpg) · [B7 旋转回放](docs/demo_ekf_p1p2_decoupled_11n_B7.mp4) · [R7 远距回放](docs/demo_pip_5m_unseen_R7.mp4) · [八类版验证演示](docs/demo_val_unseen_yolo11s_pose.mp4)

[11n 历史评估](docs/eval_summary_rm2027_yolo11n_pose_2cls.json)和 [11s 历史评估](docs/eval_summary_rm2027_yolo11s_pose_2cls.json)依据 V2 的 585 条标注和 Python 中心距离匹配。V3 使用 C++ 实际输出、一对一 IoU 匹配、数字拒识和修订版标注。应在相同输入与相同评分规则下重新比较。旧视频的侧板标记与预测可用率不代表关联正确率或未来位置精度。
