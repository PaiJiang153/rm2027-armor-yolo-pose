# Jetson Orin Nano Super 8G 部署 + 性能优化清单

> 适用：`sp_vision_25`（RM 自瞄）从 NUC（i7-1260P + OpenVINO）迁移到 Jetson Orin Nano Super 8G。
> 本文所有耗时数据中，标注「实测」的为本机 x86 上跑出来的，标注「估算」的为量级推算，上板后请以自己的 `tegrastats` / 日志为准。

---

## 0. 先定位你现在卡在哪（不要盲目优化）

按顺序做三步，5 分钟能定位 90% 的问题：

```bash
# ① 确认不是功耗墙
sudo nvpmodel -q            # 必须是 25W（mode 0），不是 15W/7W
sudo jetson_clocks          # 锁最高频
# 另开一个窗口：
tegrastats                  # 看 GR3D_FREQ（GPU 占用）、CPU 各核、温度、功耗

# ② 只测相机链路（相机能不能跑满帧）
./build/camera_detect_test -c configs/demo.yaml

# ③ 只测推理（不接相机，用仓库自带视频）
./build/detector_video_test assets/demo/demo.avi -c configs/demo.yaml
```

日志里 `yolo: xx ms` 就是每帧推理耗时。判读：

| 现象 | 结论 |
|---|---|
| `GR3D_FREQ` 一直是 0% | 你根本没在用 GPU（OpenVINO 在 Jetson 上只有 CPU 插件，这是**正常现象**） |
| `yolo: 60~150 ms` | 推理是瓶颈 → 做 P0 / P1 |
| `yolo: 10~20 ms` 但整体仍卡 | 后处理 / 传统精修 / 图像转换 / 规划器 → 做 P3~P6 |
| 相机测试帧率 < 80 | 采集链路（Bayer→BGR、USB 带宽）→ 做 P2 |
| 温度 > 85℃ 或功耗掉到 10W | 散热不够，先解决风扇/风道 |

> `standard.cpp` 主循环本身**没有计时日志**，只有 `auto_aim_test` / `detector_video_test` 有。要测主循环请临时加 `fmt::print`，或直接用 `auto_aim_test` 对比。

---

## 1. 部署清单（按顺序执行）

### 1.1 系统

- [ ] 刷 **JetPack 6.x**（Ubuntu 22.04 / GCC 11 / CUDA 12.6 / TensorRT 10.3），系统盘优先 NVMe
- [ ] 电源：DC 供电（不要用 USB-C 供电的降级模式），官方 19V 电源
- [ ] 散热：必须装风扇/散热片，25W 持续跑视觉不加散热会在 2~3 分钟内降频
- [ ] 关掉不用的桌面特效/浏览器；如果要极致，可 `sudo systemctl set-default multi-user.target` 走纯命令行

```bash
sudo nvpmodel -m 0          # 25W
sudo jetson_clocks
sudo nvpmodel -q            # 复核
```

### 1.2 依赖

```bash
sudo apt update
sudo apt install -y git g++ cmake can-utils screen \
    libopencv-dev libfmt-dev libeigen3-dev libspdlog-dev \
    libyaml-cpp-dev libusb-1.0-0-dev nlohmann-json3-dev
# libceres-dev 只有打符/标定真正用到；本仓库 auto_buff 源码不含 ceres，
# 我们的 CMake 已改成 QUIET，可以不装
```

### 1.3 推理后端（二选一）

| 方案 | 做法 | 性能 |
|---|---|---|
| **A. OpenVINO ARM64（兜底，先跑通）** | 下 `openvino_toolkit_ubuntu20_2024.6.0.17404.4c0f47d2335_arm64.tgz`（2024.6 **没有 ubuntu22 的 arm64 包**，用 ubuntu20 的即可），解压到 `~/opt/openvino_2024.6.0` | 仅 CPU 插件，**慢 5~10 倍** |
| **B. TensorRT（推荐，最终方案）** | JetPack 自带，模型转 ONNX → `trtexec --fp16` 编 engine | 快，见 P0 |

> 注意：OpenVINO 的 `GPU` 是 **Intel 核显**，Jetson 上没有，写 `device: GPU` 会直接抛异常。
> 本仓库 `configs/*.yaml` 里 `device` 一律填 `CPU`。

### 1.4 相机

- 仓库已经内置 aarch64 的 SDK 动态库：`io/hikrobot/lib/arm64/libMvCameraControl.so`、`io/mindvision/lib/arm64/libMVSDK.so`，CMake 会按架构自动选
- 上板后先验证依赖是否齐全：

```bash
ldd io/hikrobot/lib/arm64/libMvCameraControl.so | grep "not found"
# 有 not found 就装官方 MVS ARM64 版补齐，或把 SDK 的 lib 目录加进 LD_LIBRARY_PATH
```

- USB3 口带宽：1440×1080×1.5B×150fps ≈ 350 MB/s，USB3.0 够；**不要接在 USB Hub 上**
- udev 权限（非 root 跑相机必需）：

```bash
# 海康 MVS 安装脚本一般会装 /etc/udev/rules.d/ 下的规则，装完执行：
sudo udevadm control --reload-rules && sudo udevadm trigger
```

### 1.5 下位机通信

```bash
# 串口（C 板 CDC-ACM → /dev/gimbal）
sudo usermod -a -G dialout $USER        # 重新登录生效
# udev 规则见 README 3.2 第 7 步

# CAN（两种任选）
# 1) Orin 40pin 上的 mcp2515：用 jetson-io 打开 can0/can1 的 device tree
sudo /opt/nvidia/jetson-io/jetson-io.py
sudo ip link set can0 up type can bitrate 1000000
# 2) USB2CAN（gs_usb 驱动内核自带），插上即出现 can0
```

### 1.6 编译

```bash
cd ~/sp_vision_25
# 8G 内存，别用 -j$(nproc)，会 OOM
cmake -B build \
  -DCMAKE_PREFIX_PATH="$HOME/.local;$HOME/opt/openvino_2024.6.0" \
  -DOpenVINO_DIR="$HOME/opt/openvino_2024.6.0/runtime/cmake" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
make -C build -j4
```

### 1.7 标定（Jetson 上必须重跑一遍）

相机换了平台/镜头装拆过，**内参和手眼矩阵必须重新标**，否则 PnP 解算误差会直接吃掉命中率：

```bash
./build/capture                 # 采集标定图
./build/calibrate_camera        # 内参
./build/calibrate_handeye       # 手眼 T_camera2gimbal
```
把结果写回 `configs/<你的车>.yaml` 的 `camera_matrix` / `distort_coeffs` / `R_camera2gimbal` / `t_camera2gimbal`。

### 1.8 自启

README 的 `.desktop + screen` 在 JetPack 桌面可用，但掉电/异常重启不够可靠，建议 systemd：

```ini
# /etc/systemd/system/sp_vision.service
[Unit]
Description=sp_vision
After=multi-user.target

[Service]
User=rm
WorkingDirectory=/home/rm/sp_vision_25
ExecStart=/home/rm/sp_vision_25/build/standard configs/standard3.yaml
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

### 1.9 参数（改完必须重调）

Jetson 端到端延迟比 NUC 高 **3~8 ms**，规划器里打包的延迟参数要重新整定，否则高速小陀螺会系统性打偏：

```yaml
# configs/<车>.yaml
low_speed_delay_time: 0.015    # → 视实测加到 0.020~0.030
high_speed_delay_time: 0.030   # → 视实测加到 0.035~0.045
```

调法：拍 240fps 慢动作，看弹着点；或临时在发弹前后打时间戳量端到端。

---

## 2. 代码层改动清单（逐文件）

| # | 文件 | 现状 | 改法 | 收益 |
|---|---|---|---|---|
| 1 | `CMakeLists.txt` / `tasks/*/CMakeLists.txt` | 硬编码 `/opt/intel/openvino_2024.6.0` | 已改为可 `-DOpenVINO_DIR` 覆盖 + `~/opt` 回退 | 免 root 编译 |
| 2 | `tasks/auto_buff/CMakeLists.txt` | `find_package(Ceres REQUIRED)` | 已改 `QUIET`（源码未用 ceres） | 少装一个重依赖 |
| 3 | `tasks/auto_aim/classifier.cpp:13` | 构造时额外 `compile_model(ovmodel,"AUTO")`，但 `classify()` 用的是 `cv::dnn`，`ovclassify()` **从未被调用** | 删掉这三行（或改成懒加载） | 启动快 1~3 s，省一份内存 |
| 4 | `io/hikrobot/hikrobot.cpp:90` | `MV_CC_SetFrameRate(handle_, 150)` | 改 100~120（先测） | 采集线程不再堵 |
| 5 | `io/hikrobot/hikrobot.cpp:141` | `cv::cvtColor` Bayer→RGB 单线程 | 降分辨率/ROI，或降到 90fps | 省 20~40% 单核 |
| 6 | `tasks/auto_aim/yolos/yolov8.cpp:94` | 每帧 `create_infer_request()` + 新建 416×416 Mat | 提成成员变量复用 | 少 2~5 ms/帧（ARM 上更明显） |
| 7 | `tasks/auto_aim/yolos/yolov5.cpp:90` / `yolo11.cpp` | 同上 | 同上 | 同上 |
| 8 | `tasks/auto_aim/multithread/mt_detector.cpp:62` | `queue_.push({img.clone(), ...})` | 去掉 `clone()`（`camera.read` 已给新 Mat） | 省 4.7MB/帧 拷贝 |
| 9 | `tasks/auto_aim/multithread/mt_detector.hpp:37` | 队列深度 16 | 改成 1~2（旧帧直接丢） | 防止延迟堆积 |
| 10 | `configs/*.yaml` | `use_traditional: true` | 改成 `false`（先看识别效果） | 省 2~10 ms/帧 |
| 11 | `tasks/auto_aim/yolos/yolo11.cpp:39`、`yolov5.cpp` | 输入 640×640 | 换 `yolov8`（416×416） | 计算量少 2.4 倍 |
| 12 | 新增 `tasks/auto_aim/yolos/yolov8_trt.*` | 无 | TensorRT 后端，见 P0 | 6~10 倍 |
| 13 | `tasks/auto_aim/planner/planner.hpp:13-15` | `DT=0.01`, `HORIZON=100` | 降到 `HALF_HORIZON=40` 或 20ms 解一次 | 省 1~3 ms/帧 |
| 14 | `src/standard.cpp` | 单线程串行 | 用 `mt_standard`（异步检测）或自建双缓冲 | 吞吐 +30~50% |

---

## 3. 优化项（按收益从高到低）

### P0　换 TensorRT 推理后端（收益最大，必做）

**现状**：OpenVINO 在 Jetson 只有 CPU 插件，yolov8/yolov5 走 ARM CPU，单帧 60~150 ms（估算），这是你「很卡」的主因。

**做法**：

1. 拿到 `.pt`（文献 [1][2] 的开源网络或自训），导出 ONNX（**仓库里的 `.xml` 是 IR，不能反导 ONNX**）：

```bash
yolo export model=best.pt format=onnx opset=12 imgsz=416 simplify=True
```

2. 板上编译 engine（**必须板上编，engine 与 TRT 版本强绑定**）：

```bash
/usr/src/tensorrt/bin/trtexec --onnx=best.onnx --fp16 \
  --shapes=images:1x3x416x416 --saveEngine=yolov8.engine
```

3. 新增 `tasks/auto_aim/yolos/yolov8_trt.{hpp,cpp}`，实现现成的 `YOLOBase` 接口（`detect` + `postprocess`），后处理直接复用 `yolov8.cpp` 的 `parse()`：

```cpp
// 关键点：TensorRT 10 用命名张量 + enqueueV3
ctx->setTensorAddress("images",  d_in);
ctx->setTensorAddress("output0", d_out);
ctx->enqueueV3(stream);
cudaMemcpyAsync(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);
cv::Mat output(21, 3549, CV_32F, h_out);   // [4+9+8, N]，与原有 postprocess 对齐
```

4. `tasks/auto_aim/yolo.cpp` 里加分支 `yolo_name == "yolov8_trt"`；CMake 加：

```cmake
target_link_libraries(auto_aim nvinfer nvinfer_plugin cudart)
target_include_directories(auto_aim PRIVATE /usr/include/aarch64-linux-gnu)
```

**预期**：yolov8-s @416 FP16 约 **4~7 ms**（25W），比 CPU 快一个数量级。

### P1　换小输入 / 小模型

- `yolov5`、`yolo11` 都是 **640×640**，`yolov8` 是 **416×416** → 像素少 2.4 倍，CPU/GPU 都直接受益
- 如果只在 2~5 m 打，可以训 320×320 的模型，再快 1.7 倍
- **注意**：`MultiThreadDetector` 目前**只支持 yolov5**（见 `mt_detector.hpp` 注释），用 yolov8 就只能走单线程版，这是个取舍

### P2　相机链路

- `MV_CC_SetFrameRate(150)` → 先试 **100~120**
- 更有效的是**相机端 ROI**：MVS 里设 `OffsetX/OffsetY/Width/Height`（比如只出 800×600），数据量直接降到 1/4，后处理也更快；代价是 FOV 变了，要重标定
- 150fps × 1440×1080 的 Bayer→BGR 大约吃掉单核的 20~40%，且完全串行在采集线程里 → 采集线程一旦跟不上，`camera.read()` 就是整个循环的节拍器

### P3　复用 InferRequest / 预分配（零风险，先做）

`yolov8.cpp:94`、`yolov5.cpp:90`、`yolo11.cpp` 都是**每帧** `create_infer_request()` 并新建一个 416×416 的 `cv::Mat`。在 ARM 上创建 infer request 的开销是毫秒级的：

```cpp
// hpp
ov::InferRequest infer_request_;
cv::Mat input_;

// ctor
infer_request_ = compiled_model_.create_infer_request();
input_ = cv::Mat(416, 416, CV_8UC3);

// detect()
input_.setTo(cv::Scalar(0,0,0));
cv::resize(bgr_img, input_(roi), {w, h});
ov::Tensor input_tensor(ov::element::u8, {1,416,416,3}, input_.data);
infer_request_.set_input_tensor(input_tensor);
infer_request_.infer();
```

### P4　关掉传统二次矫正

`yolov5.cpp:184` 的 `detector_.detect(*it, bgr_img)`（`use_traditional: true`）会对**每块装甲板**做阈值+形态学+轮廓精修，ARM 上很贵。先设 `false` 看召回是否够用；不够再考虑只对远距离目标开。

### P5　多线程 / 异步 + 丢帧策略

- `mt_standard` + `MultiThreadDetector` 已经是「采集线程 + 异步推理 + 主循环」结构，直接用它
- 但**队列深度 16 是隐患**：推理慢时队列会堆积，你在打 300ms 前的目标。改成深度 **1~2**，满了丢最旧帧
- `mt_detector.cpp:62` 的 `img.clone()` 可以去掉

### P6　编译选项

Release 已经带 `-O3`，可以再加：

```cmake
# Jetson (aarch64) 专用，GCC 11 支持
add_compile_options(-march=armv8.2-a+fp16+dotprod -flto)
```

`-ffast-math` 不建议加（影响 PnP/滤波数值稳定性）。

### P7　线程绑核

6 个 A78 核，建议：

```bash
taskset -c 0,1  ./build/mt_standard configs/xxx.yaml   # 采集+转换
# 或代码里 pthread_setaffinity_np：相机线程 0，推理 1-3，控制 4-5
```

顺手把蓝牙、avahi、tracker 等无关服务关掉。

### P8　规划器降频

`planner.hpp` 的 `DT=0.01, HALF_HORIZON=50`（总共 100 步），每帧要解 yaw/pitch **两次** MPC。A78 上单次可能 1~3 ms。

- 先测：给 `Planner::plan()` 加计时
- 超过 3 ms 就把 `HALF_HORIZON` 降到 40，或改成每 2 帧解一次（10ms 控制周期对 RM 足够）

### P9　模型量化

TRT **INT8**（需要 ~500 张校准图）能再快 1.5~2 倍，但**关键点精度会掉**，必须用录制的比赛视频对比 `parse()` 出来的 4 个角点误差再决定。

---

## 4. 优化前后预期（Orin Nano Super 8G @25W）

| 阶段 | 推理 | 端到端 | 备注 |
|---|---|---|---|
| 现状：OpenVINO CPU + yolov5 640 | 60~150 ms | 8~15 FPS | 基本不可用 |
| P1+P3+P4：yolov8 416 + 复用 request + 关传统 | 35~70 ms | 15~25 FPS | 勉强能看 |
| **P0：TensorRT FP16 + yolov8 416** | **4~7 ms** | **60~90 FPS** | 推荐上机配置 |
| P0 + P2 + P5 + P8 全开 | 4~7 ms | **90~120 FPS** | 接近 NUC 水平 |

对比参考：本机 x86（20 核）上 OpenVINO CPU 跑 yolov5-640 实测 **10~20 ms/帧**。

---

## 5. 常见坑

1. **`device: GPU` 直接崩** —— Jetson 上没有 Intel GPU 插件，只能 `CPU`
2. **`assets/*.xml` 转不了 ONNX** —— IR 不能反导，必须回到 `.pt`
3. **engine 换机器就不能用** —— 必须在目标板、同 TRT 版本上重新 `trtexec`
4. **`-j$(nproc)` 编译 OOM** —— 8G 内存用 `-j4`
5. **没装风扇就 25W** —— 三分钟降频，帧率断崖
6. **改了相机 ROI/分辨率却没重标定** —— PnP 全错，表现为「能识别但打不准」
7. **延迟参数没重调** —— 静止靶很准，一动就打偏，这是最典型的症状
8. **`libMvCameraControl.so` 依赖缺失** —— `ldd` 查 `not found`，不要以为是相机坏了
