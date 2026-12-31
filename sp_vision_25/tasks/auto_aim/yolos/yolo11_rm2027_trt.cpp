#ifdef SP_ENABLE_TENSORRT

#include "yolo11_rm2027_trt.hpp"

#include <fmt/chrono.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>
#include <utility>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
namespace
{
constexpr std::array<std::pair<int, int>, 8> kClassToColorNum = {{
  {0, 1},  // 0: B1 (blue, one, big)
  {0, 3},  // 1: B3 (blue, three, small)
  {0, 4},  // 2: B4 (blue, four, small)
  {0, 0},  // 3: B7 (blue, sentry, small)
  {1, 1},  // 4: R1 (red,  one, big)
  {1, 3},  // 5: R3 (red,  three, small)
  {1, 4},  // 6: R4 (red,  four, small)
  {1, 0},  // 7: R7 (red,  sentry, small)
}};

void check_cuda(cudaError_t err, const char * ctx)
{
  if (err != cudaSuccess) {
    throw std::runtime_error(
      fmt::format("[YOLO11RM2027TRT] CUDA error in {}: {}", ctx, cudaGetErrorString(err)));
  }
}
}  // namespace

void YOLO11RM2027TRT::TrtLogger::log(Severity severity, const char * msg) noexcept
{
  if (severity <= Severity::kWARNING) {
    tools::logger()->warn("[TensorRT] {}", msg);
  }
}

YOLO11RM2027TRT::YOLO11RM2027TRT(const std::string & config_path, bool debug) : debug_(debug)
{
  auto yaml = YAML::LoadFile(config_path);
  model_path_ = yaml["yolo11_rm2027_trt_model_path"].as<std::string>();
  if (yaml["min_confidence"]) score_threshold_ = yaml["min_confidence"].as<float>();
  if (yaml["side_min_confidence"]) side_score_threshold_ = yaml["side_min_confidence"].as<float>();
  side_score_threshold_ = std::min(side_score_threshold_, score_threshold_);
  if (yaml["nms_threshold"]) nms_threshold_ = yaml["nms_threshold"].as<float>();

  int x = 0, y = 0, width = 0, height = 0;
  if (yaml["roi"]) {
    x = yaml["roi"]["x"].as<int>();
    y = yaml["roi"]["y"].as<int>();
    width = yaml["roi"]["width"].as<int>();
    height = yaml["roi"]["height"].as<int>();
  }
  use_roi_ = yaml["use_roi"] ? yaml["use_roi"].as<bool>() : false;
  roi_ = cv::Rect(x, y, width, height);
  offset_ = cv::Point2f(static_cast<float>(x), static_cast<float>(y));

  std::ifstream file(model_path_, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    throw std::runtime_error("[YOLO11RM2027TRT] Failed to open TensorRT engine: " + model_path_);
  }
  const size_t size = static_cast<size_t>(file.tellg());
  file.seekg(0, std::ios::beg);
  std::vector<char> engine_data(size);
  if (!file.read(engine_data.data(), static_cast<std::streamsize>(size))) {
    throw std::runtime_error("[YOLO11RM2027TRT] Failed to read TensorRT engine: " + model_path_);
  }

  runtime_ = nvinfer1::createInferRuntime(logger_);
  if (!runtime_) throw std::runtime_error("[YOLO11RM2027TRT] createInferRuntime failed");

  engine_ = runtime_->deserializeCudaEngine(engine_data.data(), size);
  if (!engine_) throw std::runtime_error("[YOLO11RM2027TRT] deserializeCudaEngine failed");

  context_ = engine_->createExecutionContext();
  if (!context_) throw std::runtime_error("[YOLO11RM2027TRT] createExecutionContext failed");

  // Discover tensor names & output dimensions dynamically (TensorRT 10.x API)
  const int nb_io = engine_->getNbIOTensors();
  for (int i = 0; i < nb_io; ++i) {
    const char * name = engine_->getIOTensorName(i);
    auto mode = engine_->getTensorIOMode(name);
    auto dims = engine_->getTensorShape(name);
    if (mode == nvinfer1::TensorIOMode::kINPUT) {
      input_name_ = name;
    } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
      output_name_ = name;
      if (dims.nbDims == 3) {
        out_dim1_ = static_cast<int>(dims.d[1]);
        out_dim2_ = static_cast<int>(dims.d[2]);
      }
    }
  }

  input_bytes_ = static_cast<size_t>(1) * 3 * kInputH * kInputW * sizeof(float);
  output_bytes_ = static_cast<size_t>(1) * out_dim1_ * out_dim2_ * sizeof(float);

  check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
  check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&h_input_), input_bytes_, cudaHostAllocDefault), "cudaHostAlloc input");
  check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&h_output_), output_bytes_, cudaHostAllocDefault), "cudaHostAlloc output");
  check_cuda(cudaMalloc(&d_input_, input_bytes_), "cudaMalloc input");
  check_cuda(cudaMalloc(&d_output_, output_bytes_), "cudaMalloc output");

  if (!context_->setTensorAddress(input_name_.c_str(), d_input_) ||
      !context_->setTensorAddress(output_name_.c_str(), d_output_)) {
    throw std::runtime_error("[YOLO11RM2027TRT] setTensorAddress failed");
  }

  tools::logger()->info(
    "[YOLO11RM2027TRT] loaded {} ({} -> {} [1,{},{}], min_conf={:.2f})",
    model_path_, input_name_, output_name_, out_dim1_, out_dim2_, score_threshold_);
}

YOLO11RM2027TRT::~YOLO11RM2027TRT()
{
  if (d_input_) cudaFree(d_input_);
  if (d_output_) cudaFree(d_output_);
  if (h_input_) cudaFreeHost(h_input_);
  if (h_output_) cudaFreeHost(h_output_);
  if (stream_) cudaStreamDestroy(stream_);
  delete context_;
  delete engine_;
  delete runtime_;
}

std::list<Armor> YOLO11RM2027TRT::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    tools::logger()->warn("Empty img!, camera drop!");
    return {};
  }

  cv::Mat bgr_img;
  if (use_roi_) {
    if (roi_.width == -1) roi_.width = raw_img.cols;
    if (roi_.height == -1) roi_.height = raw_img.rows;
    bgr_img = raw_img(roi_);
  } else {
    bgr_img = raw_img;
  }

  const double scale = std::min(
    static_cast<double>(kInputH) / bgr_img.rows, static_cast<double>(kInputW) / bgr_img.cols);
  const int h = static_cast<int>(bgr_img.rows * scale);
  const int w = static_cast<int>(bgr_img.cols * scale);

  cv::Mat canvas(kInputH, kInputW, CV_8UC3, cv::Scalar(0, 0, 0));
  cv::resize(bgr_img, canvas(cv::Rect(0, 0, w, h)), {w, h});

  // Fast BGR NHWC uint8 -> RGB NCHW float32 [0, 1] directly into pinned host memory
  constexpr float kInv255 = 1.0f / 255.0f;
  constexpr int kPlane = kInputH * kInputW;
  float * dst_r = h_input_;
  float * dst_g = h_input_ + kPlane;
  float * dst_b = h_input_ + 2 * kPlane;

  for (int row = 0; row < kInputH; ++row) {
    const uint8_t * src = canvas.ptr<uint8_t>(row);
    const int base = row * kInputW;
    for (int col = 0; col < kInputW; ++col) {
      dst_b[base + col] = src[col * 3 + 0] * kInv255;
      dst_g[base + col] = src[col * 3 + 1] * kInv255;
      dst_r[base + col] = src[col * 3 + 2] * kInv255;
    }
  }

  check_cuda(cudaMemcpyAsync(d_input_, h_input_, input_bytes_, cudaMemcpyHostToDevice, stream_), "H2D");
  if (!context_->enqueueV3(stream_)) {
    tools::logger()->error("[YOLO11RM2027TRT] enqueueV3 failed");
    return {};
  }
  check_cuda(cudaMemcpyAsync(h_output_, d_output_, output_bytes_, cudaMemcpyDeviceToHost, stream_), "D2H");
  check_cuda(cudaStreamSynchronize(stream_), "streamSync");

  cv::Mat output(out_dim1_, out_dim2_, CV_32F, h_output_);
  return parse(scale, output, raw_img, frame_count);
}

std::list<Armor> YOLO11RM2027TRT::parse(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  cv::Mat transposed;
  cv::transpose(output, transposed);

  if (transposed.cols < kOutChannels) {
    tools::logger()->error(
      "[YOLO11RM2027TRT] unexpected output cols={}, expected >= {}", transposed.cols, kOutChannels);
    return {};
  }

  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  for (int r = 0; r < transposed.rows; ++r) {
    const float * row = transposed.ptr<float>(r);

    int best_cls = 0;
    float best_score = row[4];
    for (int c = 1; c < kClassNum; ++c) {
      if (row[4 + c] > best_score) {
        best_score = row[4 + c];
        best_cls = c;
      }
    }
    if (best_score < side_score_threshold_) continue;

    const float cx = row[0];
    const float cy = row[1];
    const float bw = row[2];
    const float bh = row[3];
    const int left = static_cast<int>((cx - 0.5f * bw) / scale);
    const int top = static_cast<int>((cy - 0.5f * bh) / scale);
    const int width = static_cast<int>(bw / scale);
    const int height = static_cast<int>(bh / scale);

    const float * kpt_ptr = row + 4 + kClassNum;
    std::array<cv::Point2f, 4> raw_kpts;
    for (int i = 0; i < kNumKpts; ++i) {
      raw_kpts[i] = cv::Point2f(
        static_cast<float>(kpt_ptr[i * kKptDims + 0] / scale),
        static_cast<float>(kpt_ptr[i * kKptDims + 1] / scale));
    }
    // Convert TL->BL->BR->TR to sp_vision Solver clockwise TL->TR->BR->BL
    std::vector<cv::Point2f> ordered_kpts = {raw_kpts[0], raw_kpts[3], raw_kpts[2], raw_kpts[1]};

    ids.emplace_back(best_cls);
    confidences.emplace_back(best_score);
    boxes.emplace_back(left, top, width, height);
    armors_key_points.emplace_back(std::move(ordered_kpts));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, side_score_threshold_, nms_threshold_, indices);

  std::vector<int> primary_indices;
  for (const auto & i : indices) {
    if (confidences[i] >= score_threshold_) primary_indices.push_back(i);
  }

  auto make_priority = [](int num_id) -> ArmorPriority {
    if (num_id == 1) return ArmorPriority::first;
    if (num_id == 3 || num_id == 4) return ArmorPriority::second;
    return ArmorPriority::third;
  };

  std::list<Armor> armors;
  auto push_armor = [&](int idx, int color_id, int num_id) {
    if (use_roi_) {
      armors.emplace_back(color_id, num_id, confidences[idx], boxes[idx], armors_key_points[idx], offset_);
    } else {
      armors.emplace_back(color_id, num_id, confidences[idx], boxes[idx], armors_key_points[idx]);
    }
    armors.back().class_id = ids[idx];
    armors.back().priority = make_priority(num_id);
    armors.back().center_norm = get_center_norm(bgr_img, armors.back().center);
  };

  for (const auto & i : primary_indices) {
    auto [color_id, num_id] = kClassToColorNum[ids[i]];
    push_armor(i, color_id, num_id);
  }

  for (const auto & i : indices) {
    if (confidences[i] >= score_threshold_) continue;
    auto [c_color, c_num] = kClassToColorNum[ids[i]];
    const auto & b = boxes[i];
    const float cx = b.x + 0.5f * b.width;
    const float cy = b.y + 0.5f * b.height;
    const float bh = static_cast<float>(std::max(b.height, 1));

    for (const auto & pi : primary_indices) {
      auto [p_color, p_num] = kClassToColorNum[ids[pi]];
      if (p_color != c_color) continue;
      const auto & pb = boxes[pi];
      const float pcx = pb.x + 0.5f * pb.width;
      const float pcy = pb.y + 0.5f * pb.height;
      const float ph = static_cast<float>(std::max(pb.height, 1));
      const float dx = std::abs(cx - pcx);
      const float dy = std::abs(cy - pcy);
      if (bh >= 0.55f * ph && bh <= 1.40f * ph && dy <= 0.70f * ph && dx >= 0.45f * ph && dx <= 4.2f * ph) {
        push_armor(i, p_color, p_num);
        break;
      }
    }
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);

  return armors;
}

cv::Point2f YOLO11RM2027TRT::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  return {center.x / static_cast<float>(bgr_img.cols), center.y / static_cast<float>(bgr_img.rows)};
}

void YOLO11RM2027TRT::draw_detections(
  const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const
{
  auto detection = img.clone();
  tools::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {} {} {}", armor.confidence, COLORS[armor.color], ARMOR_NAMES[armor.name],
      ARMOR_TYPES[armor.type]);
    tools::draw_points(detection, armor.points, {0, 255, 0});
    tools::draw_text(detection, info, armor.center, {0, 255, 0});
  }
  cv::resize(detection, detection, {}, 0.5, 0.5);
  cv::imshow("detection", detection);
}

std::list<Armor> YOLO11RM2027TRT::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return parse(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim

#endif  // SP_ENABLE_TENSORRT
