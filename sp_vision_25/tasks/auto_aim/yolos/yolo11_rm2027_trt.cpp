#ifdef SP_ENABLE_TENSORRT

#include "yolo11_rm2027_trt.hpp"

#include <fmt/chrono.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cstring>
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
  {0, 1}, {0, 3}, {0, 4}, {0, 0},
  {1, 1}, {1, 3}, {1, 4}, {1, 0},
}};

ArmorPriority make_priority(int num_id)
{
  if (num_id == 1) return ArmorPriority::first;
  if (num_id == 3 || num_id == 4) return ArmorPriority::second;
  return ArmorPriority::third;
}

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
  if (yaml["digit_min_aspect"]) digit_min_aspect_ = yaml["digit_min_aspect"].as<float>();
  if (yaml["digit_min_confidence"]) digit_min_confidence_ = yaml["digit_min_confidence"].as<float>();

  if (yaml["digit_cls_model_path"]) {
    auto dpath = yaml["digit_cls_model_path"].as<std::string>();
    if (digit_cls_.load(dpath)) {
      tools::logger()->info("[YOLO11RM2027TRT] loaded decoupled digit classifier: {}", dpath);
    }
  }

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

  // SIMD/NEON-vectorized BGR->RGB NCHW float32 [0,1] via OpenCV blobFromImage (replaces slow scalar loop)
  cv::Mat blob = cv::dnn::blobFromImage(
    canvas, 1.0 / 255.0, cv::Size(kInputW, kInputH), cv::Scalar(), /*swapRB=*/true, /*crop=*/false,
    CV_32F);
  std::memcpy(h_input_, blob.ptr<float>(0), input_bytes_);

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

  const int class_num = transposed.cols - 4 - kNumKpts * kKptDims;
  if (class_num != 2 && class_num != 8) {
    tools::logger()->error(
      "[YOLO11RM2027TRT] unexpected output cols={}, inferred class_num={}", transposed.cols, class_num);
    return {};
  }

  const bool is_decoupled_2cls = (class_num == 2);
  const float cand_thresh = is_decoupled_2cls ? score_threshold_ : side_score_threshold_;

  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::array<cv::Point2f, 4>> raw_kpts_list;
  std::vector<std::vector<cv::Point2f>> cw_kpts_list;

  for (int r = 0; r < transposed.rows; ++r) {
    const float * row = transposed.ptr<float>(r);

    int best_cls = 0;
    float best_score = row[4];
    for (int c = 1; c < class_num; ++c) {
      if (row[4 + c] > best_score) {
        best_score = row[4 + c];
        best_cls = c;
      }
    }
    if (best_score < cand_thresh) continue;

    const float cx = row[0];
    const float cy = row[1];
    const float bw = row[2];
    const float bh = row[3];
    const int left = static_cast<int>((cx - 0.5f * bw) / scale);
    const int top = static_cast<int>((cy - 0.5f * bh) / scale);
    const int width = static_cast<int>(bw / scale);
    const int height = static_cast<int>(bh / scale);

    const float * kpt_ptr = row + 4 + class_num;
    std::array<cv::Point2f, 4> raw_kpts;
    for (int i = 0; i < kNumKpts; ++i) {
      raw_kpts[i] = cv::Point2f(
        static_cast<float>(kpt_ptr[i * kKptDims + 0] / scale),
        static_cast<float>(kpt_ptr[i * kKptDims + 1] / scale));
    }
    std::vector<cv::Point2f> ordered_kpts = {raw_kpts[0], raw_kpts[3], raw_kpts[2], raw_kpts[1]};

    ids.emplace_back(best_cls);
    confidences.emplace_back(best_score);
    boxes.emplace_back(left, top, width, height);
    raw_kpts_list.emplace_back(raw_kpts);
    cw_kpts_list.emplace_back(std::move(ordered_kpts));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, cand_thresh, nms_threshold_, indices);

  std::list<Armor> armors;
  if (is_decoupled_2cls) {
    for (const auto & i : indices) {
      const int color_id = ids[i];
      const auto & rk = raw_kpts_list[i];
      const float w_px = 0.5f * (cv::norm(rk[3] - rk[0]) + cv::norm(rk[2] - rk[1]));
      const float h_px = 0.5f * (cv::norm(rk[1] - rk[0]) + cv::norm(rk[2] - rk[3]));
      const float aspect = w_px / std::max(h_px, 1.0f);

      int num_id = -1;
      if (aspect >= digit_min_aspect_ && digit_cls_.is_loaded()) {
        std::array<cv::Point2f, 4> crop_pts = rk;
        if (use_roi_) {
          for (auto & p : crop_pts) p += offset_;
        }
        auto [pred_num, digit_prob] = digit_cls_.classify(bgr_img, crop_pts);
        if (digit_prob >= digit_min_confidence_) num_id = pred_num;
      }

      if (num_id >= 0) {
        if (use_roi_) {
          armors.emplace_back(color_id, num_id, confidences[i], boxes[i], cw_kpts_list[i], offset_);
        } else {
          armors.emplace_back(color_id, num_id, confidences[i], boxes[i], cw_kpts_list[i]);
        }
        armors.back().priority = make_priority(num_id);
      } else {
        if (use_roi_) {
          armors.emplace_back(color_id, 0, confidences[i], boxes[i], cw_kpts_list[i], offset_);
        } else {
          armors.emplace_back(color_id, 0, confidences[i], boxes[i], cw_kpts_list[i]);
        }
        armors.back().name = ArmorName::not_armor;
        armors.back().priority = ArmorPriority::fifth;
      }
      armors.back().class_id = color_id;
      armors.back().center_norm = get_center_norm(bgr_img, armors.back().center);
    }
  } else {
    for (const auto & i : indices) {
      auto [c_color, c_num] = kClassToColorNum[ids[i]];
      if (confidences[i] >= score_threshold_) {
        if (use_roi_) {
          armors.emplace_back(c_color, c_num, confidences[i], boxes[i], cw_kpts_list[i], offset_);
        } else {
          armors.emplace_back(c_color, c_num, confidences[i], boxes[i], cw_kpts_list[i]);
        }
        armors.back().priority = make_priority(c_num);
      } else {
        if (use_roi_) {
          armors.emplace_back(c_color, 0, confidences[i], boxes[i], cw_kpts_list[i], offset_);
        } else {
          armors.emplace_back(c_color, 0, confidences[i], boxes[i], cw_kpts_list[i]);
        }
        armors.back().name = ArmorName::not_armor;
        armors.back().priority = ArmorPriority::fifth;
      }
      armors.back().class_id = ids[i];
      armors.back().center_norm = get_center_norm(bgr_img, armors.back().center);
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
