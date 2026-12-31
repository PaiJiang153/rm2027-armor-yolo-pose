#include "yolo11_rm2027.hpp"

#include <fmt/chrono.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <utility>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
namespace
{
// Mapping for 8 RMU 2027 classes:
//   0:B1, 1:B3, 2:B4, 3:B7, 4:R1, 5:R3, 6:R4, 7:R7
// Represented as {color_id (0=blue, 1=red), num_id (0=sentry, 1=one(big), 3=three, 4=four)}
// matching Armor(color_id, num_id, ...) constructor in armor.cpp.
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
}  // namespace

YOLO11RM2027::YOLO11RM2027(const std::string & config_path, bool debug) : debug_(debug)
{
  auto yaml = YAML::LoadFile(config_path);

  model_path_ = yaml["yolo11_rm2027_model_path"].as<std::string>();
  device_ = yaml["device"].as<std::string>();
  if (yaml["min_confidence"]) {
    min_confidence_ = yaml["min_confidence"].as<double>();
    score_threshold_ = static_cast<float>(min_confidence_);
  }
  if (yaml["side_min_confidence"]) {
    side_score_threshold_ = yaml["side_min_confidence"].as<float>();
  }
  side_score_threshold_ = std::min(side_score_threshold_, score_threshold_);
  if (yaml["nms_threshold"]) {
    nms_threshold_ = yaml["nms_threshold"].as<float>();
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

  save_path_ = "imgs";
  std::filesystem::create_directory(save_path_);

  auto model = core_.read_model(model_path_);
  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();

  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, 640, 640, 3})
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);

  input.model().set_layout("NCHW");

  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    .scale(255.0);

  model = ppp.build();
  compiled_model_ = core_.compile_model(
    model, device_, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));

  tools::logger()->info(
    "[YOLO11RM2027] loaded {} on {} (min_conf={:.2f})", model_path_, device_, score_threshold_);
}

std::list<Armor> YOLO11RM2027::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    tools::logger()->warn("Empty img!, camera drop!");
    return std::list<Armor>();
  }

  cv::Mat bgr_img;
  tmp_img_ = raw_img;
  if (use_roi_) {
    if (roi_.width == -1) roi_.width = raw_img.cols;
    if (roi_.height == -1) roi_.height = raw_img.rows;
    bgr_img = raw_img(roi_);
  } else {
    bgr_img = raw_img;
  }

  auto x_scale = static_cast<double>(640) / bgr_img.rows;
  auto y_scale = static_cast<double>(640) / bgr_img.cols;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(bgr_img.rows * scale);
  auto w = static_cast<int>(bgr_img.cols * scale);

  auto input = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(bgr_img, input(roi), {w, h});
  ov::Tensor input_tensor(ov::element::u8, {1, 640, 640, 3}, input.data);

  auto infer_request = compiled_model_.create_infer_request();
  infer_request.set_input_tensor(input_tensor);
  infer_request.infer();

  auto output_tensor = infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  cv::Mat output(
    static_cast<int>(output_shape[1]), static_cast<int>(output_shape[2]), CV_32F,
    output_tensor.data());

  return parse(scale, output, raw_img, frame_count);
}

std::list<Armor> YOLO11RM2027::parse(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  // Expected Ultralytics YOLO11-pose output before transpose: [24, 8400]
  // After transpose: each row is [cx, cy, w, h, 8 class probs, 4 * (x, y, vis)]
  cv::Mat transposed;
  cv::transpose(output, transposed);

  const int expected_cols = 4 + kClassNum + kNumKpts * kKptDims;
  if (transposed.cols < expected_cols) {
    tools::logger()->error(
      "[YOLO11RM2027] unexpected output cols={}, expected >= {}", transposed.cols, expected_cols);
    return {};
  }

  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  for (int r = 0; r < transposed.rows; r++) {
    const float * row = transposed.ptr<float>(r);

    int best_cls = 0;
    float best_score = row[4];
    for (int c = 1; c < kClassNum; c++) {
      if (row[4 + c] > best_score) {
        best_score = row[4 + c];
        best_cls = c;
      }
    }
    if (best_score < side_score_threshold_) continue;

    float cx = row[0];
    float cy = row[1];
    float bw = row[2];
    float bh = row[3];
    int left = static_cast<int>((cx - 0.5f * bw) / scale);
    int top = static_cast<int>((cy - 0.5f * bh) / scale);
    int width = static_cast<int>(bw / scale);
    int height = static_cast<int>(bh / scale);

    // Trained keypoint order: 0:TL -> 1:BL -> 2:BR -> 3:TR
    // Convert to sp_vision Solver clockwise order: 0:TL -> 1:TR -> 2:BR -> 3:BL
    const float * kpt_ptr = row + 4 + kClassNum;
    std::array<cv::Point2f, 4> raw_kpts;
    for (int i = 0; i < kNumKpts; i++) {
      raw_kpts[i] = cv::Point2f(
        static_cast<float>(kpt_ptr[i * kKptDims + 0] / scale),
        static_cast<float>(kpt_ptr[i * kKptDims + 1] / scale));
    }
    std::vector<cv::Point2f> ordered_kpts = {raw_kpts[0], raw_kpts[3], raw_kpts[2], raw_kpts[1]};

    ids.emplace_back(best_cls);
    confidences.emplace_back(best_score);
    boxes.emplace_back(left, top, width, height);
    armors_key_points.emplace_back(std::move(ordered_kpts));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, side_score_threshold_, nms_threshold_, indices);

  // Dual-threshold + same-chassis side-armor class inheritance for whole-robot EKF:
  // 1) Accept all primary detections with conf >= score_threshold_
  // 2) Recover lower-conf (side_score_threshold_ <= conf < score_threshold_) same-color
  //    oblique side armors inside a primary armor's chassis neighborhood, inheriting
  //    the primary's robot number when extreme yaw obscures the digit.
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
      armors.emplace_back(
        color_id, num_id, confidences[idx], boxes[idx], armors_key_points[idx], offset_);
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
        // Inherit primary robot's number so Tracker feeds BOTH armors into the same whole-robot EKF
        push_armor(i, p_color, p_num);
        break;
      }
    }
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);

  return armors;
}

cv::Point2f YOLO11RM2027::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  auto h = static_cast<float>(bgr_img.rows);
  auto w = static_cast<float>(bgr_img.cols);
  return {center.x / w, center.y / h};
}

void YOLO11RM2027::draw_detections(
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

  if (use_roi_) {
    cv::Scalar green(0, 255, 0);
    cv::rectangle(detection, roi_, green, 2);
  }
  cv::resize(detection, detection, {}, 0.5, 0.5);
  cv::imshow("detection", detection);
}

std::list<Armor> YOLO11RM2027::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return parse(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim
