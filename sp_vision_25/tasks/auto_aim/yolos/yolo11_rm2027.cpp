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
// Legacy 8-class mapping: 0:B1, 1:B3, 2:B4, 3:B7, 4:R1, 5:R3, 6:R4, 7:R7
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
  if (yaml["nms_threshold"]) nms_threshold_ = yaml["nms_threshold"].as<float>();
  if (yaml["digit_min_aspect"]) digit_min_aspect_ = yaml["digit_min_aspect"].as<float>();
  if (yaml["digit_min_confidence"]) digit_min_confidence_ = yaml["digit_min_confidence"].as<float>();

  if (yaml["digit_cls_model_path"]) {
    auto dpath = yaml["digit_cls_model_path"].as<std::string>();
    if (digit_cls_.load(dpath)) {
      tools::logger()->info("[YOLO11RM2027] loaded decoupled digit classifier: {}", dpath);
    } else {
      tools::logger()->warn("[YOLO11RM2027] failed to load digit classifier: {}", dpath);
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
  // Auto-detect decoupled 2-class mode (cols=18: 4+2+12) vs legacy 8-class mode (cols=24: 4+8+12)
  cv::Mat transposed;
  cv::transpose(output, transposed);

  const int class_num = transposed.cols - 4 - kNumKpts * kKptDims;
  if (class_num != 2 && class_num != 8) {
    tools::logger()->error(
      "[YOLO11RM2027] unexpected output cols={}, inferred class_num={}", transposed.cols, class_num);
    return {};
  }

  const bool is_decoupled_2cls = (class_num == 2);
  const float cand_thresh = is_decoupled_2cls ? score_threshold_ : side_score_threshold_;

  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::array<cv::Point2f, 4>> raw_kpts_list;
  std::vector<std::vector<cv::Point2f>> cw_kpts_list;

  for (int r = 0; r < transposed.rows; r++) {
    const float * row = transposed.ptr<float>(r);

    int best_cls = 0;
    float best_score = row[4];
    for (int c = 1; c < class_num; c++) {
      if (row[4 + c] > best_score) {
        best_score = row[4 + c];
        best_cls = c;
      }
    }
    if (best_score < cand_thresh) continue;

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
    const float * kpt_ptr = row + 4 + class_num;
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
    raw_kpts_list.emplace_back(raw_kpts);
    cw_kpts_list.emplace_back(std::move(ordered_kpts));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, cand_thresh, nms_threshold_, indices);

  std::list<Armor> armors;

  if (is_decoupled_2cls) {
    // === P1 Decoupled Mode: 2-class (Blue/Red) + 32x32 Digit CNN on front plates ===
    // Narrow extreme-yaw side plates (aspect < digit_min_aspect_) intentionally keep
    // name = ArmorName::not_armor so Tracker's P2 3D physical-space association binds them
    // to the exact tracked robot without 2D cross-robot guessing!
    for (const auto & i : indices) {
      const int color_id = ids[i];  // 0=blue, 1=red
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
        if (digit_prob >= digit_min_confidence_) {
          num_id = pred_num;
        }
      }

      if (num_id >= 0) {
        if (use_roi_) {
          armors.emplace_back(color_id, num_id, confidences[i], boxes[i], cw_kpts_list[i], offset_);
        } else {
          armors.emplace_back(color_id, num_id, confidences[i], boxes[i], cw_kpts_list[i]);
        }
        armors.back().priority = make_priority(num_id);
      } else {
        // Unclassified narrow side plate: keep exact color + 4 corners, mark name=not_armor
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
    // === Legacy 8-class Mode (backward compatible) ===
    std::vector<int> primary_indices;
    for (const auto & i : indices) {
      if (confidences[i] >= score_threshold_) primary_indices.push_back(i);
    }
    auto push_armor = [&](int idx, int color_id, int num_id) {
      if (use_roi_) {
        armors.emplace_back(color_id, num_id, confidences[idx], boxes[idx], cw_kpts_list[idx], offset_);
      } else {
        armors.emplace_back(color_id, num_id, confidences[idx], boxes[idx], cw_kpts_list[idx]);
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
      if (use_roi_) {
        armors.emplace_back(c_color, 0, confidences[i], boxes[i], cw_kpts_list[i], offset_);
      } else {
        armors.emplace_back(c_color, 0, confidences[i], boxes[i], cw_kpts_list[i]);
      }
      armors.back().name = ArmorName::not_armor;
      armors.back().priority = ArmorPriority::fifth;
      armors.back().class_id = ids[i];
      armors.back().center_norm = get_center_norm(bgr_img, armors.back().center);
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
