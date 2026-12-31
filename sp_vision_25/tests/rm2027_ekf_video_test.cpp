#include <fmt/core.h>

#include <chrono>
#include <cmath>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/img_tools.hpp"

int main(int argc, char * argv[])
{
  std::string config_path = (argc > 1) ? argv[1] : "configs/rm2027_demo_ekf.yaml";
  std::string video_path = (argc > 2) ? argv[2] : "/data/rm2027_armor_pipeline/_test_b7_3m.mp4";
  std::string out_path = (argc > 3) ? argv[3] : "/data/rm2027_armor_pipeline/_ekf_raw.mp4";
  int max_frames = (argc > 4) ? std::stoi(argv[4]) : 450;

  cv::VideoCapture cap(video_path);
  if (!cap.isOpened()) {
    fmt::print(stderr, "Failed to open video: {}\n", video_path);
    return 1;
  }

  double src_fps = cap.get(cv::CAP_PROP_FPS);
  if (src_fps <= 1.0) src_fps = 60.0;
  int stride = std::max(1, static_cast<int>(std::round(src_fps / 30.0)));
  double out_fps = src_fps / stride;
  const int out_w = 1280, out_h = 720;

  cv::VideoWriter writer(
    out_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), out_fps, cv::Size(out_w, out_h));

  auto_aim::YOLO yolo(config_path, false);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Aimer aimer(config_path);

  auto t0 = std::chrono::steady_clock::now();
  int raw_idx = 0, out_idx = 0;
  int dual_frames = 0, tracking_frames = 0, pred_valid_frames = 0;

  while (out_idx < max_frames) {
    if (raw_idx % stride != 0) {
      if (!cap.grab()) break;
      raw_idx++;
      continue;
    }
    cv::Mat frame_raw;
    if (!cap.read(frame_raw) || frame_raw.empty()) break;

    cv::Mat img;
    cv::resize(frame_raw, img, cv::Size(out_w, out_h), 0, 0, cv::INTER_AREA);

    // Static tripod world frame (identity quaternion)
    solver.set_R_gimbal2world(Eigen::Quaterniond::Identity());
    auto ts = t0 + std::chrono::microseconds(static_cast<int64_t>(out_idx * (1e6 / out_fps)));

    auto t_inf0 = std::chrono::steady_clock::now();
    auto armors = yolo.detect(img, out_idx);
    int n_dets = static_cast<int>(armors.size());
    if (n_dets >= 2) dual_frames++;

    // Keep copy of raw detections for drawing (tracker mutates/filters armors)
    auto raw_armors = armors;
    auto targets = tracker.track(armors, ts);
    auto cmd = aimer.aim(targets, ts, 25.0, false);
    auto t_inf1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count();

    if (tracker.state() == "tracking") tracking_frames++;

    // 1. Draw raw YOLO11 P1+P2 detections (Green = Digit-verified front plate, Orange = 3D-bound oblique side plate)
    for (const auto & a : raw_armors) {
      std::vector<cv::Point> poly;
      for (const auto & p : a.points) poly.emplace_back(cvRound(p.x), cvRound(p.y));
      const bool is_side = (a.name == auto_aim::ArmorName::not_armor);
      const cv::Scalar col = is_side ? cv::Scalar(0, 195, 255) : cv::Scalar(0, 255, 0);
      cv::polylines(img, poly, true, col, 2, cv::LINE_AA);
      for (const auto & p : poly) cv::circle(img, p, 3, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
      auto lbl = is_side
                   ? fmt::format("SIDE-3D {:.2f}", a.confidence)
                   : fmt::format("{} {:.2f}", auto_aim::ARMOR_NAMES[a.name], a.confidence);
      cv::putText(
        img, lbl, cv::Point(poly[0].x, std::max(20, poly[0].y - 6)), cv::FONT_HERSHEY_SIMPLEX,
        0.55, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
      cv::putText(
        img, lbl, cv::Point(poly[0].x, std::max(20, poly[0].y - 6)), cv::FONT_HERSHEY_SIMPLEX,
        0.55, col, 1, cv::LINE_AA);
    }

    // 2. Draw Whole-Robot 11-State EKF 4-Armor Reprojection (Cyan) + Future Prediction (Red/Yellow)
    std::string ekf_hud = fmt::format("State: {} | Dets: {} | {:.1f}ms", tracker.state(), n_dets, ms);
    if (!targets.empty()) {
      auto target = targets.front();
      Eigen::VectorXd x = target.ekf_x();
      // State vector: [xc, vx, yc, vy, z, vz, yaw, v_yaw, r1, l(r2-r1), h(z2-z1)]
      const double r1 = x[8];
      const double r2 = x[8] + x[9];
      ekf_hud = fmt::format(
        "State: {} | Dets: {} | r1={:.2f}m r2={:.2f}m | v_yaw={:+.2f} rad/s | {:.1f}ms",
        tracker.state(), n_dets, r1, r2, x[7], ms);

      // Reproject chassis center
      auto c_pts = solver.world2pixel({cv::Point3f(x[0], x[2], x[4])});
      if (!c_pts.empty()) {
        cv::drawMarker(img, c_pts[0], cv::Scalar(0, 255, 255), cv::MARKER_CROSS, 14, 2, cv::LINE_AA);
      }

      // Reproject ALL 4 modeled armors (front + sides + hidden back!)
      for (const auto & xyza : target.armor_xyza_list()) {
        auto proj = solver.reproject_armor(xyza.head(3), xyza[3], target.armor_type, target.name);
        std::vector<cv::Point> poly;
        for (const auto & p : proj) poly.emplace_back(cvRound(p.x), cvRound(p.y));
        cv::polylines(img, poly, true, cv::Scalar(255, 220, 0), 1, cv::LINE_AA);
      }

      // Future lead prediction: 150ms ahead trajectory preview (Yellow dots) + Aimer target (Red quad)
      auto future_t = target;
      for (int step = 1; step <= 4; ++step) {
        future_t.predict(0.04);  // +40ms, +80ms, +120ms, +160ms
        auto flist = future_t.armor_xyza_list();
        if (!flist.empty()) {
          // Pick closest-facing armor in future
          auto best_it = std::min_element(
            flist.begin(), flist.end(),
            [](const Eigen::Vector4d & a, const Eigen::Vector4d & b) { return a.head(3).norm() < b.head(3).norm(); });
          auto fcenter = solver.world2pixel({cv::Point3f((*best_it)[0], (*best_it)[1], (*best_it)[2])});
          if (!fcenter.empty()) {
            cv::circle(img, fcenter[0], 3 + step, cv::Scalar(0, 180, 255), -1, cv::LINE_AA);
          }
        }
      }

      if (aimer.debug_aim_point.valid) {
        pred_valid_frames++;
        const auto & aim_xyza = aimer.debug_aim_point.xyza;
        auto aim_proj =
          solver.reproject_armor(aim_xyza.head(3), aim_xyza[3], target.armor_type, target.name);
        std::vector<cv::Point> poly;
        for (const auto & p : aim_proj) poly.emplace_back(cvRound(p.x), cvRound(p.y));
        cv::polylines(img, poly, true, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        cv::Point2f ac(0, 0);
        for (const auto & p : aim_proj) ac += p;
        ac *= 0.25f;
        cv::circle(img, ac, 6, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        cv::putText(
          img, "AIM PRED", cv::Point(cvRound(ac.x) - 36, cvRound(ac.y) + 34),
          cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
        cv::putText(
          img, "AIM PRED", cv::Point(cvRound(ac.x) - 36, cvRound(ac.y) + 34),
          cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(60, 80, 255), 2, cv::LINE_AA);
      }
    }

    // Top telemetry banner
    cv::rectangle(img, cv::Rect(10, 10, 1020, 68), cv::Scalar(20, 24, 30), -1);
    cv::putText(
      img, "RM2027 P1+P2 Decoupled 2-Cls + DigitCNN + 3D Assoc & Aspect-Adaptive EKF",
      cv::Point(20, 34), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    cv::putText(
      img, ekf_hud, cv::Point(20, 64), cv::FONT_HERSHEY_SIMPLEX, 0.60,
      (n_dets >= 2) ? cv::Scalar(80, 255, 120) : cv::Scalar(200, 220, 240), 2, cv::LINE_AA);

    // Legend bottom-left
    cv::rectangle(img, cv::Rect(10, out_h - 40, 880, 30), cv::Scalar(20, 24, 30), -1);
    cv::putText(
      img, "GREEN: Front+DigitCNN | ORANGE: Oblique Side(3D-Bound) | CYAN: 4-Armor EKF | RED: Aim Pred",
      cv::Point(20, out_h - 19), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(235, 235, 235), 1, cv::LINE_AA);

    writer.write(img);
    out_idx++;
    raw_idx++;
  }

  cap.release();
  writer.release();
  fmt::print(
    "\n=== RM2027 Whole-Robot EKF Prediction Summary ===\n"
    "Frames: {} | Dual-Armor Frames: {} ({:.1f}%) | EKF Tracking: {} ({:.1f}%) | Valid Aim Pred: {} ({:.1f}%)\n",
    out_idx, dual_frames, 100.0 * dual_frames / std::max(out_idx, 1), tracking_frames,
    100.0 * tracking_frames / std::max(out_idx, 1), pred_valid_frames,
    100.0 * pred_valid_frames / std::max(out_idx, 1));
  return 0;
}
