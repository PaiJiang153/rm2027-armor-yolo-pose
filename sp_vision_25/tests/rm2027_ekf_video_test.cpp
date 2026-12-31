#include <fmt/core.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <cmath>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"

int main(int argc, char * argv[]) try
{
  std::string config_path = (argc > 1) ? argv[1] : "configs/rm2027_demo_ekf.yaml";
  std::string video_path = (argc > 2) ? argv[2] : "/data/rm2027_armor_pipeline/_test_b7_3m.mp4";
  std::string out_path = (argc > 3) ? argv[3] : "/data/rm2027_armor_pipeline/_ekf_raw.mp4";
  int max_frames = (argc > 4) ? std::stoi(argv[4]) : 450;
  if (max_frames <= 0) {
    fmt::print(stderr, "Frame limit must be positive.\n");
    return 1;
  }
  if (std::filesystem::exists(out_path) && std::filesystem::equivalent(video_path, out_path)) {
    fmt::print(stderr, "Input and output videos must be different.\n");
    return 1;
  }

  cv::VideoCapture cap(video_path);
  if (!cap.isOpened()) {
    fmt::print(stderr, "Failed to open video: {}\n", video_path);
    return 1;
  }

  double src_fps = cap.get(cv::CAP_PROP_FPS);
  if (!std::isfinite(src_fps) || src_fps <= 1.0) src_fps = 60.0;
  int stride = std::max(1, static_cast<int>(std::round(src_fps / 30.0)));
  double out_fps = src_fps / stride;
  const int out_w = 1280, out_h = 720;

  auto_aim::YOLO yolo(config_path, false);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Aimer aimer(config_path);

  cv::VideoWriter writer(
    out_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), out_fps, cv::Size(out_w, out_h));
  if (!writer.isOpened()) {
    fmt::print(stderr, "Failed to open output video: {}\n", out_path);
    return 1;
  }

  auto t0 = std::chrono::steady_clock::now();
  int raw_idx = 0, out_idx = 0;
  int multi_detection_frames = 0, tracking_frames = 0, prediction_frames = 0;
  int unclassified_total = 0, associated_total = 0, association_frames = 0;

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
    if (n_dets >= 2) multi_detection_frames++;

    // Keep copy of raw detections for drawing (tracker mutates/filters armors)
    const auto raw_armors = armors;
    auto targets = tracker.track(armors, ts);
    auto cmd = aimer.aim(targets, ts, 25.0, false);
    auto t_inf1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count();

    if (tracker.state() == "tracking") tracking_frames++;

    // Tracker sorts and filters the list, but keeps the original points, score and color.
    // Only successful 3D updates change an unclassified detection's name. If the track
    // was discarded at the end of the frame, no association is displayed or counted.
    int unclassified = 0, associated = 0;
    for (const auto & a : raw_armors) {
      const bool unknown = a.name == auto_aim::ArmorName::not_armor;
      const bool linked = unknown && !targets.empty() &&
        std::any_of(armors.begin(), armors.end(), [&](const auto_aim::Armor & tracked) {
          return tracked.name == targets.front().name && tracked.color == a.color &&
                 tracked.confidence == a.confidence && tracked.points == a.points;
        });
      if (unknown) ++unclassified;
      if (linked) ++associated;

      std::vector<cv::Point> poly;
      for (const auto & p : a.points) poly.emplace_back(cvRound(p.x), cvRound(p.y));
      if (poly.empty()) continue;
      const cv::Scalar col = !unknown ? cv::Scalar(0, 255, 0)
                                      : linked ? cv::Scalar(0, 195, 255) : cv::Scalar(190, 190, 190);
      cv::polylines(img, poly, true, col, 2, cv::LINE_AA);
      for (const auto & p : poly) cv::circle(img, p, 3, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
      const auto label = unknown ? (linked ? "3D-LINKED" : "UNASSIGNED")
                                 : auto_aim::ARMOR_NAMES[a.name];
      const auto lbl = fmt::format("{} {:.2f}", label, a.confidence);
      cv::putText(
        img, lbl, cv::Point(poly[0].x, std::max(20, poly[0].y - 6)), cv::FONT_HERSHEY_SIMPLEX,
        0.55, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
      cv::putText(
        img, lbl, cv::Point(poly[0].x, std::max(20, poly[0].y - 6)), cv::FONT_HERSHEY_SIMPLEX,
        0.55, col, 1, cv::LINE_AA);
    }

    unclassified_total += unclassified;
    associated_total += associated;
    if (associated > 0) ++association_frames;

    // Per-frame counts concern observed detections, not ground-truth plate identities.
    std::string ekf_hud = fmt::format(
      "State: {} | Raw: {} | Linked: {}/{} unknown | {:.1f}ms",
      tracker.state(), n_dets, associated, unclassified, ms);
    if (!targets.empty()) {
      auto target = targets.front();
      Eigen::VectorXd x = target.ekf_x();
      // State vector: [xc, vx, yc, vy, z, vz, yaw, v_yaw, r1, l(r2-r1), h(z2-z1)]
      const double r1 = target.radius();
      const double r2 = r1 + x[9];
      ekf_hud += fmt::format(
        " | r1={:.2f}m r2={:.2f}m | yaw rate={:+.2f} rad/s", r1, r2, target.angular_velocity());

      // Reproject chassis center
      auto c_pts = solver.world2pixel({cv::Point3f(x[0], x[2], x[4])});
      if (!c_pts.empty()) {
        cv::drawMarker(img, c_pts[0], cv::Scalar(0, 255, 255), cv::MARKER_CROSS, 14, 2, cv::LINE_AA);
      }

      // Reproject all modeled plates, including those outside the visible side.
      for (const auto & xyza : target.armor_xyza_list()) {
        auto proj = solver.reproject_armor(xyza.head(3), xyza[3], target.armor_type, target.name);
        std::vector<cv::Point> poly;
        for (const auto & p : proj) poly.emplace_back(cvRound(p.x), cvRound(p.y));
        cv::polylines(img, poly, true, cv::Scalar(255, 220, 0), 1, cv::LINE_AA);
      }

      // Four trajectory samples over 160 ms and the current prediction output.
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

      if (cmd.control && aimer.debug_aim_point.valid && aimer.debug_aim_point.xyza.allFinite() &&
          std::isfinite(cmd.yaw) && std::isfinite(cmd.pitch)) {
        prediction_frames++;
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
    cv::rectangle(img, cv::Rect(10, 10, out_w - 20, 68), cv::Scalar(20, 24, 30), -1);
    cv::putText(
      img, "RM2027 | Raw detections, tracker associations and EKF projections",
      cv::Point(20, 34), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    cv::putText(
      img, ekf_hud, cv::Point(20, 64), cv::FONT_HERSHEY_SIMPLEX, 0.60,
      (n_dets >= 2) ? cv::Scalar(80, 255, 120) : cv::Scalar(200, 220, 240), 2, cv::LINE_AA);

    // Legend bottom-left
    cv::rectangle(img, cv::Rect(10, out_h - 40, out_w - 20, 30), cv::Scalar(20, 24, 30), -1);
    cv::putText(
      img, "GREEN: Classified | GRAY: Unassigned | ORANGE: 3D-linked | CYAN: EKF | RED: Prediction",
      cv::Point(20, out_h - 19), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(235, 235, 235), 1, cv::LINE_AA);

    writer.write(img);
    out_idx++;
    raw_idx++;
  }

  cap.release();
  writer.release();
  if (out_idx == 0) {
    fmt::print(stderr, "No decodable frames in {}\n", video_path);
    return 1;
  }

  // VideoWriter::write has no return value. Check that the finalized container can be read.
  cv::VideoCapture output(out_path);
  cv::Mat first;
  if (!output.isOpened() || !output.read(first) || first.size() != cv::Size(out_w, out_h)) {
    fmt::print(stderr, "Cannot decode the written video: {}\n", out_path);
    return 1;
  }
  const auto encoded = output.get(cv::CAP_PROP_FRAME_COUNT);
  if (encoded > 0 && std::abs(encoded - out_idx) > 0.5) {
    fmt::print(stderr, "Output has {:.0f} frames, expected {}: {}\n", encoded, out_idx, out_path);
    return 1;
  }

  fmt::print(
    "\n=== RM2027 offline replay (availability, no ground-truth accuracy) ===\n"
    "Frames: {} | Frames with >=2 raw detections: {} ({:.1f}%)\n"
    "Unclassified detections: {} | 3D-linked: {} | Unassigned: {} | Frames with 3D links: {}\n"
    "EKF tracking state: {} ({:.1f}%) | Prediction output available: {} ({:.1f}%)\n",
    out_idx, multi_detection_frames, 100.0 * multi_detection_frames / out_idx,
    unclassified_total, associated_total, unclassified_total - associated_total, association_frames,
    tracking_frames, 100.0 * tracking_frames / out_idx, prediction_frames,
    100.0 * prediction_frames / out_idx);
  return 0;
} catch (const std::exception & e) {
  fmt::print(stderr, "Offline replay failed: {}\n", e.what());
  return 1;
}
