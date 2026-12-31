#include <fmt/core.h>

#include <chrono>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace fs = std::filesystem;

int main(int argc, char * argv[])
{
  std::string config_path = (argc > 1) ? argv[1] : "configs/rm2027.yaml";
  std::string input_path = (argc > 2) ? argv[2] : "../calib_640";

  auto_aim::YOLO yolo(config_path, false);
  auto_aim::Solver solver(config_path);

  std::vector<fs::path> img_files;
  if (fs::is_directory(input_path)) {
    for (const auto & e : fs::directory_iterator(input_path)) {
      if (e.path().extension() == ".jpg" || e.path().extension() == ".png") {
        img_files.push_back(e.path());
      }
    }
    std::sort(img_files.begin(), img_files.end());
  }

  double total_ms = 0.0;
  int total_frames = 0;
  int hit_frames = 0;
  int total_armors = 0;

  auto run_frame = [&](const cv::Mat & img, const std::string & tag) {
    auto t0 = std::chrono::steady_clock::now();
    auto armors = yolo.detect(img, total_frames);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    total_ms += ms;
    total_frames++;
    if (!armors.empty()) {
      hit_frames++;
      total_armors += static_cast<int>(armors.size());
      for (auto & a : armors) {
        solver.solve(a);
        if (total_frames <= 12 || total_frames % 10 == 0) {
          fmt::print(
            "[{}] {:.1f}ms | {} {} ({}) conf={:.3f} | PnP z={:.2f}m | pts=({:.0f},{:.0f})..({:.0f},{:.0f})\n",
            tag, ms, auto_aim::COLORS[a.color], auto_aim::ARMOR_NAMES[a.name],
            auto_aim::ARMOR_TYPES[a.type], a.confidence, a.xyz_in_world.norm(),
            a.points[0].x, a.points[0].y, a.points[2].x, a.points[2].y);
        }
      }
    }
  };

  if (!img_files.empty()) {
    for (const auto & p : img_files) {
      cv::Mat img = cv::imread(p.string());
      if (!img.empty()) run_frame(img, p.filename().string());
    }
  } else {
    cv::VideoCapture cap(input_path);
    cv::Mat frame;
    int idx = 0;
    while (cap.read(frame) && idx < 120) {
      run_frame(frame, fmt::format("f{:04d}", idx++));
    }
  }

  fmt::print(
    "\n=== RM2027 sp_vision C++ Verify Summary ===\n"
    "Frames: {} | Hit: {} ({:.1f}%) | Total Armors: {} | Mean Latency: {:.2f} ms ({:.1f} FPS)\n",
    total_frames, hit_frames, 100.0 * hit_frames / std::max(total_frames, 1), total_armors,
    total_ms / std::max(total_frames, 1), 1000.0 / std::max(total_ms / std::max(total_frames, 1), 1e-3));
  return 0;
}
