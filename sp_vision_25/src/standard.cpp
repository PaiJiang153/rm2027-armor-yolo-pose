#include <fmt/core.h>

#include <chrono>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include "io/camera.hpp"
#include "io/cboard.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/multithread/commandgener.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"

using namespace std::chrono;

const std::string keys =
  "{help h usage ? |      | 输出命令行参数说明}"
  "{@config-path   | configs/standard3.yaml | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  tools::Exiter exiter;
  tools::Plotter plotter;
  tools::Recorder recorder;

  io::CBoard cboard(config_path);
  io::Camera camera(config_path);

  auto_aim::YOLO detector(config_path, false);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Aimer aimer(config_path);
  auto_aim::Shooter shooter(config_path);

  cv::Mat img;
  Eigen::Quaterniond q;
  std::chrono::steady_clock::time_point t;

  io::ControlState::TimePoint mode_since{};

  while (!exiter.exit()) {
    camera.read(img, t);
    const auto state = cboard.control_state();
    if (mode_since != state.mode_since) {
      cboard.send({});
      tracker.reset();
      aimer.reset();
      shooter.reset();
      tools::logger()->info("Switch to {}", io::MODES[state.mode]);
      mode_since = state.mode_since;
    }
    if (state.mode != io::Mode::auto_aim) continue;
    if (img.empty() || !state.accepts(io::Mode::auto_aim, t, steady_clock::now())) {
      cboard.send({});
      aimer.reset();
      shooter.reset();
      continue;
    }
    q = cboard.imu_at(t - 1ms);

    // recorder.record(img, q, t);

    solver.set_R_gimbal2world(q);

    Eigen::Vector3d ypr = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);

    auto armors = detector.detect(img);

    auto targets = tracker.track(armors, t);

    auto command = aimer.aim(targets, t, state.bullet_speed);
    if (!cboard.send_if_current(command, io::Mode::auto_aim, t)) {
      aimer.reset();
      shooter.reset();
    }
  }

  cboard.send({});
  return 0;
}
