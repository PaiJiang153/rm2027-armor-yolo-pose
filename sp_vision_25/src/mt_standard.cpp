#include <atomic>
#include <chrono>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <optional>
#include <thread>

#include "io/camera.hpp"
#include "io/cboard.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/multithread/commandgener.hpp"
#include "tasks/auto_aim/multithread/mt_detector.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_buff/buff_aimer.hpp"
#include "tasks/auto_buff/buff_config.hpp"
#include "tasks/auto_buff/buff_detector.hpp"
#include "tasks/auto_buff/buff_solver.hpp"
#include "tasks/auto_buff/buff_target.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"

const std::string keys =
  "{help h usage ? | | 输出命令行参数说明}"
  "{@config-path   | | yaml配置文件路径 }";

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

namespace
{
struct BuffModules
{
  explicit BuffModules(const std::string & config)
  : detector(config), solver(config), aimer(config)
  {
  }

  auto_buff::Buff_Detector detector;
  auto_buff::Solver solver;
  auto_buff::SmallTarget small_target;
  auto_buff::BigTarget big_target;
  auto_buff::Aimer aimer;
};
}  // namespace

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
  std::optional<BuffModules> buff;
  if (auto_buff::buff_enabled(YAML::LoadFile(config_path))) {
    buff.emplace(config_path);
  } else {
    tools::logger()->info("Buff modules disabled, ignoring buff modes.");
  }

  io::Camera camera(config_path);
  io::CBoard cboard(config_path);

  auto_aim::multithread::MultiThreadDetector detector(config_path);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Aimer aimer(config_path);
  auto_aim::Shooter shooter(config_path);
  auto_aim::multithread::CommandGener commandgener(shooter, aimer, cboard, plotter);

  std::atomic<io::Mode> mode{io::Mode::idle};
  Clock::time_point mode_since{};
  std::mutex camera_mtx;

  auto detect_thread = std::thread([&]() {
    cv::Mat img;
    Clock::time_point t;
    while (!exiter.exit()) {
      if (mode.load() != io::Mode::auto_aim) {
        std::this_thread::sleep_for(1ms);
        continue;
      }
      {
        // Only one reader owns the camera during an aim/buff transition.
        std::lock_guard<std::mutex> lock(camera_mtx);
        if (mode.load() != io::Mode::auto_aim) continue;
        camera.read(img, t);
      }
      detector.push(img, t);
    }
  });

  while (!exiter.exit()) {
    const auto state = cboard.control_state();
    if (mode_since != state.mode_since) {
      mode = io::Mode::idle;
      commandgener.reset();
      detector.clear();
      tracker.reset();
      tools::logger()->info("Switch to {}", io::MODES[state.mode]);
      mode_since = state.mode_since;
      mode = state.mode;
    }

    if (state.mode == io::Mode::auto_aim) {
      // Single consumer. Keep polling the mode even if the camera stops delivering frames.
      if (detector.empty()) {
        std::this_thread::sleep_for(1ms);
        continue;
      }
      auto [armors, t] = detector.pop();
      if (!cboard.control_state().accepts(io::Mode::auto_aim, t, Clock::now())) continue;
      Eigen::Quaterniond q = cboard.imu_at(t - 1ms);
      solver.set_R_gimbal2world(q);
      Eigen::Vector3d ypr = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);
      auto targets = tracker.track(armors, t);
      commandgener.push(targets, t, state.bullet_speed, ypr);
    } else if (buff && (state.mode == io::Mode::small_buff || state.mode == io::Mode::big_buff)) {
      cv::Mat img;
      Clock::time_point t;
      {
        std::lock_guard<std::mutex> lock(camera_mtx);
        camera.read(img, t);
      }
      if (img.empty() || !state.accepts(state.mode, t, Clock::now())) {
        cboard.send({});
        continue;
      }
      buff->solver.set_R_gimbal2world(cboard.imu_at(t - 1ms));
      auto power_runes = buff->detector.detect(img);
      buff->solver.solve(power_runes);

      io::Command buff_command;
      if (state.mode == io::Mode::small_buff) {
        buff->small_target.get_target(power_runes, t);
        auto target_copy = buff->small_target;
        buff_command = buff->aimer.aim(target_copy, t, state.bullet_speed, true);
      } else {
        buff->big_target.get_target(power_runes, t);
        auto target_copy = buff->big_target;
        buff_command = buff->aimer.aim(target_copy, t, state.bullet_speed, true);
      }
      cboard.send_if_current(buff_command, state.mode, t);
    } else {
      std::this_thread::sleep_for(1ms);
    }
  }

  commandgener.reset();
  detect_thread.join();
  return 0;
}
