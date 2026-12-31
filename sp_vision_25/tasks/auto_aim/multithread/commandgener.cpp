#include "commandgener.hpp"

#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace multithread
{

CommandGener::CommandGener(
  auto_aim::Shooter & shooter, auto_aim::Aimer & aimer, io::CBoard & cboard,
  tools::Plotter & plotter, bool debug)
: cboard_(cboard), shooter_(shooter), aimer_(aimer), plotter_(plotter), stop_(false), debug_(debug)
{
  thread_ = std::thread(&CommandGener::generate_command, this);
}

CommandGener::~CommandGener()
{
  {
    std::lock_guard<std::mutex> lock(mtx_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void CommandGener::reset()
{
  std::lock_guard<std::mutex> lock(mtx_);
  latest_.reset();
  reset_pending_ = true;
  cboard_.send({});
  cv_.notify_one();
}

void CommandGener::push(
  const std::list<auto_aim::Target> & targets, const std::chrono::steady_clock::time_point & t,
  double bullet_speed, const Eigen::Vector3d & gimbal_pos)
{
  std::lock_guard<std::mutex> lock(mtx_);
  latest_ = {targets, t, bullet_speed, gimbal_pos};
  cv_.notify_one();
}

void CommandGener::generate_command()
{
  auto t0 = std::chrono::steady_clock::now();
  while (true) {
    std::optional<Input> input;
    {
      std::unique_lock<std::mutex> lock(mtx_);
      cv_.wait(lock, [&] { return stop_ || reset_pending_ || latest_.has_value(); });
      if (stop_) return;
      if (reset_pending_) {
        // Only this worker touches the decision history, including after an in-flight reset.
        aimer_.reset();
        shooter_.reset();
        reset_pending_ = false;
      }
      if (!latest_) continue;
      if (!cboard_.control_state().accepts(
            io::Mode::auto_aim, latest_->t, std::chrono::steady_clock::now())) {
        latest_.reset();
        reset_pending_ = true;
        cboard_.send({});
        continue;
      }
      input = latest_;
    }
    if (input) {
      auto command = aimer_.aim(input->targets_, input->t, input->bullet_speed);
      command.horizon_distance = input->targets_.empty()
                                   ? 0
                                   : std::sqrt(
                                       tools::square(input->targets_.front().ekf_x()[0]) +
                                       tools::square(input->targets_.front().ekf_x()[2]));
      {
        // reset() may have invalidated the cached input during computation.
        std::lock_guard<std::mutex> lock(mtx_);
        if (stop_) return;
        if (reset_pending_ || !latest_ || latest_->t != input->t) continue;
        command.shoot = shooter_.shoot(command, aimer_, input->targets_, input->gimbal_pos);
        if (!cboard_.send_if_current(command, io::Mode::auto_aim, input->t)) {
          latest_.reset();
          reset_pending_ = true;
          continue;
        }
      }
      if (debug_) {
        nlohmann::json data;
        data["t"] = tools::delta_time(std::chrono::steady_clock::now(), t0);
        data["cmd_yaw"] = command.yaw * 57.3;
        data["cmd_pitch"] = command.pitch * 57.3;
        data["shoot"] = command.shoot;
        data["horizon_distance"] = command.horizon_distance;
        plotter_.plot(data);
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));  //approximately 500Hz
  }
}

}  // namespace multithread

}  // namespace auto_aim
