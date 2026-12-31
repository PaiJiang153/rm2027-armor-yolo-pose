#ifndef IO__CBOARD_HPP
#define IO__CBOARD_HPP

#include <Eigen/Geometry>
#include <chrono>
#include <cmath>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "io/command.hpp"
#include "io/socketcan.hpp"
#include "tools/logger.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
enum Mode
{
  idle,
  auto_aim,
  small_buff,
  big_buff,
  outpost
};
const std::vector<std::string> MODES = {"idle", "auto_aim", "small_buff", "big_buff", "outpost"};

// All timestamps use the same steady clock as the camera drivers.
struct ControlState
{
  using TimePoint = std::chrono::steady_clock::time_point;
  Mode mode;
  double bullet_speed;
  TimePoint mode_since;
  TimePoint last_heartbeat{};
  std::chrono::milliseconds heartbeat_timeout{0};

  bool expired(TimePoint now) const
  {
    return heartbeat_timeout.count() > 0 &&
           (now < last_heartbeat || now - last_heartbeat >= heartbeat_timeout);
  }

  ControlState snapshot(TimePoint now) const
  {
    // The idle epoch also tells both main loops to discard cached tracking state.
    if (expired(now)) return {Mode::idle, 0, {}};
    return *this;
  }

  TimePoint start_for(Mode next, TimePoint now) const
  {
    // A gap starts a new epoch even if the main loop never observed the timeout.
    return mode != next || expired(now) ? now : mode_since;
  }

  bool accepts(Mode expected, TimePoint frame, TimePoint now) const
  {
    return !expired(now) && mode == expected && mode != idle && frame >= mode_since && frame <= now &&
           now - frame < std::chrono::milliseconds(200);
  }
};

// Pure serialization for offline protocol tests. No socket required.
can_frame encode_command(canid_t id, const Command & command);

// 哨兵专有
enum ShootMode
{
  left_shoot,
  right_shoot,
  both_shoot
};
const std::vector<std::string> SHOOT_MODES = {"left_shoot", "right_shoot", "both_shoot"};

class CBoard
{
public:
  double bullet_speed;
  Mode mode;
  ShootMode shoot_mode;
  double ft_angle;  //无人机专有

  CBoard(const std::string & config_path);

  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);

  void send(Command command) const;

  ControlState control_state() const;
  bool send_if_current(Command command, Mode expected, ControlState::TimePoint frame) const;

private:
  struct IMUData
  {
    Eigen::Quaterniond q;
    std::chrono::steady_clock::time_point timestamp;
  };

  mutable std::mutex state_mtx_;
  ControlState::TimePoint mode_since_{};
  ControlState::TimePoint last_heartbeat_{};
  ControlState::TimePoint last_log_time_{};
  std::chrono::milliseconds heartbeat_timeout_{0};
  ControlState state_unlocked() const;
  tools::ThreadSafeQueue<IMUData> queue_;
  IMUData data_ahead_;
  IMUData data_behind_;

  int quaternion_canid_, bullet_speed_canid_, send_canid_;
  SocketCAN can_;  // The callback can run immediately. Construct last, destroy first.

  void callback(const can_frame & frame);

  std::string read_yaml(const std::string & config_path);
};

}  // namespace io

#endif  // IO__CBOARD_HPP
