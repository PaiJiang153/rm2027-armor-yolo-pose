// Offline regression tests. No camera, control board, or inference engine needed.
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/tracker.hpp"

namespace
{
using Clock = std::chrono::steady_clock;

void check(bool ok, const char * message)
{
  if (!ok) throw std::runtime_error(message);
}

void test_innovation()
{
  const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(4, 4);
  tools::ExtendedKalmanFilter filter(Eigen::VectorXd::Zero(4), I);
  filter.window_size = 2;
  const Eigen::VectorXd delta = 4.0 * Eigen::VectorXd::Unit(4, 0);
  filter.update(delta, I, I);
  // S = 2I. Prior NIS = 16 / 2, posterior P = 0.5I.
  check(std::abs(filter.last_nis - 8.0) < 1e-10, "NIS did not use the prior innovation");
  check(filter.data.at("residual_yaw") == 4.0, "Residual should precede correction");
  check(filter.x.isApprox(0.5 * delta) && filter.P.isApprox(0.5 * I), "Posterior is incorrect");
  check(filter.data.at("nis_fail") == 0, "NIS 8 must pass the 4D upper 95% limit");
  check(std::isnan(filter.data.at("nees")) && std::isnan(filter.data.at("nees_fail")),
        "NEES is unavailable without state ground truth");

  filter.update(filter.x + delta, I, I);
  check(filter.data.at("nis_fail") == 1, "NIS above the 4D limit should be flagged");
  filter.update(filter.x, I, I);
  check(filter.data.at("nis_fail") == 0, "NIS failure status must be per observation");
  check(filter.data.at("recent_nis_failures") == 0.5, "NIS window contains stale observations");
  const auto x = filter.x;
  const auto P = filter.P;
  filter.update(delta, 0.0 * I, 0.0 * I);
  check(std::isnan(filter.last_nis) && filter.x == x && filter.P == P,
        "Singular innovation covariance must not change the estimate");

  // The same EKF is also used with one- and three-component observations.
  for (const int dim : {1, 3}) {
    const Eigen::MatrixXd H = I.topRows(dim);
    tools::ExtendedKalmanFilter small(Eigen::VectorXd::Zero(4), I);
    small.update(delta.head(dim), H, I.topLeftCorner(dim, dim));
    check(std::abs(small.last_nis - 8.0) < 1e-10 && small.data.at("nis_fail") == 1,
          "NIS threshold must depend on the measurement dimension");
    check(std::isnan(small.data.at("residual_angle")), "Missing residual is not a measurement");
  }
}

void test_pose_and_tracking(const std::string & config)
{
  using namespace auto_aim;
  Solver solver(config);
  const Eigen::Vector3d position(3.0, 0.12, 0.04);
  const auto corners = solver.reproject_armor(position, 0.18, small, three);
  Armor valid(0, 3, 0.95f, cv::Rect{}, corners);
  valid.priority = ArmorPriority::second;
  check(solver.solve(valid), "PnP rejected a valid reprojection");
  check((valid.xyz_in_world - position).norm() < 1e-3, "PnP roundtrip mismatch");

  Armor bad = valid;
  bad.priority = ArmorPriority::first;
  bad.points[1] = bad.points[0];
  check(!solver.solve(bad) && !bad.xyz_in_world.allFinite(), "Degenerate PnP left a stale pose");
  bad.points = corners;
  bad.points[0].x = std::numeric_limits<float>::quiet_NaN();
  check(!solver.solve(bad), "PnP accepted NaN corners");
  bad.points.pop_back();
  check(!solver.solve(bad), "PnP accepted a triangle");
  bad.points = corners;
  std::swap(bad.points[1], bad.points[3]);
  check(!solver.solve(bad), "PnP accepted reversed keypoint order");

  const auto t = Clock::now();
  Target two_plates(valid, t, 0.2, 2, Eigen::VectorXd::Ones(11));
  check(two_plates.update(valid) && two_plates.last_id == 0, "Two-plate update failed");
  check(!two_plates.update(bad), "Nonfinite pose reached the EKF");
  Tracker tracker(config, solver);
  std::list<Armor> bad_only{bad}, both{bad, valid};
  check(tracker.track(bad_only, t).empty(), "Invalid pose initialized a track");
  check(!tracker.track(both, t).empty(), "Tracker failed to fall back to the next valid pose");
  check(tracker.track(bad_only, t + std::chrono::milliseconds(10)).empty(),
        "Invalid pose advanced track confirmation");
  check(!tracker.track(both, t + std::chrono::milliseconds(20)).empty(), "Reacquisition failed");
  tracker.reset();
  check(tracker.state() == "lost" && tracker.track(bad_only, t).empty(), "Stale track after reset");
}

void test_mode_reset(const std::string & config)
{
  using namespace auto_aim;
  Aimer aimer(config);
  Shooter shooter(config);
  const auto t = Clock::time_point{};
  const std::list<Target> targets{Target(3., 0., 0.2, 0.1)};
  const auto cmd = aimer.aim(targets, t, 25., false);
  check(cmd.control && aimer.debug_aim_point.valid, "Missing reset test command");
  const Eigen::Vector3d position(cmd.yaw, 0, 0);
  const bool enabled = YAML::LoadFile(config)["auto_fire"].as<bool>();
  check(!shooter.shoot(cmd, aimer, targets, position), "Initial command reused empty history");
  check(shooter.shoot(cmd, aimer, targets, position) == enabled, "Steady command policy changed");
  shooter.reset();
  check(!shooter.shoot(cmd, aimer, targets, position), "Mode re-entry reused previous command");

  // Both plate pairs remain visible across this angle change. Locking should persist
  // within a mode, but the same second observation should select afresh after reset.
  auto plate_height = [&](double angle) {
    Target target(3., 0.1, 0.2, 0.1);
    target.predict(angle / target.angular_velocity());
    target.jumped = true;
    check(aimer.aim({target}, t, 25., false).control, "Missing overlap test output");
    return aimer.debug_aim_point.xyza[2];
  };
  check(plate_height(0.66) == 0. && plate_height(0.92) == 0., "Expected lock was not held");
  aimer.reset();
  check(!aimer.debug_aim_point.valid && aimer.debug_aim_point.xyza.isZero(),
        "Reset retained diagnostics");
  check(plate_height(0.92) == 0.1, "Reset retained the previous plate lock");
}

void test_rotation(const std::string & config)
{
  using namespace auto_aim;
  Aimer aimer(config);
  const auto t = Clock::time_point{};
  for (const double rate : {0., 5., -5.}) {
    Target target(3., rate, 0.2, 0.1);
    target.jumped = true;
    check(target.angular_velocity() == rate && target.radius() == 0.2, "State index mismatch");
    const auto result = aimer.aim({target}, t, 25., false);
    check(result.control && aimer.debug_aim_point.valid, "Missing rotation test output");
    // The demo geometry distinguishes the two plate pairs by their 10 cm height difference.
    const auto & point = aimer.debug_aim_point.xyza;
    if (rate == 0.) {
      check(point[2] == 0., "Stationary track switched plate pairs");
    } else {
      check(point[2] == 0.1 && point[3] * rate < 0., "Rotation branch or direction is incorrect");
    }
  }
  // Rates above decision_speed must use the same delay in both directions.
  auto spin = [&](double rate) {
    Target target(3., rate, 0.2, 0.1);
    target.jumped = true;
    const auto result = aimer.aim({target}, t, 25., false);
    check(result.control && aimer.debug_aim_point.valid, "Fast rotation did not yield output");
    return aimer.debug_aim_point.xyza;
  };
  const auto clockwise = spin(7.);
  const auto counterclockwise = spin(-7.);
  check(std::abs(clockwise[3] + counterclockwise[3]) < 1e-8,
        "Changing rotation direction altered the delay");
  aimer.aim({}, t, 25., false);
  check(!aimer.debug_aim_point.valid, "No detection must clear prior diagnostic output");
}
}  // namespace

int main(int argc, char ** argv)
{
  const std::string config = argc > 1 ? argv[1] : "configs/rm2027_demo_ekf.yaml";
  try {
    test_innovation();
    test_pose_and_tracking(config);
    test_mode_reset(config);
    test_rotation(config);
    std::cout << "RM2027 tracking tests passed\n";
    return 0;
  } catch (const std::exception & error) {
    std::cerr << "RM2027 tracking test failed: " << error.what() << '\n';
    return 1;
  }
}
