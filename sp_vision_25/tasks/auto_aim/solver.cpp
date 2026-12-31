#include "solver.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
constexpr double LIGHTBAR_LENGTH = 56e-3;     // m
constexpr double BIG_ARMOR_WIDTH = 230e-3;    // m
constexpr double SMALL_ARMOR_WIDTH = 135e-3;  // m

const std::vector<cv::Point3f> BIG_ARMOR_POINTS{
  {0, BIG_ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2},
  {0, -BIG_ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2},
  {0, -BIG_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2},
  {0, BIG_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2}};
const std::vector<cv::Point3f> SMALL_ARMOR_POINTS{
  {0, SMALL_ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2},
  {0, -SMALL_ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2},
  {0, -SMALL_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2},
  {0, SMALL_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2}};

Solver::Solver(const std::string & config_path) : R_gimbal2world_(Eigen::Matrix3d::Identity())
{
  auto yaml = YAML::LoadFile(config_path);

  auto calibration = [&](const std::string & key, std::size_t expected) {
    auto values = yaml[key].as<std::vector<double>>();
    if (values.size() != expected ||
        !std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); })) {
      throw std::invalid_argument("Invalid calibration field " + key);
    }
    return values;
  };
  auto R_gimbal2imubody_data = calibration("R_gimbal2imubody", 9);
  auto R_camera2gimbal_data = calibration("R_camera2gimbal", 9);
  auto t_camera2gimbal_data = calibration("t_camera2gimbal", 3);
  R_gimbal2imubody_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_gimbal2imubody_data.data());
  R_camera2gimbal_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_camera2gimbal_data.data());
  t_camera2gimbal_ = Eigen::Matrix<double, 3, 1>(t_camera2gimbal_data.data());

  auto camera_matrix_data = calibration("camera_matrix", 9);
  auto distort_coeffs_data = calibration("distort_coeffs", 5);
  if (camera_matrix_data[0] <= 0 || camera_matrix_data[4] <= 0) {
    throw std::invalid_argument("Focal lengths must be positive");
  }
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> camera_matrix(camera_matrix_data.data());
  Eigen::Matrix<double, 1, 5> distort_coeffs(distort_coeffs_data.data());
  cv::eigen2cv(camera_matrix, camera_matrix_);
  cv::eigen2cv(distort_coeffs, distort_coeffs_);

  const double big_w = yaml["big_armor_width"] ? yaml["big_armor_width"].as<double>() : BIG_ARMOR_WIDTH;
  const double small_w = yaml["small_armor_width"] ? yaml["small_armor_width"].as<double>() : SMALL_ARMOR_WIDTH;
  const double big_h = yaml["big_armor_height"] ? yaml["big_armor_height"].as<double>() : LIGHTBAR_LENGTH;
  const double small_h = yaml["small_armor_height"] ? yaml["small_armor_height"].as<double>() : LIGHTBAR_LENGTH;

  for (const auto dimension : {big_w, big_h, small_w, small_h}) {
    if (!std::isfinite(dimension) || dimension <= 0) {
      throw std::invalid_argument("Armor dimensions must be finite and positive");
    }
  }
  big_armor_points_ = {
    {0, static_cast<float>(big_w / 2.0), static_cast<float>(big_h / 2.0)},
    {0, static_cast<float>(-big_w / 2.0), static_cast<float>(big_h / 2.0)},
    {0, static_cast<float>(-big_w / 2.0), static_cast<float>(-big_h / 2.0)},
    {0, static_cast<float>(big_w / 2.0), static_cast<float>(-big_h / 2.0)}};
  small_armor_points_ = {
    {0, static_cast<float>(small_w / 2.0), static_cast<float>(small_h / 2.0)},
    {0, static_cast<float>(-small_w / 2.0), static_cast<float>(small_h / 2.0)},
    {0, static_cast<float>(-small_w / 2.0), static_cast<float>(-small_h / 2.0)},
    {0, static_cast<float>(small_w / 2.0), static_cast<float>(-small_h / 2.0)}};
}

Eigen::Matrix3d Solver::R_gimbal2world() const { return R_gimbal2world_; }

void Solver::set_R_gimbal2world(const Eigen::Quaterniond & q)
{
  Eigen::Matrix3d R_imubody2imuabs = q.toRotationMatrix();
  R_gimbal2world_ = R_gimbal2imubody_.transpose() * R_imubody2imuabs * R_gimbal2imubody_;
}

bool Solver::solve_pose(Armor & armor) const
{
  // Some older diagnostic callers ignore the return value. Never leave a stale pose behind.
  const double invalid = std::numeric_limits<double>::quiet_NaN();
  armor.xyz_in_gimbal.setConstant(invalid);
  armor.xyz_in_world.setConstant(invalid);
  armor.ypr_in_gimbal.setConstant(invalid);
  armor.ypr_in_world.setConstant(invalid);
  armor.ypd_in_world.setConstant(invalid);
  armor.yaw_raw = invalid;

  if (armor.points.size() != 4 || !R_gimbal2world_.allFinite()) return false;
  for (const auto & point : armor.points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y)) return false;
  }
  // Clockwise image points TL, TR, BR, BL must form a nondegenerate convex quadrilateral.
  if (!cv::isContourConvex(armor.points) || cv::contourArea(armor.points, true) <= 0) return false;

  const auto & object_points =
    (armor.type == ArmorType::big) ? big_armor_points_ : small_armor_points_;

  cv::Vec3d rvec, tvec;
  cv::Mat rmat;
  try {
    if (!cv::solvePnP(
          object_points, armor.points, camera_matrix_, distort_coeffs_, rvec, tvec, false,
          cv::SOLVEPNP_IPPE)) return false;
    if (!cv::checkRange(rvec) || !cv::checkRange(tvec) || tvec[2] <= 0) return false;
    cv::Rodrigues(rvec, rmat);
  } catch (const cv::Exception &) {
    return false;
  }

  Eigen::Matrix3d R_armor2camera;
  cv::cv2eigen(rmat, R_armor2camera);
  if (!R_armor2camera.allFinite()) return false;
  for (const auto & point : object_points) {
    const double z = tvec[2] + R_armor2camera(2, 1) * point.y + R_armor2camera(2, 2) * point.z;
    if (!(z > 0)) return false;
  }
  Eigen::Vector3d xyz_in_camera;
  cv::cv2eigen(tvec, xyz_in_camera);
  const Eigen::Vector3d xyz_gimbal = R_camera2gimbal_ * xyz_in_camera + t_camera2gimbal_;
  const Eigen::Vector3d xyz_world = R_gimbal2world_ * xyz_gimbal;
  const Eigen::Matrix3d R_armor2gimbal = R_camera2gimbal_ * R_armor2camera;
  const Eigen::Matrix3d R_armor2world = R_gimbal2world_ * R_armor2gimbal;
  const auto ypr_gimbal = tools::eulers(R_armor2gimbal, 2, 1, 0);
  const auto ypr_world = tools::eulers(R_armor2world, 2, 1, 0);
  const auto ypd_world = tools::xyz2ypd(xyz_world);
  if (!xyz_gimbal.allFinite() || !xyz_world.allFinite() || !ypr_gimbal.allFinite() ||
      !ypr_world.allFinite() || !ypd_world.allFinite() || ypd_world[2] <= 0) return false;

  armor.xyz_in_gimbal = xyz_gimbal;
  armor.xyz_in_world = xyz_world;
  armor.ypr_in_gimbal = ypr_gimbal;
  armor.ypr_in_world = ypr_world;
  armor.ypd_in_world = ypd_world;
  armor.yaw_raw = ypr_world[0];
  return true;
}

bool Solver::solve(Armor & armor) const
{
  if (!solve_pose(armor)) return false;
  // 平衡不做yaw优化，因为pitch假设不成立
  auto is_balance = (armor.type == ArmorType::big) &&
                    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
                     armor.name == ArmorName::five);
  if (!is_balance) optimize_yaw(armor);
  return true;
}

std::vector<cv::Point2f> Solver::reproject_armor(
  const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name) const
{
  auto sin_yaw = std::sin(yaw);
  auto cos_yaw = std::cos(yaw);

  auto pitch = (name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  auto sin_pitch = std::sin(pitch);
  auto cos_pitch = std::cos(pitch);

  // clang-format off
  const Eigen::Matrix3d R_armor2world {
    {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
    {sin_yaw * cos_pitch,  cos_yaw, sin_yaw * sin_pitch},
    {         -sin_pitch,        0,           cos_pitch}
  };
  // clang-format on

  // get R_armor2camera t_armor2camera
  const Eigen::Vector3d & t_armor2world = xyz_in_world;
  Eigen::Matrix3d R_armor2camera =
    R_camera2gimbal_.transpose() * R_gimbal2world_.transpose() * R_armor2world;
  Eigen::Vector3d t_armor2camera =
    R_camera2gimbal_.transpose() * (R_gimbal2world_.transpose() * t_armor2world - t_camera2gimbal_);

  // get rvec tvec
  cv::Vec3d rvec;
  cv::Mat R_armor2camera_cv;
  cv::eigen2cv(R_armor2camera, R_armor2camera_cv);
  cv::Rodrigues(R_armor2camera_cv, rvec);
  cv::Vec3d tvec(t_armor2camera[0], t_armor2camera[1], t_armor2camera[2]);

  // reproject
  std::vector<cv::Point2f> image_points;
  const auto & object_points = (type == ArmorType::big) ? big_armor_points_ : small_armor_points_;
  cv::projectPoints(object_points, rvec, tvec, camera_matrix_, distort_coeffs_, image_points);
  return image_points;
}

double Solver::oupost_reprojection_error(Armor armor, const double & pitch)
{
  if (!solve_pose(armor)) return std::numeric_limits<double>::infinity();
  const auto & object_points =
    (armor.type == ArmorType::big) ? big_armor_points_ : small_armor_points_;
  auto yaw = armor.ypr_in_world[0];
  auto xyz_in_world = armor.xyz_in_world;

  auto sin_yaw = std::sin(yaw);
  auto cos_yaw = std::cos(yaw);

  auto sin_pitch = std::sin(pitch);
  auto cos_pitch = std::cos(pitch);

  // clang-format off
  const Eigen::Matrix3d _R_armor2world {
    {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
    {sin_yaw * cos_pitch,  cos_yaw, sin_yaw * sin_pitch},
    {         -sin_pitch,        0,           cos_pitch}
  };
  // clang-format on

  // get R_armor2camera t_armor2camera
  const Eigen::Vector3d & t_armor2world = xyz_in_world;
  Eigen::Matrix3d _R_armor2camera =
    R_camera2gimbal_.transpose() * R_gimbal2world_.transpose() * _R_armor2world;
  Eigen::Vector3d t_armor2camera =
    R_camera2gimbal_.transpose() * (R_gimbal2world_.transpose() * t_armor2world - t_camera2gimbal_);

  // get rvec tvec
  cv::Vec3d _rvec;
  cv::Mat R_armor2camera_cv;
  cv::eigen2cv(_R_armor2camera, R_armor2camera_cv);
  cv::Rodrigues(R_armor2camera_cv, _rvec);
  cv::Vec3d _tvec(t_armor2camera[0], t_armor2camera[1], t_armor2camera[2]);

  // reproject
  std::vector<cv::Point2f> image_points;
  cv::projectPoints(object_points, _rvec, _tvec, camera_matrix_, distort_coeffs_, image_points);

  auto error = 0.0;
  for (int i = 0; i < 4; i++) error += cv::norm(armor.points[i] - image_points[i]);
  return error;
}

void Solver::optimize_yaw(Armor & armor) const
{
  Eigen::Vector3d gimbal_ypr = tools::eulers(R_gimbal2world_, 2, 1, 0);

  constexpr double SEARCH_RANGE = 140;  // degree
  auto yaw0 = tools::limit_rad(gimbal_ypr[0] - SEARCH_RANGE / 2 * CV_PI / 180.0);

  auto min_error = 1e10;
  auto best_yaw = armor.ypr_in_world[0];

  for (int i = 0; i < SEARCH_RANGE; i++) {
    double yaw = tools::limit_rad(yaw0 + i * CV_PI / 180.0);
    auto error = armor_reprojection_error(armor, yaw, (i - SEARCH_RANGE / 2) * CV_PI / 180.0);

    if (error < min_error) {
      min_error = error;
      best_yaw = yaw;
    }
  }

  armor.ypr_in_world[0] = best_yaw;
}

double Solver::SJTU_cost(
  const std::vector<cv::Point2f> & cv_refs, const std::vector<cv::Point2f> & cv_pts,
  const double & inclined) const
{
  std::size_t size = cv_refs.size();
  std::vector<Eigen::Vector2d> refs;
  std::vector<Eigen::Vector2d> pts;
  for (std::size_t i = 0u; i < size; ++i) {
    refs.emplace_back(cv_refs[i].x, cv_refs[i].y);
    pts.emplace_back(cv_pts[i].x, cv_pts[i].y);
  }
  double cost = 0.;
  for (std::size_t i = 0u; i < size; ++i) {
    std::size_t p = (i + 1u) % size;
    // i - p 构成线段。过程：先移动起点，再补长度，再旋转
    Eigen::Vector2d ref_d = refs[p] - refs[i];  // 标准
    Eigen::Vector2d pt_d = pts[p] - pts[i];
    // 长度差代价 + 起点差代价(1 / 2)（0 度左右应该抛弃)
    double pixel_dis =  // dis 是指方差平面内到原点的距离
      (0.5 * ((refs[i] - pts[i]).norm() + (refs[p] - pts[p]).norm()) +
       std::fabs(ref_d.norm() - pt_d.norm())) /
      ref_d.norm();
    double angular_dis = ref_d.norm() * tools::get_abs_angle(ref_d, pt_d) / ref_d.norm();
    // 平方可能是为了配合 sin 和 cos
    // 弧度差代价（0 度左右占比应该大）
    double cost_i =
      tools::square(pixel_dis * std::sin(inclined)) +
      tools::square(angular_dis * std::cos(inclined)) * 2.0;  // DETECTOR_ERROR_PIXEL_BY_SLOPE
    // 重投影像素误差越大，越相信斜率
    cost += std::sqrt(cost_i);
  }
  return cost;
}

double Solver::armor_reprojection_error(
  const Armor & armor, double yaw, const double & inclined) const
{
  auto image_points = reproject_armor(armor.xyz_in_world, yaw, armor.type, armor.name);
  auto error = 0.0;
  for (int i = 0; i < 4; i++) error += cv::norm(armor.points[i] - image_points[i]);
  // auto error = SJTU_cost(image_points, armor.points, inclined);

  return error;
}

// 世界坐标到像素坐标的转换
std::vector<cv::Point2f> Solver::world2pixel(const std::vector<cv::Point3f> & worldPoints)
{
  Eigen::Matrix3d R_world2camera = R_camera2gimbal_.transpose() * R_gimbal2world_.transpose();
  Eigen::Vector3d t_world2camera = -R_camera2gimbal_.transpose() * t_camera2gimbal_;

  cv::Mat rvec;
  cv::Mat tvec;
  cv::eigen2cv(R_world2camera, rvec);
  cv::eigen2cv(t_world2camera, tvec);

  std::vector<cv::Point3f> valid_world_points;
  for (const auto & world_point : worldPoints) {
    Eigen::Vector3d world_point_eigen(world_point.x, world_point.y, world_point.z);
    Eigen::Vector3d camera_point = R_world2camera * world_point_eigen + t_world2camera;

    if (camera_point.z() > 0) {
      valid_world_points.push_back(world_point);
    }
  }
  // 如果没有有效点，返回空vector
  if (valid_world_points.empty()) {
    return std::vector<cv::Point2f>();
  }
  std::vector<cv::Point2f> pixelPoints;
  cv::projectPoints(valid_world_points, rvec, tvec, camera_matrix_, distort_coeffs_, pixelPoints);
  return pixelPoints;
}
}  // namespace auto_aim
