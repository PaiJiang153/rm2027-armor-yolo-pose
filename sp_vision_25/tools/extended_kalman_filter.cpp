#include "extended_kalman_filter.hpp"

#include <array>
#include <cmath>
#include <numeric>

namespace tools
{
namespace
{
constexpr double kUnavailable = std::numeric_limits<double>::quiet_NaN();
// Upper 95% chi-square quantiles for the observation sizes used by auto_aim and auto_buff.
constexpr std::array<double, 5> kNis95{kUnavailable, 3.841459, 5.991465, 7.814728, 9.487729};
constexpr std::array<const char *, 4> kResidualKeys{
  "residual_yaw", "residual_pitch", "residual_distance", "residual_angle"};
}  // namespace

ExtendedKalmanFilter::ExtendedKalmanFilter(
  const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add)
: x(x0), P(P0), I(Eigen::MatrixXd::Identity(x0.rows(), x0.rows())), x_add(x_add)
{
  for (auto key : kResidualKeys) data[key] = kUnavailable;
  data["nis"] = kUnavailable;
  data["nis_threshold"] = kUnavailable;
  data["nis_fail"] = kUnavailable;
  // Debug clients access these keys with .at(). NEES needs independent state ground truth.
  data["nees"] = kUnavailable;
  data["nees_fail"] = kUnavailable;
  data["recent_nis_failures"] = 0.0;
}

Eigen::VectorXd ExtendedKalmanFilter::predict(const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q)
{
  return predict(F, Q, [&](const Eigen::VectorXd & x) { return F * x; });
}

Eigen::VectorXd ExtendedKalmanFilter::predict(
  const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> f)
{
  P = F * P * F.transpose() + Q;
  x = f(x);
  return x;
}

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  return update(z, H, R, [&](const Eigen::VectorXd & x) { return H * x; }, z_subtract);
}

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> h,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  last_nis = data["nis"] = data["nis_fail"] = kUnavailable;
  const auto dim = static_cast<std::size_t>(z.size());
  const double threshold = dim < kNis95.size() ? kNis95[dim] : kUnavailable;
  data["nis_threshold"] = threshold;
  for (auto key : kResidualKeys) data[key] = kUnavailable;
  if (dim == 0 || !z.allFinite() || !H.allFinite() || !R.allFinite()) return x;

  // Use the same prior innovation and its covariance for the NIS and the state correction.
  const Eigen::VectorXd predicted = h(x);
  if (!predicted.allFinite()) return x;
  const Eigen::VectorXd innovation = z_subtract(z, predicted);
  const Eigen::MatrixXd PHt = P * H.transpose();
  const Eigen::MatrixXd S = H * PHt + R;
  if (!innovation.allFinite() || !S.allFinite()) return x;
  const Eigen::LLT<Eigen::MatrixXd> factor(S);
  if (factor.info() != Eigen::Success) return x;
  const double nis = innovation.dot(factor.solve(innovation));
  const Eigen::MatrixXd K = factor.solve(PHt.transpose()).transpose();
  const Eigen::VectorXd correction = K * innovation;
  if (!std::isfinite(nis) || !correction.allFinite()) return x;

  // Joseph form. Commit both estimates only when the full update is well defined.
  const Eigen::MatrixXd A = I - K * H;
  const Eigen::MatrixXd posterior = A * P * A.transpose() + K * R * K.transpose();
  const Eigen::VectorXd corrected = x_add(x, correction);
  if (!posterior.allFinite() || !corrected.allFinite()) return x;
  P = posterior;
  x = corrected;
  for (std::size_t i = 0; i < dim && i < kResidualKeys.size(); ++i) {
    data[kResidualKeys[i]] = innovation[i];
  }
  last_nis = data["nis"] = nis;
  if (std::isfinite(threshold)) {
    const int failed = nis > threshold ? 1 : 0;
    data["nis_fail"] = failed;
    recent_nis_failures.push_back(failed);
    while (recent_nis_failures.size() > window_size) recent_nis_failures.pop_front();
    const auto failures = std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
    data["recent_nis_failures"] = recent_nis_failures.empty()
                                    ? 0.0
                                    : static_cast<double>(failures) / recent_nis_failures.size();
  }
  return x;
}

}  // namespace tools
