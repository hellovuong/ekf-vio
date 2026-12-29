// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/static_initializer.hpp"

#include "ekf_vio/imu_propagator.hpp"
#include "ekf_vio/math_utils.hpp"
#include "ekf_vio/profiler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ekf_vio {

namespace {
constexpr double kEarthRate = 7.292e-5;  // rad/s, not modelled: part of the gyro-bias variance
}  // namespace

StaticInitializer::StaticInitializer(const Params& params, ImuState prior)
    : params_(params), prior_(std::move(prior)) {
  // The variance of the means needs at least two sub-window means (division by k − 1)
  if (params_.sub_windows < 2)
    throw std::invalid_argument("StaticInitializer: sub_windows must be at least 2");
}

void StaticInitializer::addImu(const ImuData& imu) {
  imu_.push_back(imu);
  // Keep a little more than one window: frames arrive after the samples they need
  while (imu_.back().timestamp - imu_.front().timestamp > (2.0 * params_.window) + 1.0)
    imu_.pop_front();
}

double StaticInitializer::medianMotion(const Frame& a, const Frame& b, int* common) {
  std::vector<double> d;
  d.reserve(a.px.size());
  for (const auto& [id, pa] : a.px) {
    const auto it = b.px.find(id);
    if (it != b.px.end()) d.push_back((it->second - pa).norm());
  }
  if (common != nullptr) *common = static_cast<int>(d.size());
  if (d.empty()) return -1.0;
  const auto mid = d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2);
  std::nth_element(d.begin(), mid, d.end());
  return *mid;
}

std::optional<StaticInitializer::Result> StaticInitializer::addFrame(
    double stamp, const std::vector<Feature>& features) {
  EASY_BLOCK("Static start", profiler::colors::Purple);
  Frame frame{.stamp = stamp, .px = {}};
  frame.px.reserve(features.size());
  for (const auto& f : features)
    frame.px.emplace(f.id, Eigen::Vector2d(f.u_l, f.v_l));
  std::vector<double> depths;
  for (const auto& f : features)
    if (f.stereo && f.p_c.z() > 0.0) depths.push_back(f.p_c.z());
  if (!depths.empty()) {
    const auto mid = depths.begin() + static_cast<std::ptrdiff_t>(depths.size() / 2);
    std::nth_element(depths.begin(), mid, depths.end());
    frame.median_depth = *mid;
  }
  frames_.push_back(std::move(frame));
  // The window is [stamp − window, stamp]; keep one frame at or before its start
  const double t0 = stamp - params_.window;
  while (frames_.size() > 1 && frames_[1].stamp <= t0 + 1e-6)
    frames_.pop_front();

  status_ = Status::kWaiting;
  if (frames_.front().stamp > t0 + 1e-6) return std::nullopt;

  // ── Camera: nothing moved, over the window and from frame to frame ───────
  measured_ = Measured{};
  const double total = medianMotion(frames_.front(), frames_.back(), &measured_.features);
  if (measured_.features < params_.min_features) {
    status_ = Status::kFewFeatures;
    return std::nullopt;
  }
  double worst = total;
  for (std::size_t i = 1; i < frames_.size(); ++i)
    worst = std::max(worst, medianMotion(frames_[i - 1], frames_[i]));
  measured_.image_motion = worst;
  if (worst > params_.max_feature_motion) {
    status_ = Status::kImageMotion;
    return std::nullopt;
  }

  // ── IMU samples of the window, split into sub-windows of equal count ─────
  std::vector<const ImuData*> samples;
  for (const auto& m : imu_)
    if (m.timestamp > t0 && m.timestamp <= stamp) samples.push_back(&m);
  const auto k = static_cast<std::size_t>(params_.sub_windows);
  if (samples.size() < 4 * k ||
      samples.back()->timestamp - samples.front()->timestamp < 0.8 * params_.window)
    return std::nullopt;  // IMU not there yet
  const std::size_t per = samples.size() / k;
  const std::size_t used = per * k;
  Eigen::Vector3d a_mean = Eigen::Vector3d::Zero();
  Eigen::Vector3d w_mean = Eigen::Vector3d::Zero();
  std::vector<Eigen::Vector3d> a_sub(k, Eigen::Vector3d::Zero());
  std::vector<Eigen::Vector3d> w_sub(k, Eigen::Vector3d::Zero());
  for (std::size_t i = 0; i < used; ++i) {
    a_sub[i / per] += samples[i]->accel / static_cast<double>(per);
    w_sub[i / per] += samples[i]->gyro / static_cast<double>(per);
  }
  for (std::size_t j = 0; j < k; ++j) {
    a_mean += a_sub[j] / static_cast<double>(k);
    w_mean += w_sub[j] / static_cast<double>(k);
  }
  Eigen::Vector3d a_var = Eigen::Vector3d::Zero();  // variance of a sub-window mean
  Eigen::Vector3d w_var = Eigen::Vector3d::Zero();
  for (std::size_t j = 0; j < k; ++j) {
    a_var += (a_sub[j] - a_mean).cwiseAbs2() / static_cast<double>(k - 1);
    w_var += (w_sub[j] - w_mean).cwiseAbs2() / static_cast<double>(k - 1);
  }
  measured_.gyro_spread = std::sqrt(w_var.maxCoeff());
  measured_.accel_spread = std::sqrt(a_var.maxCoeff());
  measured_.accel_norm = a_mean.norm();
  if (measured_.gyro_spread > params_.max_gyro_spread ||
      measured_.accel_spread > params_.max_accel_spread) {
    status_ = Status::kImuMotion;
    return std::nullopt;
  }
  if (std::abs(a_mean.norm() - params_.gravity) > params_.max_gravity_error) {
    status_ = Status::kGravityNorm;
    return std::nullopt;
  }

  // Variance of the window mean: measured spread / k, at least the white noise σ²/T
  const double span = samples[used - 1]->timestamp - samples.front()->timestamp;
  const double a_floor = params_.sigma_accel * params_.sigma_accel / span;
  const double w_floor = params_.sigma_gyro * params_.sigma_gyro / span;
  const Eigen::Matrix3d C_a =
      (a_var / static_cast<double>(k)).cwiseMax(a_floor).asDiagonal().toDenseMatrix();
  const Eigen::Matrix3d C_g =
      (w_var / static_cast<double>(k)).cwiseMax(w_floor).asDiagonal().toDenseMatrix();

  // What the image test leaves open of the velocity, from the depth of what it looked at
  measured_.median_depth = frames_.back().median_depth;
  measured_.velocity_sigma = params_.velocity_sigma;
  if (params_.focal_px > 0.0 && measured_.median_depth > 0.0) {
    measured_.velocity_sigma =
        std::max(params_.velocity_sigma, measured_.median_depth * params_.max_feature_motion /
                                             (params_.focal_px * params_.window));
  }
  Result r = solve(a_mean, w_mean, C_a, C_g, measured_.velocity_sigma);
  r.stamp = stamp;
  status_ = Status::kAccepted;
  return r;
}

StaticInitializer::Result StaticInitializer::solve(const Eigen::Vector3d& accel_mean,
                                                   const Eigen::Vector3d& gyro_mean,
                                                   const Eigen::Matrix3d& C_a,
                                                   const Eigen::Matrix3d& C_g,
                                                   double velocity_sigma) const {
  if (velocity_sigma < 0.0) velocity_sigma = params_.velocity_sigma;
  Result r;
  r.x0 = prior_;
  const Eigen::Matrix3d Ta = Eigen::Matrix3d::Identity() + ImuPropagator::accelMatrix(prior_.d_a);
  const Eigen::Vector3d z = (Ta * (accel_mean - prior_.b_a)).normalized();
  // R ẑ = e_z with the smallest rotation: yaw is not observed and is fixed by this choice
  r.x0.T_wb = Sophus::SE3d(math::rotationToVertical(z), Eigen::Vector3d::Zero());
  r.x0.v.setZero();
  r.x0.b_g = gyro_mean;

  // Error-state order: [δp, δv, δθ, δb_g, δb_a, δs_g]
  const double g = params_.gravity;
  const Eigen::Matrix3d Z = math::skew(z);
  const Eigen::Matrix3d P_ba =
      Eigen::Matrix3d::Identity() * (params_.accel_bias_sigma * params_.accel_bias_sigma);
  const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
  // ẑ is built from Ta (ā − b_a0), so the errors enter as Ta (δb_a + n̄_a):
  //   δθ⊥ = Z Ta (δb_a + n̄_a) / g
  const Eigen::Matrix3d J = Z * Ta / g;
  ImuMat P = ImuMat::Zero();
  P.block<3, 3>(0, 0) = I3 * params_.position_var;
  P.block<3, 3>(3, 3) = I3 * (velocity_sigma * velocity_sigma);
  // Yaw is the rotation about ẑ in the body frame: its variance does not touch the tilt
  P.block<3, 3>(6, 6) = J * (P_ba + C_a) * J.transpose() + params_.yaw_var * z * z.transpose();
  P.block<3, 3>(6, 12) = J * P_ba;
  P.block<3, 3>(12, 6) = P.block<3, 3>(6, 12).transpose();
  P.block<3, 3>(9, 9) = C_g + I3 * (kEarthRate * kEarthRate);
  P.block<3, 3>(12, 12) = P_ba;
  P.block<3, 3>(15, 15) = I3 * params_.gyro_scale_var;
  r.P0 = P;
  r.tilt_sigma = std::sqrt((P_ba(0, 0) + C_a.diagonal().maxCoeff()) / (g * g));
  return r;
}

void HeldInitializer::addImu(const ImuData& imu) {
  imu_.push_back(imu);
  while (imu.timestamp - imu_.front().timestamp > params_.window)
    imu_.pop_front();
}

std::optional<StaticInitializer::Result> HeldInitializer::solve() const {
  if (imu_.size() < 2) return std::nullopt;
  const double span = imu_.back().timestamp - imu_.front().timestamp;
  if (span < params_.min_window) return std::nullopt;

  // Backwards from the last reading, whose body frame is the reference
  const Eigen::Matrix3d Tg =
      Eigen::Matrix3d::Identity() + ImuPropagator::gyroMatrix(prior_.s_g, prior_.m_g);
  Sophus::SO3d R;
  Eigen::Vector3d sum = imu_.back().accel;
  for (std::size_t i = imu_.size() - 1; i > 0; --i) {
    const double dt = imu_[i].timestamp - imu_[i - 1].timestamp;
    const Eigen::Vector3d w = Tg * (0.5 * (imu_[i].gyro + imu_[i - 1].gyro) - prior_.b_g);
    R = R * Sophus::SO3d::exp(-dt * w);
    sum += R * imu_[i - 1].accel;
  }
  const Eigen::Vector3d mean = sum / static_cast<double>(imu_.size());
  const double sigma_a = params_.velocity_sigma / span;
  const double sigma_norm = std::hypot(sigma_a, params_.common.accel_bias_sigma);
  if (std::abs(mean.norm() - params_.common.gravity) > 3.0 * sigma_norm) return std::nullopt;

  const double sigma_g = params_.gyro_bias_sigma;
  auto result =
      solver_.solve(mean, prior_.b_g, Eigen::Matrix3d::Identity() * (sigma_a * sigma_a),
                    Eigen::Matrix3d::Identity() * (sigma_g * sigma_g), params_.velocity_sigma);
  result.stamp = imu_.back().timestamp;
  return result;
}

}  // namespace ekf_vio
