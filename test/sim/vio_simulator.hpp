// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// ===========================================================================
//  Synthetic stereo-inertial simulator for consistency (NEES) testing.
//
//  Ground truth is an analytic, smooth trajectory, so every quantity the
//  filter needs (p, v, a, R, ω) is known exactly at any time:
//
//    p(t) = [A_x cos(w_x t), A_y sin(w_y t), h + A_z sin(w_z t)]
//    R(t) = Rz(ψ(t)) Ry(θ(t)) Rx(φ(t))   with ψ, θ, φ sums of sinusoids
//
//  IMU (continuous-time noise model, discretised at rate 1/dt):
//    ω_m = ω_b / (1 + s_g) + b_g + n_g,    n_g ~ N(0, σ_g² / dt)
//    a_m = Rᵀ(a_w − g) + b_a + n_a,  n_a ~ N(0, σ_a² / dt)
//    b_g ← b_g + N(0, σ_bg² dt),   b_a ← b_a + N(0, σ_ba² dt)
//
//  Camera: ideal stereo, landmarks scattered on a cylinder wall around
//  the trajectory.  Each visible landmark yields a Feature with noisy
//  (u_l, v_l, u_r, v_r), each with its own noise, and p_c triangulated from the noisy pixels —
//  the same contract as StereoTracker.  Feature ids are landmark indices, so
//  tracks persist naturally while a landmark stays in view.
// ===========================================================================

#include "ekf_vio/camera_model.hpp"
#include "ekf_vio/imu_propagator.hpp"
#include "ekf_vio/math_utils.hpp"
#include "ekf_vio/msckf_math.hpp"
#include "ekf_vio/types.hpp"

#include "stereo_camera.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace ekf_vio::sim {

struct TruthSample {
  double t = 0.0;
  ImuState x;  // true nominal state (biases included)
};

// Trajectory shape.  kDefault: the sinusoids above.  kRich: the same with larger pitch and roll
// (0.35, 0.4 rad), which excites all rotation axes.  kYawOnly: no pitch or roll, so every rotation
// is about the world z axis.  kConstantVelocity: constant linear velocity, constant attitude.
enum class Motion : std::uint8_t { kDefault, kRich, kYawOnly, kConstantVelocity };

struct SimConfig {
  Motion motion = Motion::kDefault;
  double imu_rate = 200.0;  // Hz
  double cam_rate = 20.0;   // Hz
  double duration = 30.0;   // s

  // IMU noise (continuous-time densities, EuRoC-like)
  double sigma_gyro = 1.6968e-4;
  double sigma_accel = 2.0e-3;
  double sigma_gyro_bias = 1.9393e-5;
  double sigma_accel_bias = 3.0e-5;

  double sigma_pixel = 1.0;  // px, applied to u_l, v_l, u_r independently

  Eigen::Vector3d gyro_scale = Eigen::Vector3d::Zero();  // s_g, constant
  // IMU intrinsics (see ImuState): off-diagonal gyro and lower-triangular accel entries
  Eigen::Matrix<double, 6, 1> gyro_misalign = Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> accel_matrix = Eigen::Matrix<double, 6, 1>::Zero();
  // IMU temperature T(t) = temperature_start + temperature_rate t [°C]; NaN start = the readings
  // carry no temperature.  The accel bias moves with it: b_a + (T(t) − T(0)) accel_temp_slope.
  double temperature_start = std::numeric_limits<double>::quiet_NaN();
  double temperature_rate = 0.0;                               // K/s
  Eigen::Vector3d accel_temp_slope = Eigen::Vector3d::Zero();  // m/s²/K

  // Landmarks on a cylinder wall: radius, height range, count
  double wall_radius = 6.0;
  double wall_z_min = -1.0;
  double wall_z_max = 4.0;
  int num_landmarks = 800;

  // Image bounds and depth limits for visibility
  int width = 752;
  int height = 480;
  double min_depth = 0.5;
  double max_depth = 15.0;
};

// EuRoC-like ideal stereo rig.  Camera looks along body +x:
//   cam z = body x, cam x = −body y, cam y = −body z.
inline StereoCamera defaultCamera() {
  StereoCamera cam{};
  cam.fx = 458.0;
  cam.fy = 458.0;
  cam.cx = 376.0;
  cam.cy = 240.0;
  cam.baseline = 0.11;
  Eigen::Matrix3d R_cb;
  R_cb << 0, -1, 0,  //
      0, 0, -1,      //
      1, 0, 0;
  cam.T_cam_imu = Sophus::SE3d(R_cb, Eigen::Vector3d(0.02, -0.06, 0.01));
  return cam;
}

// The default camera's pair to the front and single cameras of the same kind that look to the
// left, back and right: a unit of each kind, without overlap between the units.
inline CameraRig multiCameraRig(bool stereo_front = true) {
  const StereoCamera cam = defaultCamera();
  const StereoRig front = cam;
  const SimConfig image;
  const CameraModel camera(front.cam0.type(), front.cam0.intrinsics(), image.width, image.height);
  CameraRig rig;
  for (int k = 0; k < 4; ++k) {
    // Camera k is camera 0 turned by k · 90° about the body z axis
    const Sophus::SE3d turn(Sophus::SO3d::rotZ(0.5 * M_PI * k), Eigen::Vector3d::Zero());
    rig.units.push_back(StereoRig::single(camera, front.T_c0_i * turn.inverse()));
  }
  if (stereo_front) rig.units.front() = front;
  return rig;
}

class VioSimulator {
 public:
  VioSimulator(const SimConfig& cfg, StereoCamera cam, unsigned seed)
      : cfg_(cfg), cam_(std::move(cam)), rng_(seed) {
    // Landmarks: fixed layout (seed-independent) so runs differ only in noise.
    std::mt19937 lm_rng(12345U);
    std::uniform_real_distribution<double> ang(-M_PI, M_PI);
    std::uniform_real_distribution<double> zz(cfg_.wall_z_min, cfg_.wall_z_max);
    std::uniform_real_distribution<double> dr(-0.5, 0.5);
    landmarks_.reserve(static_cast<std::size_t>(cfg_.num_landmarks));
    for (int i = 0; i < cfg_.num_landmarks; ++i) {
      const double a = ang(lm_rng);
      const double r = cfg_.wall_radius + dr(lm_rng);
      landmarks_.emplace_back(r * std::cos(a), r * std::sin(a), zz(lm_rng));
    }

    // Initial biases drawn once per run (small, like a calibrated IMU)
    std::normal_distribution<double> nb(0.0, 1.0);
    b_g_ = Eigen::Vector3d(nb(rng_), nb(rng_), nb(rng_)) * 2e-3;
    b_a_ = Eigen::Vector3d(nb(rng_), nb(rng_), nb(rng_)) * 2e-2;
  }

  const SimConfig& config() const { return cfg_; }
  const StereoCamera& camera() const { return cam_; }
  const std::vector<Eigen::Vector3d>& landmarks() const { return landmarks_; }
  double imuDt() const { return 1.0 / cfg_.imu_rate; }

  // ---- Analytic trajectory ------------------------------------------------
  [[nodiscard]] Eigen::Vector3d position(double t) const {
    if (cfg_.motion == Motion::kConstantVelocity) return kP0 + (t * kV0);
    return {kAx * std::cos(kWx * t), kAy * std::sin(kWy * t), kH + (kAz * std::sin(kWz * t))};
  }
  [[nodiscard]] Eigen::Vector3d velocity(double t) const {
    if (cfg_.motion == Motion::kConstantVelocity) return kV0;
    return {-kAx * kWx * std::sin(kWx * t), kAy * kWy * std::cos(kWy * t),
            kAz * kWz * std::cos(kWz * t)};
  }
  [[nodiscard]] Eigen::Vector3d acceleration(double t) const {
    if (cfg_.motion == Motion::kConstantVelocity) return Eigen::Vector3d::Zero();
    return {-kAx * kWx * kWx * std::cos(kWx * t), -kAy * kWy * kWy * std::sin(kWy * t),
            -kAz * kWz * kWz * std::sin(kWz * t)};
  }
  [[nodiscard]] Sophus::SO3d rotation(double t) const {
    if (cfg_.motion == Motion::kConstantVelocity) return Sophus::SO3d::rotZ(0.3);
    const double yaw = 0.8 * t + (0.3 * std::sin(0.7 * t));
    double pitch = 0.10 * std::sin(1.1 * t);
    double roll = 0.12 * std::sin(0.9 * t + 0.4);
    if (cfg_.motion == Motion::kYawOnly) pitch = roll = 0.0;
    if (cfg_.motion == Motion::kRich) {
      pitch = 0.35 * std::sin(1.1 * t);
      roll = 0.40 * std::sin(0.9 * t + 0.4);
    }
    return Sophus::SO3d::rotZ(yaw) * Sophus::SO3d::rotY(pitch) * Sophus::SO3d::rotX(roll);
  }
  // Body-frame angular velocity: ω_b = Log(R(t−h)ᵀ R(t+h)) / 2h  (O(h²))
  [[nodiscard]] Eigen::Vector3d omegaBody(double t) const {
    constexpr double h = 1e-5;
    return (rotation(t - h).inverse() * rotation(t + h)).log() / (2.0 * h);
  }

  // True state at time t with the run's current bias values.  Call before
  // imu(t), which advances the biases by one random-walk step.
  ImuState truth(double t) const {
    ImuState x;
    x.T_wb = Sophus::SE3d(rotation(t), position(t));
    x.v = velocity(t);
    x.b_g = b_g_;
    x.b_a = b_a_;
    x.s_g = cfg_.gyro_scale;
    x.m_g = cfg_.gyro_misalign;
    x.d_a = cfg_.accel_matrix;
    x.k_a = cfg_.accel_temp_slope;
    return x;
  }

  // ---- IMU ----------------------------------------------------------------
  // Measurement at time t with the current biases, then advance the biases
  // by one random-walk step of length dt.
  ImuData imu(double t) {
    const double dt = imuDt();
    std::normal_distribution<double> n(0.0, 1.0);
    const Eigen::Vector3d ng(n(rng_), n(rng_), n(rng_));
    const Eigen::Vector3d na(n(rng_), n(rng_), n(rng_));
    ImuData m;
    m.timestamp = t;
    // ω = (I + D_g)(ω_m − b_g),  a = (I + D_a)(a_m − b_a)  solved for the readings
    const Eigen::Matrix3d Tg = Eigen::Matrix3d::Identity() +
                               ImuPropagator::gyroMatrix(cfg_.gyro_scale, cfg_.gyro_misalign);
    const Eigen::Matrix3d Ta =
        Eigen::Matrix3d::Identity() + ImuPropagator::accelMatrix(cfg_.accel_matrix);
    m.gyro = Tg.lu().solve(omegaBody(t)) + b_g_ + (ng * cfg_.sigma_gyro / std::sqrt(dt));
    m.accel = Ta.lu().solve(rotation(t).inverse() *
                            (acceleration(t) - Eigen::Vector3d(0.0, 0.0, -GRAVITY))) +
              b_a_ + (na * cfg_.sigma_accel / std::sqrt(dt));
    if (std::isfinite(cfg_.temperature_start)) {
      m.temperature = cfg_.temperature_start + (cfg_.temperature_rate * t);
      m.accel += cfg_.temperature_rate * t * cfg_.accel_temp_slope;
    }
    const Eigen::Vector3d wg(n(rng_), n(rng_), n(rng_));
    const Eigen::Vector3d wa(n(rng_), n(rng_), n(rng_));
    b_g_ += wg * cfg_.sigma_gyro_bias * std::sqrt(dt);
    b_a_ += wa * cfg_.sigma_accel_bias * std::sqrt(dt);
    return m;
  }

  // ---- Camera rig with calibration errors -----------------------------------
  // Features of the images stamped t_stamp, exposed at t_stamp + time_offset, seen through the
  // true cameras `truth` (which may differ from the rig the filter is given).  Each pixel gets its
  // own noise; p_c is the true point in the left camera (a triangulation seed only).  A unit with a
  // right camera gives stereo features only.  A landmark has another id in each unit.
  std::vector<Feature> rigFeatures(double t_stamp, const CameraRig& truth, double time_offset) {
    std::normal_distribution<double> n(0.0, cfg_.sigma_pixel);
    const double t = t_stamp + time_offset;
    const Sophus::SE3d T_wb(rotation(t), position(t));
    const auto inside = [&](double u, double v) {
      return u >= 0 && u < cfg_.width && v >= 0 && v < cfg_.height;
    };
    std::vector<Feature> out;
    for (int unit = 0; unit < truth.size(); ++unit) {
      const StereoRig& cameras = truth.unit(unit);
      for (std::size_t i = 0; i < landmarks_.size(); ++i) {
        const Eigen::Vector3d p_c = cameras.T_c0_i * (T_wb.inverse() * landmarks_[i]);
        if (p_c.z() < cfg_.min_depth || p_c.z() > cfg_.max_depth) continue;
        Eigen::Vector4d z;
        if (!msckf::projectRig(cameras, T_wb, landmarks_[i], cameras.has_right, z)) continue;
        // Rolling shutter: the row of the point and its exposure time depend on each other
        bool visible = true;
        for (int it = 0; visible && cameras.readout != 0.0 && it < 5; ++it) {
          const double t_row = t + cameras.rowTime(z(1));
          visible = msckf::projectRig(cameras, {rotation(t_row), position(t_row)}, landmarks_[i],
                                      cameras.has_right, z);
        }
        if (!visible) continue;
        if (!inside(z(0), z(1)) || (cameras.has_right && !inside(z(2), z(3)))) continue;
        Feature f{};
        f.id = (static_cast<int>(i) * truth.size()) + unit;
        f.unit = unit;
        f.stereo = cameras.has_right;
        f.u_l = z(0) + n(rng_);
        f.v_l = z(1) + n(rng_);
        if (f.stereo) {
          f.u_r = z(2) + n(rng_);
          f.v_r = z(3) + n(rng_);
        }
        f.p_c = p_c;
        out.push_back(f);
      }
    }
    return out;
  }

  // ---- Camera -------------------------------------------------------------
  std::vector<Feature> stereoFeatures(double t) {
    std::normal_distribution<double> n(0.0, cfg_.sigma_pixel);
    const Sophus::SE3d T_cw = cam_.T_cam_imu * Sophus::SE3d(rotation(t), position(t)).inverse();
    std::vector<Feature> out;
    for (std::size_t i = 0; i < landmarks_.size(); ++i) {
      const Eigen::Vector3d p_c = T_cw * landmarks_[i];
      if (p_c.z() < cfg_.min_depth || p_c.z() > cfg_.max_depth) continue;
      const double u_l = (cam_.fx * p_c.x() / p_c.z()) + cam_.cx;
      const double v_l = (cam_.fy * p_c.y() / p_c.z()) + cam_.cy;
      const double u_r = (cam_.fx * (p_c.x() - cam_.baseline) / p_c.z()) + cam_.cx;
      if (u_l < 0 || u_l >= cfg_.width || v_l < 0 || v_l >= cfg_.height) continue;
      if (u_r < 0 || u_r >= cfg_.width) continue;

      Feature f;
      f.id = static_cast<int>(i);
      f.u_l = u_l + n(rng_);
      f.v_l = v_l + n(rng_);
      f.u_r = u_r + n(rng_);
      f.v_r = v_l + n(rng_);  // rectified: same row, independent noise
      const double disp = f.u_l - f.u_r;
      if (disp < 0.5) continue;
      const double z = cam_.fx * cam_.baseline / disp;
      f.p_c = Eigen::Vector3d((f.u_l - cam_.cx) * z / cam_.fx, (f.v_l - cam_.cy) * z / cam_.fy, z);
      out.push_back(f);
    }
    return out;
  }

 private:
  static constexpr double kAx = 2.0, kAy = 1.5, kAz = 0.4, kH = 1.5;
  static constexpr double kWx = 0.5, kWy = 0.5, kWz = 0.9;
  inline static const Eigen::Vector3d kP0{-1.5, -0.5, 1.5};
  inline static const Eigen::Vector3d kV0{0.1, 0.04, 0.0};

  SimConfig cfg_;
  StereoCamera cam_;
  std::mt19937 rng_;
  std::vector<Eigen::Vector3d> landmarks_;
  Eigen::Vector3d b_g_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d b_a_ = Eigen::Vector3d::Zero();
};

// ---- Error and NEES helpers ------------------------------------------------
// Error-state convention: δp = p − p̂, δθ = Log(R̂ᵀ R), δv = v − v̂, δb = b − b̂
inline ImuVec errorState(const ImuState& est, const ImuState& truth) {
  ImuVec e;
  e.segment<3>(0) = truth.T_wb.translation() - est.T_wb.translation();
  e.segment<3>(3) = truth.v - est.v;
  e.segment<3>(6) = (est.T_wb.so3().inverse() * truth.T_wb.so3()).log();
  e.segment<3>(9) = truth.b_g - est.b_g;
  e.segment<3>(12) = truth.b_a - est.b_a;
  e.segment<3>(15) = truth.s_g - est.s_g;
  return e;
}

// NEES of the sub-block [start, start+n) of the error state
inline double nees(const ImuVec& e, const ImuMat& P, int start, int n) {
  const Eigen::VectorXd es = e.segment(start, n);
  const Eigen::MatrixXd Ps = P.block(start, start, n, n);
  return es.dot(Ps.ldlt().solve(es));
}

}  // namespace ekf_vio::sim
