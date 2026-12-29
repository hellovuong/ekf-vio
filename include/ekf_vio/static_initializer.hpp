// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/types.hpp"

#include <deque>
#include <optional>
#include <unordered_map>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  StaticInitializer — initial IMU state and covariance from a window at rest.
//
//  At rest the corrected readings are  a = g Rᵀe_z  and  ω = 0, so with the means ā, ω̄ of
//  the window:
//
//    ẑ   = (I + D_a)(ā − b_a0) / ‖·‖      gravity axis in the body frame (b_a0: prior bias)
//    R   : R ẑ = e_z, smallest rotation     (yaw is free; position is zero)
//    b_g = ω̄                               (exact for any gyro scale and misalignment)
//    v   = 0,  b_a = b_a0
//
//  "At rest" is what the image test can tell: a sideways velocity v moves a feature at depth Z
//  by f v T / Z pixels over the window T, so the test with threshold m px leaves
//  |v| ≤ Z m / (f T) open.  That, with the median stereo depth, is the least σ of v.
//
//  Covariance, with R_true = R̂ Exp(δθ) and Z = [ẑ]×: the accelerometer equation gives
//  Z δθ = −(δb_a + n̄_a)/g, so the tilt error is a function of the accel-bias error,
//
//    δθ⊥  = Z (δb_a + n̄_a) / g
//    P_θθ = Z (P_ba + C_a) Zᵀ / g²  + σ_yaw² ẑẑᵀ,   P_θ,ba = Z P_ba / g
//
//  (with accel intrinsics, Z (I + D_a) in place of Z)
//
//  and P0 is not diagonal: tilt and horizontal accel bias are fully correlated until
//  motion separates them.  The accel-bias prior dominates (0.1 m/s² → 0.58°).
//
//  C_a and C_g are the variances of the window means.  They are measured from the spread of
//  ten sub-window means (9 degrees of freedom), not taken from the noise densities: a platform at
//  rest can vibrate (EuRoC with the rotors on: accel sample σ up to 1.1 m/s², 40 × the white
//  noise), and the vibration is not white.  The densities give a lower bound.
//
//  Rest is detected by the camera and confirmed by the IMU:
//    - median displacement of the tracked features below a threshold, first to last frame
//      and frame to frame (constant velocity is invisible to the IMU);
//    - spread of the sub-window means of gyro and accel below thresholds;
//    - ‖ā‖ within a tolerance of g.
//  The sample variance of the IMU is not tested, for the reason above.
// ===========================================================================
class StaticInitializer {
 public:
  struct Params {
    double window = 1.0;              // s, length of the rest window
    int sub_windows = 10;             // sub-windows for the spread of the means, at least 2
    double max_gyro_spread = 0.02;    // rad/s, σ of the sub-window gyro means, per axis
    double max_accel_spread = 0.15;   // m/s², σ of the sub-window accel means, per axis
    double max_gravity_error = 0.5;   // m/s², |‖ā‖ − g|
    double max_feature_motion = 1.0;  // px, median displacement of the tracked features
    int min_features = 10;            // features tracked through the window
    double velocity_sigma = 0.02;     // m/s, residual velocity the image test leaves open, at least
    // The image test passes a sideways velocity up to  Z · max_feature_motion / (f · window)
    // for features at depth Z, so the velocity σ is at least that, with Z the median stereo
    // depth of the last frame (0.02 m/s is what it comes to at 9 m for f = 458 px).  0: off.
    double focal_px = 0.0;
    double accel_bias_sigma = 0.1;   // m/s², prior σ of the accel bias, per axis
    double gravity = GRAVITY;        // m/s²
    double sigma_gyro = 1.6968e-4;   // rad/s/√Hz, lower bound of C_g
    double sigma_accel = 2.0000e-3;  // m/s²/√Hz, lower bound of C_a
    // Variances of the states the window does not observe: position and yaw (gauge) and
    // gyro scale.
    double position_var = 1.0e-6;
    double yaw_var = 1.0e-6;
    double gyro_scale_var = 2.5e-5;
  };

  struct Result {
    ImuState x0;
    ImuMat P0;
    double stamp = 0.0;       // time of the state: the last frame of the window
    double tilt_sigma = 0.0;  // rad, 1σ of the tilt per axis (for logging)
  };

  // Why the last window was not accepted
  enum class Status : std::uint8_t {
    kWaiting,      // window not full yet
    kFewFeatures,  // too few features tracked through the window
    kImageMotion,  // the features moved
    kImuMotion,    // the means of the IMU readings changed within the window
    kGravityNorm,  // ‖ā‖ far from g
    kAccepted,
  };

  // `prior` gives the values the window does not observe: accel bias, gyro scale and the IMU
  // intrinsics.
  explicit StaticInitializer(const Params& params, ImuState prior = ImuState{});

  void addImu(const ImuData& imu);
  // Features of the frame at `stamp` (left pixels, by id).  Returns the initial state once
  // the window ending at this frame is at rest.
  std::optional<Result> addFrame(double stamp, const std::vector<Feature>& features);

  [[nodiscard]] Status status() const { return status_; }
  // What the last window measured (for logs and for choosing the thresholds)
  struct Measured {
    int features = 0;             // tracked from the first to the last frame of the window
    double image_motion = 0.0;    // px, largest median displacement (window and frame to frame)
    double gyro_spread = 0.0;     // rad/s, largest σ of the sub-window means
    double accel_spread = 0.0;    // m/s²
    double accel_norm = 0.0;      // m/s², ‖ā‖
    double median_depth = 0.0;    // m, of the features with a stereo depth (0: none)
    double velocity_sigma = 0.0;  // m/s, as used for P0
  };
  [[nodiscard]] const Measured& measured() const { return measured_; }

  // The estimate from the means of a window that is known to be at rest.  C_a and C_g are the
  // covariances of the means.
  [[nodiscard]] Result solve(const Eigen::Vector3d& accel_mean, const Eigen::Vector3d& gyro_mean,
                             const Eigen::Matrix3d& C_a, const Eigen::Matrix3d& C_g,
                             double velocity_sigma = -1.0) const;  // negative: Params

 private:
  struct Frame {
    double stamp;
    std::unordered_map<int, Eigen::Vector2d> px;
    double median_depth = 0.0;
  };
  // Median displacement of the features two frames share (−1 with none) and their number
  [[nodiscard]] static double medianMotion(const Frame& a, const Frame& b, int* common = nullptr);

  Params params_;
  ImuState prior_;
  std::deque<ImuData> imu_;
  std::deque<Frame> frames_;
  Status status_ = Status::kWaiting;
  Measured measured_;
};

// ===========================================================================
//  HeldInitializer — first state of a device that is held nearly still before the first image.
//
//  It needs no features: only the IMU readings of the last T ≤ `window` seconds.  With R_i the
//  attitude at reading i relative to the last one, from the gyro, the mean of the specific force is
//
//    f̄ = mean( R_i a_i ) = Rᵀ( g e_z + Δv/T ) + b_a
//
//  where Δv is the change of the velocity over the window.  A device that is held still has a Δv
//  of the size of its velocity, σ_v, so f̄ gives the gravity axis as in StaticInitializer with
//
//    C_a = (σ_v/T)² I ,     tilt σ ≈ σ_v/(g T) and the part of the accel bias
//
//  The same model bounds the size of f̄: refused if |‖f̄‖ − g| > 3 √(σ_v²/T² + σ_ba²).
//  (σ_v = 0.2 m/s, T = 0.75 s: 1.6°).  The hands turn the device, so the mean of the gyro is not
//  its bias: b_g stays at the prior, with the prior σ.  The correlation of the velocity and the
//  tilt through Δv is left out.
// ===========================================================================
class HeldInitializer {
 public:
  struct Params {
    double window = 1.5;            // s, longest stretch of readings
    double min_window = 0.3;        // s, wait for at least this much
    double velocity_sigma = 0.2;    // m/s, σ_v
    double gyro_bias_sigma = 0.01;  // rad/s
    // Gravity and the variances of accel bias, gyro scale, position and yaw
    StaticInitializer::Params common;
  };
  explicit HeldInitializer(const Params& params, ImuState prior = ImuState{})
      : params_(params), solver_(params.common, prior), prior_(std::move(prior)) {}

  void addImu(const ImuData& imu);
  // State at the last reading, without a value until the readings span min_window and their mean
  // has the size of gravity
  [[nodiscard]] std::optional<StaticInitializer::Result> solve() const;

 private:
  Params params_;
  StaticInitializer solver_;
  ImuState prior_;
  std::deque<ImuData> imu_;
};

}  // namespace ekf_vio
