// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/imu_preintegration.hpp"
#include "ekf_vio/imu_propagator.hpp"
#include "ekf_vio/types.hpp"

#include <optional>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  Auxiliary IMUs: further IMUs on the same rigid body as the base IMU, which
//  alone propagates the filter (docs/ekf_vio_math.md §23).
//
//  Between two filter times i and j the readings of an auxiliary IMU are
//  preintegrated into (ΔR, Δv, Δp).  With its pose in the base IMU
//  X = (R_x, l), the corrected base rate ω and T = t_j − t_i, the base states
//  predict the same quantities:
//
//    ΔR̂ = R_xᵀ R_iᵀ R_j R_x
//    Δv̂ = R_xᵀ [ R_iᵀ (v_j + R_j (ω_j × l) − v_i − g T) − ω_i × l ]
//    Δp̂ = R_xᵀ [ R_iᵀ (p_j + R_j l − p_i − v_i T − ½ g T²) − l − (ω_i × l) T ]
//
//  The 9 differences are one measurement of the relative motion.  Neither
//  the global position nor the yaw enters, so H N = 0.
// ===========================================================================
struct AuxiliaryImuParams {
  ImuPropagator::NoiseParams noise;  // gravity is not used
  Sophus::SE3d T_base_aux;           // aux → base IMU
  double time_offset = 0.0;          // s: stamp + time_offset = base IMU time
  // Prior standard deviations.  The biases start at zero and the base IMU gives them within a few
  // frames, so their priors cover what a MEMS IMU can have: with one that is too tight the χ² gate
  // rejects the IMU for good.
  double sigma_theta = 0.01;        // rad
  double sigma_p = 5e-3;            // m
  double sigma_time_offset = 1e-3;  // s
  double sigma_gyro_bias = 0.1;     // rad/s
  double sigma_accel_bias = 0.5;    // m/s²
  double sigma_gyro_scale = 5e-3;
};

// Error states of one auxiliary IMU: rotation on the right, the rest additive
struct AuxiliaryLayout {
  static constexpr int kGyroBias = 0;
  static constexpr int kAccelBias = 3;
  static constexpr int kGyroScale = 6;
  static constexpr int kTheta = 9;
  static constexpr int kP = 12;
  static constexpr int kTimeOffset = 15;
  static constexpr int kDim = 16;
};

// Current estimate of one auxiliary IMU
struct AuxiliaryImuState {
  Eigen::Vector3d b_g = Eigen::Vector3d::Zero();
  Eigen::Vector3d b_a = Eigen::Vector3d::Zero();
  Eigen::Vector3d s_g = Eigen::Vector3d::Zero();
  Sophus::SE3d T_base_aux;
  double time_offset = 0.0;
};

// Readings of one auxiliary IMU over an interval of the filter
struct AuxiliaryInterval {
  ImuPreintegration delta;  // at the biases and scale of the current estimate
  // ∂(Δp, Δv, Δθ)/∂t_a, from the same interval shifted in time
  Eigen::Matrix<double, 9, 1> d_time_offset = Eigen::Matrix<double, 9, 1>::Zero();
};

// Base IMU at one end of the interval
struct AuxiliaryEnd {
  ImuState value;  // p, v, R; the current estimate
  ImuState first;  // the first estimate, where the Jacobians on p, v, θ are evaluated
  Eigen::Vector3d omega = Eigen::Vector3d::Zero();  // corrected body rate
  // A second estimate of the rate, for the Jacobian on the lever arm: its noise is independent of
  // that of `omega`, because the same noisy rate in the residual and in the Jacobian pulls the
  // lever arm towards zero.  Only the change from i to j is used, so it may lag.
  Eigen::Vector3d omega_past = Eigen::Vector3d::Zero();
};

// Innovation (measured − predicted, order p, v, θ) and its Jacobians
struct AuxiliaryResidual {
  Eigen::Matrix<double, 9, 1> r;
  Eigen::Matrix<double, 9, 9> H_i, H_j;    // on (p, v, θ) of the ends
  Eigen::Matrix<double, 9, 3> H_wi, H_wj;  // on the base rates ω_i, ω_j
  Eigen::Matrix<double, 9, AuxiliaryLayout::kDim> H_aux;
};
[[nodiscard]] AuxiliaryResidual auxiliaryResidual(const AuxiliaryEnd& i, const AuxiliaryEnd& j,
                                                  const AuxiliaryImuState& aux,
                                                  const AuxiliaryInterval& interval,
                                                  const Eigen::Vector3d& gravity);

// Buffers the readings of one auxiliary IMU and preintegrates them between filter times.
class AuxiliaryImuBuffer {
 public:
  explicit AuxiliaryImuBuffer(const ImuPropagator::NoiseParams& noise) : noise_(noise) {}

  // Readings in time order, stamped with the clock of the auxiliary IMU
  void add(const ImuData& imu);
  // The interval [t0, t1] of the base clock.  No value if the readings do not cover it, or leave
  // a gap.
  [[nodiscard]] std::optional<AuxiliaryInterval> between(double t0, double t1,
                                                         const AuxiliaryImuState& state) const;
  // Forget the readings that no interval from t0 on needs
  void dropBefore(double t0, const AuxiliaryImuState& state);

 private:
  static constexpr double kShift = 5e-4;  // s, half the step of the derivative by the time offset
  ImuPropagator::NoiseParams noise_;
  std::vector<ImuData> readings_;
};

}  // namespace ekf_vio
