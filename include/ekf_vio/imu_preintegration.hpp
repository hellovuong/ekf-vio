// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/imu_propagator.hpp"
#include "ekf_vio/types.hpp"

#include <optional>
#include <span>

namespace ekf_vio {

// ===========================================================================
//  Preintegrated IMU readings between two times i and j (Forster et al., RSS 2015):
//
//    R_j = R_i ΔR
//    v_j = v_i + g Δt + R_i Δv
//    p_j = p_i + v_i Δt + ½ g Δt² + R_i Δp
//
//  ΔR, Δv, Δp depend on the readings and on the biases only, not on the state at i or on
//  gravity.  A solver that changes v_i, g or R_i therefore never integrates again.
//
//  They are the end state of the filter's own ImuPropagator started at (R = I, v = 0, p = 0)
//  with gravity switched off: the same RK4 on interpolated readings and the same IMU
//  intrinsics model.  The paper's discrete model holds each reading for one sample (Euler);
//  on a handheld trajectory at 200 Hz that costs 0.3° of rotation in 1 s, 30 × the gyro noise.
//
//  From the chained transition Φ and noise Q of that run, with the filter's error-state
//  order [δp, δv, δθ, δb_g, δb_a, δs_g] and ΔR_true = ΔR Exp(δθ):
//
//    J   = Φ[p v θ ; b_g b_a]        ∂(Δp, Δv, Δθ)/∂(b_g, b_a) at the linearisation biases
//    cov = Q[p v θ ; p v θ]          covariance of (Δp, Δv, Δθ) from the IMU noise
//
//  A bias change δb = b − b̄ is applied to first order (corrected()):
//    ΔR(b) = ΔR Exp(J_θ δb),   Δv(b) = Δv + J_v δb,   Δp(b) = Δp + J_p δb
// ===========================================================================
struct ImuPreintegration {
  using Jacobian = Eigen::Matrix<double, 9, 6>;    // rows p, v, θ; columns b_g, b_a
  using Covariance = Eigen::Matrix<double, 9, 9>;  // order p, v, θ

  double dt = 0.0;
  Sophus::SO3d dR;
  Eigen::Vector3d dv = Eigen::Vector3d::Zero();
  Eigen::Vector3d dp = Eigen::Vector3d::Zero();
  Jacobian J = Jacobian::Zero();
  Eigen::Matrix<double, 9, 3> J_s = Eigen::Matrix<double, 9, 3>::Zero();  // on the gyro scale s_g
  Covariance cov = Covariance::Zero();
  Eigen::Vector3d b_g = Eigen::Vector3d::Zero();  // linearisation biases b̄
  Eigen::Vector3d b_a = Eigen::Vector3d::Zero();

  struct Deltas {
    Sophus::SO3d dR;
    Eigen::Vector3d dv, dp;
  };
  // The deltas at other biases, to first order
  [[nodiscard]] Deltas corrected(const Eigen::Vector3d& bg, const Eigen::Vector3d& ba) const;
};

class ImuPreintegrator {
 public:
  // `bias` gives the linearisation biases and the IMU intrinsics (s_g, m_g, d_a); its pose and
  // velocity are not used.
  ImuPreintegrator(const ImuPropagator::NoiseParams& noise, ImuState bias);

  // Start an interval at the reading `first` (its timestamp is the start time).
  void start(const ImuData& first);
  // Integrate up to the reading `imu`; readings must be in time order.
  void add(const ImuData& imu);

  [[nodiscard]] const ImuPreintegration& result() const { return out_; }

  // Reading at time t between two readings (linear interpolation), for interval ends that
  // fall between IMU samples.
  [[nodiscard]] static ImuData interpolate(const ImuData& a, const ImuData& b, double t);

  // The interval [t0, t1] from time-ordered readings: the ends are interpolated, the readings
  // in between are used as they are.  No value if the readings do not cover the interval or
  // leave a gap longer than `max_gap` inside it.
  [[nodiscard]] std::optional<ImuPreintegration> between(std::span<const ImuData> readings,
                                                         double t0, double t1,
                                                         double max_gap = 0.05);

 private:
  ImuPropagator propagator_;
  ImuState bias_;
  ImuState x_;  // (ΔR, Δp, Δv) so far
  ImuMat Phi_;  // chained transition
  ImuMat Q_;    // accumulated noise
  double last_t_ = 0.0;
  ImuPreintegration out_;
};

}  // namespace ekf_vio
