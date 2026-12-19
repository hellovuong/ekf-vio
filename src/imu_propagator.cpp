// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/imu_propagator.hpp"

#include <cmath>
#include <ekf_vio/math_utils.hpp>

namespace ekf_vio {

using namespace math;

namespace {

// Position-velocity-rotation bundle for RK4 intermediate states
struct PVQ {
  Eigen::Vector3d p, v;
  Sophus::SO3d R;
};

// Derivatives for one RK4 stage: state + matrix ODEs
struct Deriv {
  Eigen::Vector3d dp;
  Eigen::Vector3d dv;
  ImuMat dPhi;
  ImuMat dQ;
};

Deriv evalDeriv(const Eigen::Vector3d& omega_c, const Eigen::Vector3d& a_c, const PVQ& pvq,
                const Eigen::Vector3d& omega_lin, const Eigen::Vector3d& s_lin, const ImuMat& Phi,
                const ImuMat& Q, const ImuMat& gqgt) {
  Deriv d;
  d.dp = pvq.v;
  d.dv = pvq.R.matrix() * a_c + gravity();
  const ImuMat F = ImuPropagator::computeF(omega_c, a_c, pvq.R.matrix(), omega_lin, s_lin);
  d.dPhi = F * Phi;
  d.dQ = F * Q + Q * F.transpose() + gqgt;
  return d;
}

}  // namespace

// ---------------------------------------------------------------------------
ImuPropagator::ImuPropagator(const NoiseParams& noise) {
  //  State rows     G slice          Contribution
  //  [3:6,  3:6]   -R * σ_a         σ_a² * R*R^T = σ_a² * I
  //  [6:9,  6:9]   -I  * σ_g        σ_g² * I
  //  [9:12, 9:12]   I  * σ_gb       σ_gb² * I
  //  [12:15,12:15]  I  * σ_ab       σ_ab² * I
  //  [15:18,15:18]  I  * σ_gs       σ_gs² * I
  // The gyro noise enters θ as (1 + s_g) σ_g; the factor (< 1 %) is left out.
  gqgt_.setZero();
  gqgt_.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (noise.sigma_accel * noise.sigma_accel);
  gqgt_.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * (noise.sigma_gyro * noise.sigma_gyro);
  gqgt_.block<3, 3>(9, 9) =
      Eigen::Matrix3d::Identity() * (noise.sigma_gyro_bias * noise.sigma_gyro_bias);
  gqgt_.block<3, 3>(12, 12) =
      Eigen::Matrix3d::Identity() * (noise.sigma_accel_bias * noise.sigma_accel_bias);
  gqgt_.block<3, 3>(15, 15) =
      Eigen::Matrix3d::Identity() * (noise.sigma_gyro_scale * noise.sigma_gyro_scale);
}

// ---------------------------------------------------------------------------
ImuPropagator::Transition ImuPropagator::propagate(ImuState& x, const ImuData& imu, double dt,
                                                   const Eigen::Vector3d& b_lin,
                                                   const Eigen::Vector3d& s_lin) {
  // ── Invalidate stale buffered IMU ───────────────────────────────────────
  // Callers skip steps when dt<=0 or dt>0.5 but still advance their clock.
  // Without this check the next step would midpoint-interpolate against a
  // sample from before the gap.
  if (has_prev_imu_) {
    const double span = imu.timestamp - prev_imu_.timestamp;
    if (span <= 0.0 || std::abs(span - dt) > 1e-3) {
      has_prev_imu_ = false;
    }
  }

  // ── Corrected start / end / midpoint IMU readings ───────────────────────
  const Eigen::Vector3d scale = Eigen::Vector3d::Ones() + x.s_g;
  const Eigen::Vector3d omega_start =
      scale.cwiseProduct((has_prev_imu_ ? prev_imu_.gyro : imu.gyro) - x.b_g);
  const Eigen::Vector3d a_start = (has_prev_imu_ ? prev_imu_.accel : imu.accel) - x.b_a;
  const Eigen::Vector3d omega_end = scale.cwiseProduct(imu.gyro - x.b_g);
  const Eigen::Vector3d a_end = imu.accel - x.b_a;
  const Eigen::Vector3d omega_mid = 0.5 * (omega_start + omega_end);
  const Eigen::Vector3d a_mid = 0.5 * (a_start + a_end);

  // Rates for the gyro bias and scale columns of F
  const Eigen::Vector3d lin_start = (has_prev_imu_ ? prev_imu_.gyro : imu.gyro) - b_lin;
  const Eigen::Vector3d lin_end = imu.gyro - b_lin;
  const Eigen::Vector3d lin_mid = 0.5 * (lin_start + lin_end);

  const PVQ pvq0{.p = x.T_wb.translation(), .v = x.v, .R = x.T_wb.so3()};

  // Exact midpoint and end rotations under linear ω(t): ∫ω dt = ω_mid·dt.
  const Sophus::SO3d R_mid = pvq0.R * Sophus::SO3d::exp(omega_mid * 0.5 * dt);
  const Sophus::SO3d R_end = pvq0.R * Sophus::SO3d::exp(omega_mid * dt);

  //   Φ(0) = I  →  Φ(dt) = state transition matrix for this step
  //   Q(0) = 0  →  Q(dt) = discrete-time process noise Q_d for this step
  const ImuMat Phi0 = ImuMat::Identity();
  const ImuMat Q0 = ImuMat::Zero();

  const Deriv d1 = evalDeriv(omega_start, a_start, pvq0, lin_start, s_lin, Phi0, Q0, gqgt_);

  PVQ pvq2;
  pvq2.p = pvq0.p + 0.5 * dt * d1.dp;
  pvq2.v = pvq0.v + 0.5 * dt * d1.dv;
  pvq2.R = R_mid;
  const Deriv d2 = evalDeriv(omega_mid, a_mid, pvq2, lin_mid, s_lin, Phi0 + 0.5 * dt * d1.dPhi,
                             Q0 + 0.5 * dt * d1.dQ, gqgt_);

  PVQ pvq3;
  pvq3.p = pvq0.p + 0.5 * dt * d2.dp;
  pvq3.v = pvq0.v + 0.5 * dt * d2.dv;
  pvq3.R = R_mid;
  const Deriv d3 = evalDeriv(omega_mid, a_mid, pvq3, lin_mid, s_lin, Phi0 + 0.5 * dt * d2.dPhi,
                             Q0 + 0.5 * dt * d2.dQ, gqgt_);

  PVQ pvq4;
  pvq4.p = pvq0.p + dt * d3.dp;
  pvq4.v = pvq0.v + dt * d3.dv;
  pvq4.R = R_end;
  const Deriv d4 = evalDeriv(omega_end, a_end, pvq4, lin_end, s_lin, Phi0 + dt * d3.dPhi,
                             Q0 + dt * d3.dQ, gqgt_);

  constexpr double k1_6 = 1.0 / 6.0;
  x.T_wb.translation() = pvq0.p + dt * k1_6 * (d1.dp + 2.0 * d2.dp + 2.0 * d3.dp + d4.dp);
  x.v = pvq0.v + dt * k1_6 * (d1.dv + 2.0 * d2.dv + 2.0 * d3.dv + d4.dv);
  x.T_wb.so3() = R_end;

  Transition tr;
  tr.Phi = Phi0 + dt * k1_6 * (d1.dPhi + 2.0 * d2.dPhi + 2.0 * d3.dPhi + d4.dPhi);
  tr.Q_d = dt * k1_6 * (d1.dQ + 2.0 * d2.dQ + 2.0 * d3.dQ + d4.dQ);
  tr.Q_d = 0.5 * (tr.Q_d + tr.Q_d.transpose());

  prev_imu_ = imu;
  has_prev_imu_ = true;
  return tr;
}

void ImuPropagator::applyFirstEstimates(ImuMat& Phi, const ImuState& x0, const ImuState& x1,
                                        double dt) {
  const Eigen::Matrix3d R0 = x0.T_wb.rotationMatrix();
  const Eigen::Vector3d dv = x1.v - x0.v - (gravity() * dt);
  const Eigen::Vector3d dp =
      x1.T_wb.translation() - x0.T_wb.translation() - (x0.v * dt) - (0.5 * dt * dt * gravity());
  Phi.block<3, 3>(0, 6) = -skew(dp) * R0;
  Phi.block<3, 3>(3, 6) = -skew(dv) * R0;
  Phi.block<3, 3>(6, 6) = x1.T_wb.rotationMatrix().transpose() * R0;
}

// ---------------------------------------------------------------------------
// State order: p(0:3), v(3:6), θ(6:9), b_g(9:12), b_a(12:15), s_g(15:18)
//   ṗ  = v                 → F[0:3, 3:6]  = I
//   v̇  = R·a + g           → F[3:6, 6:9]  = −R·[a]×,  F[3:6,12:15] = −R
//   θ̇  = ω                 → F[6:9, 6:9]  = −[ω]×,    F[6:9, 9:12] = −diag(1+s_lin),
//                          F[6:9,15:18] = diag(ω_meas − b_lin)
// ---------------------------------------------------------------------------
ImuMat ImuPropagator::computeF(const Eigen::Vector3d& omega_c, const Eigen::Vector3d& a_c,
                               const Eigen::Matrix3d& R, const Eigen::Vector3d& omega_lin,
                               const Eigen::Vector3d& s_lin) {
  ImuMat F = ImuMat::Zero();
  F.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
  F.block<3, 3>(3, 6) = -R * skew(a_c);
  F.block<3, 3>(3, 12) = -R;
  F.block<3, 3>(6, 6) = -skew(omega_c);
  F.block<3, 3>(6, 9) = -Eigen::Matrix3d((Eigen::Vector3d::Ones() + s_lin).asDiagonal());
  F.block<3, 3>(6, 15) = Eigen::Matrix3d(omega_lin.asDiagonal());
  return F;
}

}  // namespace ekf_vio
