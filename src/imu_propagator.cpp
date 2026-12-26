// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/imu_propagator.hpp"

#include "ekf_vio/math_utils.hpp"
#include "ekf_vio/profiler.hpp"

#include <cmath>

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
  ImuGamma dGamma;
};

// One RK4 stage.  omega_c and a_c are the corrected readings at the current estimate (they
// drive the state); omega_lin = ω_meas − b_g and a_lin = a_meas − b_a at the linearisation
// point drive the bias and intrinsics columns.
struct StageIn {
  Eigen::Vector3d omega_c, a_c, omega_lin, a_lin;
  double dT = 0.0;  // temperature change against the reference [K]
};

Deriv evalDeriv(const StageIn& in, const PVQ& pvq, const ImuPropagator::LinPoint& lin,
                const Eigen::Vector3d& g, const ImuMat& Phi, const ImuMat& Q, const ImuGamma& Gamma,
                const ImuMat& gqgt) {
  Deriv d;
  d.dp = pvq.v;
  d.dv = pvq.R.matrix() * in.a_c + g;
  const ImuMat F = ImuPropagator::computeF(in.omega_c, in.a_c, pvq.R.matrix(), in.omega_lin,
                                           lin.s_g, lin.m_g, lin.d_a);
  d.dPhi = F * Phi;
  d.dQ = F * Q + Q * F.transpose() + gqgt;
  d.dGamma =
      F * Gamma + ImuPropagator::computeB(pvq.R.matrix(), in.omega_lin, in.a_lin, lin.d_a, in.dT);
  return d;
}

}  // namespace

// ---------------------------------------------------------------------------
ImuPropagator::ImuPropagator(const NoiseParams& noise) : gravity_(noise.gravity) {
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
                                                   const LinPoint& lin) {
  EASY_FUNCTION(profiler::colors::Amber);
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

  // ── Temperature change, against the first reading that has one ─────────
  if (std::isnan(temp_ref_) && std::isfinite(imu.temperature)) temp_ref_ = imu.temperature;

  // ── Corrected start / end / midpoint IMU readings ───────────────────────
  const Eigen::Matrix3d Tg = Eigen::Matrix3d::Identity() + gyroMatrix(x.s_g, x.m_g);
  const Eigen::Matrix3d Ta = Eigen::Matrix3d::Identity() + accelMatrix(x.d_a);
  const ImuData& first = has_prev_imu_ ? prev_imu_ : imu;
  StageIn s1;
  StageIn s4;
  s1.dT = temperatureDelta(first);
  s4.dT = temperatureDelta(imu);
  s1.omega_c = Tg * (first.gyro - x.b_g);
  s1.a_c = Ta * (first.accel - x.b_a - (s1.dT * x.k_a));
  s4.omega_c = Tg * (imu.gyro - x.b_g);
  s4.a_c = Ta * (imu.accel - x.b_a - (s4.dT * x.k_a));
  // Readings at the linearisation point, for the bias and intrinsics columns
  s1.omega_lin = first.gyro - lin.b_g;
  s4.omega_lin = imu.gyro - lin.b_g;
  s1.a_lin = first.accel - lin.b_a - (s1.dT * lin.k_a);
  s4.a_lin = imu.accel - lin.b_a - (s4.dT * lin.k_a);
  StageIn s2;
  s2.omega_c = 0.5 * (s1.omega_c + s4.omega_c);
  s2.a_c = 0.5 * (s1.a_c + s4.a_c);
  s2.omega_lin = 0.5 * (s1.omega_lin + s4.omega_lin);
  s2.a_lin = 0.5 * (s1.a_lin + s4.a_lin);
  s2.dT = 0.5 * (s1.dT + s4.dT);
  const Eigen::Vector3d& omega_mid = s2.omega_c;
  const Eigen::Vector3d grav = g();

  const PVQ pvq0{.p = x.T_wb.translation(), .v = x.v, .R = x.T_wb.so3()};

  // Exact midpoint and end rotations under linear ω(t): ∫ω dt = ω_mid·dt.
  const Sophus::SO3d R_mid = pvq0.R * Sophus::SO3d::exp(omega_mid * 0.5 * dt);
  const Sophus::SO3d R_end = pvq0.R * Sophus::SO3d::exp(omega_mid * dt);

  //   Φ(0) = I  →  Φ(dt) = state transition matrix for this step
  //   Q(0) = 0  →  Q(dt) = discrete-time process noise Q_d for this step
  //   Γ(0) = 0  →  Γ(dt) = response to the intrinsics errors over this step
  const ImuMat Phi0 = ImuMat::Identity();
  const ImuMat Q0 = ImuMat::Zero();
  const ImuGamma G0 = ImuGamma::Zero();

  const Deriv d1 = evalDeriv(s1, pvq0, lin, grav, Phi0, Q0, G0, gqgt_);

  PVQ pvq2;
  pvq2.p = pvq0.p + 0.5 * dt * d1.dp;
  pvq2.v = pvq0.v + 0.5 * dt * d1.dv;
  pvq2.R = R_mid;
  const Deriv d2 = evalDeriv(s2, pvq2, lin, grav, Phi0 + 0.5 * dt * d1.dPhi, Q0 + 0.5 * dt * d1.dQ,
                             G0 + 0.5 * dt * d1.dGamma, gqgt_);

  PVQ pvq3;
  pvq3.p = pvq0.p + 0.5 * dt * d2.dp;
  pvq3.v = pvq0.v + 0.5 * dt * d2.dv;
  pvq3.R = R_mid;
  const Deriv d3 = evalDeriv(s2, pvq3, lin, grav, Phi0 + 0.5 * dt * d2.dPhi, Q0 + 0.5 * dt * d2.dQ,
                             G0 + 0.5 * dt * d2.dGamma, gqgt_);

  PVQ pvq4;
  pvq4.p = pvq0.p + dt * d3.dp;
  pvq4.v = pvq0.v + dt * d3.dv;
  pvq4.R = R_end;
  const Deriv d4 = evalDeriv(s4, pvq4, lin, grav, Phi0 + dt * d3.dPhi, Q0 + dt * d3.dQ,
                             G0 + dt * d3.dGamma, gqgt_);

  constexpr double k1_6 = 1.0 / 6.0;
  x.T_wb.translation() = pvq0.p + dt * k1_6 * (d1.dp + 2.0 * d2.dp + 2.0 * d3.dp + d4.dp);
  x.v = pvq0.v + dt * k1_6 * (d1.dv + 2.0 * d2.dv + 2.0 * d3.dv + d4.dv);
  x.T_wb.so3() = R_end;

  Transition tr;
  tr.Phi = Phi0 + dt * k1_6 * (d1.dPhi + 2.0 * d2.dPhi + 2.0 * d3.dPhi + d4.dPhi);
  tr.Q_d = dt * k1_6 * (d1.dQ + 2.0 * d2.dQ + 2.0 * d3.dQ + d4.dQ);
  tr.Q_d = 0.5 * (tr.Q_d + tr.Q_d.transpose());
  tr.Gamma = dt * k1_6 * (d1.dGamma + 2.0 * d2.dGamma + 2.0 * d3.dGamma + d4.dGamma);

  prev_imu_ = imu;
  has_prev_imu_ = true;
  return tr;
}

double ImuPropagator::temperatureDelta(const ImuData& imu) const {
  if (!std::isfinite(imu.temperature) || std::isnan(temp_ref_)) return 0.0;
  return imu.temperature - temp_ref_;
}

void ImuPropagator::propagateMean(ImuState& x, const ImuData& imu, double dt) {
  if (has_prev_imu_) {
    const double span = imu.timestamp - prev_imu_.timestamp;
    if (span <= 0.0 || std::abs(span - dt) > 1e-3) has_prev_imu_ = false;
  }
  if (std::isnan(temp_ref_) && std::isfinite(imu.temperature)) temp_ref_ = imu.temperature;
  const Eigen::Matrix3d Tg = Eigen::Matrix3d::Identity() + gyroMatrix(x.s_g, x.m_g);
  const Eigen::Matrix3d Ta = Eigen::Matrix3d::Identity() + accelMatrix(x.d_a);
  const ImuData& first = has_prev_imu_ ? prev_imu_ : imu;
  const Eigen::Vector3d w1 = Tg * (first.gyro - x.b_g);
  const Eigen::Vector3d w4 = Tg * (imu.gyro - x.b_g);
  const Eigen::Vector3d a1 = Ta * (first.accel - x.b_a - (temperatureDelta(first) * x.k_a));
  const Eigen::Vector3d a4 = Ta * (imu.accel - x.b_a - (temperatureDelta(imu) * x.k_a));
  const Eigen::Vector3d a2 = 0.5 * (a1 + a4);
  const Eigen::Vector3d omega_mid = 0.5 * (w1 + w4);
  const Eigen::Vector3d grav = g();

  const Eigen::Vector3d p0 = x.T_wb.translation();
  const Eigen::Vector3d v0 = x.v;
  const Sophus::SO3d R0 = x.T_wb.so3();
  const Sophus::SO3d R_mid = R0 * Sophus::SO3d::exp(omega_mid * 0.5 * dt);
  const Sophus::SO3d R_end = R0 * Sophus::SO3d::exp(omega_mid * dt);

  // The four RK4 stages of propagate(): ṗ = v, v̇ = R a + g
  const Eigen::Vector3d& dp1 = v0;
  const Eigen::Vector3d dv1 = (R0.matrix() * a1) + grav;
  const Eigen::Vector3d dp2 = v0 + (0.5 * dt * dv1);
  const Eigen::Vector3d dv2 = (R_mid.matrix() * a2) + grav;
  const Eigen::Vector3d dp3 = v0 + (0.5 * dt * dv2);
  const Eigen::Vector3d& dv3 = dv2;  // same rotation and reading as stage 2
  const Eigen::Vector3d dp4 = v0 + (dt * dv3);
  const Eigen::Vector3d dv4 = (R_end.matrix() * a4) + grav;

  constexpr double k1_6 = 1.0 / 6.0;
  x.T_wb.translation() = p0 + (dt * k1_6 * (dp1 + (2.0 * dp2) + (2.0 * dp3) + dp4));
  x.v = v0 + (dt * k1_6 * (dv1 + (2.0 * dv2) + (2.0 * dv3) + dv4));
  x.T_wb.so3() = R_end;
  prev_imu_ = imu;
  has_prev_imu_ = true;
}

void ImuPropagator::applyFirstEstimates(ImuMat& Phi, const ImuState& x0, const ImuState& x1,
                                        double dt, const Eigen::Vector3d& g) {
  const Eigen::Matrix3d R0 = x0.T_wb.rotationMatrix();
  const Eigen::Vector3d dv = x1.v - x0.v - (g * dt);
  const Eigen::Vector3d dp =
      x1.T_wb.translation() - x0.T_wb.translation() - (x0.v * dt) - (0.5 * dt * dt * g);
  Phi.block<3, 3>(0, 6) = -skew(dp) * R0;
  Phi.block<3, 3>(3, 6) = -skew(dv) * R0;
  Phi.block<3, 3>(6, 6) = x1.T_wb.rotationMatrix().transpose() * R0;
}

// ---------------------------------------------------------------------------
// State order: p(0:3), v(3:6), θ(6:9), b_g(9:12), b_a(12:15), s_g(15:18)
//   ṗ  = v                 → F[0:3, 3:6]  = I
//   v̇  = R·a + g           → F[3:6, 6:9]  = −R·[a]×,  F[3:6,12:15] = −R (I + D_a)
//   θ̇  = ω                 → F[6:9, 6:9]  = −[ω]×,    F[6:9, 9:12] = −(I + D_g(s_lin, m_g)),
//                          F[6:9,15:18] = diag(ω_meas − b_lin)
// Intrinsics (not in F, in B):  ∂ω/∂m_g = O(u_g),  ∂a/∂d_a = L(u_a),  ∂a/∂k_a = −(I + D_a) ΔT
//   → B[6:9, 0:6] = O(u_g),  B[3:6, 6:12] = R L(u_a),  B[3:6, 12:15] = −R (I + D_a) ΔT
//   (the k_a column is the b_a column of F times ΔT: the temperature term is a bias)
// ---------------------------------------------------------------------------
ImuMat ImuPropagator::computeF(const Eigen::Vector3d& omega_c, const Eigen::Vector3d& a_c,
                               const Eigen::Matrix3d& R, const Eigen::Vector3d& omega_lin,
                               const Eigen::Vector3d& s_lin, const Eigen::Matrix<double, 6, 1>& m_g,
                               const Eigen::Matrix<double, 6, 1>& d_a) {
  ImuMat F = ImuMat::Zero();
  F.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
  F.block<3, 3>(3, 6) = -R * skew(a_c);
  F.block<3, 3>(3, 12) = -R * (Eigen::Matrix3d::Identity() + accelMatrix(d_a));
  F.block<3, 3>(6, 6) = -skew(omega_c);
  F.block<3, 3>(6, 9) = -(Eigen::Matrix3d::Identity() + gyroMatrix(s_lin, m_g));
  F.block<3, 3>(6, 15) = Eigen::Matrix3d(omega_lin.asDiagonal());
  return F;
}

ImuGamma ImuPropagator::computeB(const Eigen::Matrix3d& R, const Eigen::Vector3d& u_g,
                                 const Eigen::Vector3d& u_a, const Eigen::Matrix<double, 6, 1>& d_a,
                                 double dT) {
  ImuGamma B = ImuGamma::Zero();
  B.block<3, 6>(6, 0) = offDiagJacobian(u_g);
  B.block<3, 6>(3, 6) = R * lowerJacobian(u_a);
  B.block<3, 3>(3, 12) = -dT * R * (Eigen::Matrix3d::Identity() + accelMatrix(d_a));
  return B;
}

Eigen::Matrix3d ImuPropagator::gyroMatrix(const Eigen::Vector3d& s_g,
                                          const Eigen::Matrix<double, 6, 1>& m_g) {
  Eigen::Matrix3d D;
  D << s_g(0), m_g(0), m_g(1),  //
      m_g(2), s_g(1), m_g(3),   //
      m_g(4), m_g(5), s_g(2);
  return D;
}

Eigen::Matrix3d ImuPropagator::accelMatrix(const Eigen::Matrix<double, 6, 1>& d_a) {
  Eigen::Matrix3d D;
  D << d_a(0), 0.0, 0.0,    //
      d_a(1), d_a(2), 0.0,  //
      d_a(3), d_a(4), d_a(5);
  return D;
}

Eigen::Matrix<double, 3, 6> ImuPropagator::offDiagJacobian(const Eigen::Vector3d& u) {
  Eigen::Matrix<double, 3, 6> O = Eigen::Matrix<double, 3, 6>::Zero();
  O(0, 0) = u(1);
  O(0, 1) = u(2);
  O(1, 2) = u(0);
  O(1, 3) = u(2);
  O(2, 4) = u(0);
  O(2, 5) = u(1);
  return O;
}

Eigen::Matrix<double, 3, 6> ImuPropagator::lowerJacobian(const Eigen::Vector3d& u) {
  Eigen::Matrix<double, 3, 6> L = Eigen::Matrix<double, 3, 6>::Zero();
  L(0, 0) = u(0);
  L(1, 1) = u(0);
  L(1, 2) = u(1);
  L(2, 3) = u(0);
  L(2, 4) = u(1);
  L(2, 5) = u(2);
  return L;
}

}  // namespace ekf_vio
