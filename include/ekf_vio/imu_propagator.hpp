// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/types.hpp"

namespace ekf_vio {

// ===========================================================================
//  ImuPropagator — RK4 mechanisation of the IMU nominal state plus the
//  error-state transition Φ and discrete process noise Q_d for one step.
//
//  The propagator owns no covariance.  It integrates (p, v, R) in place and
//  returns (Φ, Q_d) so the estimator can apply them to whatever covariance
//  layout it uses:
//
//    P_II ← Φ P_II Φᵀ + Q_d        (IMU block)
//    P_IX ← Φ P_IX                 (cross-covariance with clones / landmarks)
//
//  Integration (RK4):
//    - RK4 on (p, v, Φ, Q_d) simultaneously
//        ṗ = v,  v̇ = R a + g,  Φ̇ = F Φ (Φ(0)=I),  Q̇ = F Q + Q Fᵀ + GQGᵀ (Q(0)=0)
//    - IMU readings linearly interpolated between the buffered previous
//      sample and the current one; R ← R Exp(ω_mid dt) (exact for linear ω(t))
//    - falls back to zero-order hold on the first step, or when the buffered
//      sample does not bracket dt (e.g. after the caller skipped a gap)
//
//  Error-state order: [δp, δv, δθ, δb_g, δb_a, δs_g], with R_true = R̂ Exp(δθ).
//
//  Gyro model:  ω = (I + D_g)(ω_meas − b_g),  D_g = diag(s_g) + offdiag(m_g).
//  Accel model: a = (I + D_a)(a_meas − b_a − ΔT k_a),  D_a lower triangular (d_a),
//  ΔT = temperature − temperature of the first reading that has one (0 without).
//  The scale s_g is a random walk, like the biases; m_g, d_a and k_a are constant
//  and their error states sit outside the 18-dim block: the step returns
//  Γ = ∂x(t+dt)/∂(δm_g, δd_a, δk_a), integrated with Φ (Γ̇ = F Γ + B, Γ(0) = 0).
//
//  Reference: maplab imu_integrator (imu-integrator-inl.h)
// ===========================================================================
class ImuPropagator {
 public:
  struct NoiseParams {
    double sigma_gyro = 1.6968e-4;        // rad/s/√Hz
    double sigma_accel = 2.0000e-3;       // m/s²/√Hz
    double sigma_gyro_bias = 1.9393e-5;   // rad/s²/√Hz
    double sigma_accel_bias = 3.0000e-5;  // m/s³/√Hz
    double sigma_gyro_scale = 0.0;        // 1/s/√Hz; 0 = constant scale
    double gravity = GRAVITY;             // m/s², magnitude of g (world −z)
  };

  // Linearisation point of the bias and intrinsics columns of Φ and Γ.  At a constant
  // reading, an error along
  //   (I + D_g) δb_g = δD_g (ω_meas − b_g)      (gyro: bias vs scale and misalignment)
  //   (I + D_a) δb_a = δD_a (a_meas − b_a)      (accel: bias vs scale and misalignment)
  // leaves the corrected reading unchanged, so it is unobservable.  The bias and intrinsics
  // columns are the only parts of Φ and Γ that depend on these estimates; held at one point,
  // they keep that direction the same across updates (first estimates).
  struct LinPoint {
    Eigen::Vector3d b_g = Eigen::Vector3d::Zero();
    Eigen::Vector3d s_g = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 6, 1> m_g = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Vector3d b_a = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 6, 1> d_a = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Vector3d k_a = Eigen::Vector3d::Zero();
    static LinPoint of(const ImuState& x) {
      return {.b_g = x.b_g, .s_g = x.s_g, .m_g = x.m_g, .b_a = x.b_a, .d_a = x.d_a, .k_a = x.k_a};
    }
  };

  struct Transition {
    ImuMat Phi;                         // error-state transition over the step
    ImuMat Q_d;                         // discrete process noise accumulated over the step
    ImuGamma Gamma = ImuGamma::Zero();  // columns of the IMU intrinsics (m_g, d_a, k_a)
  };

  explicit ImuPropagator(const NoiseParams& noise);

  // Integrate the nominal state over dt [s] using the reading `imu` (taken at
  // the end of the interval) and the buffered previous reading.  Biases and
  // scale are held constant.  Returns Φ and Q_d for the step.
  Transition propagate(ImuState& x, const ImuData& imu, double dt) {
    return propagate(x, imu, dt, LinPoint::of(x));
  }
  // The same with the bias and intrinsics columns of Φ and Γ evaluated at `lin` (see
  // LinPoint); lin must stay the same for the whole run.
  Transition propagate(ImuState& x, const ImuData& imu, double dt, const LinPoint& lin);

  // The nominal-state part of propagate() alone (same RK4 stages, same result to rounding):
  // no Φ, Q_d or Γ.  For predictions that need the mean only.
  void propagateMean(ImuState& x, const ImuData& imu, double dt);

  // First-estimates form of the θ column of Φ for a step x0 → x1:
  //   Φ_θθ = R1ᵀ R0
  //   Φ_vθ = −[v1 − v0 − g dt]× R0
  //   Φ_pθ = −[p1 − p0 − v0 dt − ½ g dt²]× R0
  // At x0 = the state the step started from, this equals the integrated Φ.
  // With x0 = the estimate before the last update it keeps the unobservable
  // directions exact:  Φ N(x0) = N(x1), where N spans global position and yaw.
  // Apply it on every step, not only the first after an update: elsewhere it
  // changes Φ by the integration error only (~1e-8), but removes it along N.
  static void applyFirstEstimates(ImuMat& Phi, const ImuState& x0, const ImuState& x1, double dt,
                                  const Eigen::Vector3d& g = Eigen::Vector3d(0.0, 0.0, -GRAVITY));

  // Forget the buffered previous reading (next step uses zero-order hold).  The temperature
  // reference stays: k_a is defined against it for the whole run.
  void reset() { has_prev_imu_ = false; }
  // Use `m` as the reading at the start of the next step (its timestamp is the start time).
  void setPreviousReading(const ImuData& m) {
    prev_imu_ = m;
    has_prev_imu_ = true;
  }

  // ΔT of a reading against the reference (the first temperature seen); 0 without a temperature
  [[nodiscard]] double temperatureDelta(const ImuData& imu) const;
  // The reference itself (NaN before the first temperature).  Another propagator that uses the
  // same k_a needs the same reference.
  [[nodiscard]] double temperatureReference() const { return temp_ref_; }
  void setTemperatureReference(double celsius) { temp_ref_ = celsius; }

  // Continuous-time error-state Jacobian F (18×18) at rotation R, for the corrected
  // readings omega_c = (I + D_g)(ω_meas − b_g) and a_c = (I + D_a)(a_meas − b_a).
  // omega_lin = ω_meas − b_lin, s_lin, m_g and d_a (default zero) give the bias and scale
  // columns, at the linearisation point.
  static ImuMat computeF(
      const Eigen::Vector3d& omega_c, const Eigen::Vector3d& a_c, const Eigen::Matrix3d& R,
      const Eigen::Vector3d& omega_lin, const Eigen::Vector3d& s_lin,
      const Eigen::Matrix<double, 6, 1>& m_g = Eigen::Matrix<double, 6, 1>::Zero(),
      const Eigen::Matrix<double, 6, 1>& d_a = Eigen::Matrix<double, 6, 1>::Zero());
  // Input matrix of the intrinsics: rows θ get O(u_g), rows v get R L(u_a) (d_a) and
  // −R (I + D_a) ΔT (k_a), with u_g, u_a the readings minus the biases (and the temperature
  // term) of the linearisation point and D_a at it.
  static ImuGamma computeB(
      const Eigen::Matrix3d& R, const Eigen::Vector3d& u_g, const Eigen::Vector3d& u_a,
      const Eigen::Matrix<double, 6, 1>& d_a = Eigen::Matrix<double, 6, 1>::Zero(),
      double dT = 0.0);
  // D_g and D_a from their parameters
  static Eigen::Matrix3d gyroMatrix(const Eigen::Vector3d& s_g,
                                    const Eigen::Matrix<double, 6, 1>& m_g);
  static Eigen::Matrix3d accelMatrix(const Eigen::Matrix<double, 6, 1>& d_a);
  // O(u): ∂(offdiag(m) u)/∂m, L(u): ∂(lower(d) u)/∂d
  static Eigen::Matrix<double, 3, 6> offDiagJacobian(const Eigen::Vector3d& u);
  static Eigen::Matrix<double, 3, 6> lowerJacobian(const Eigen::Vector3d& u);

  [[nodiscard]] Eigen::Vector3d g() const { return {0.0, 0.0, -gravity_}; }

  // GQGᵀ — constant because every G block is ±I or ±R and R Rᵀ = I.
  [[nodiscard]] const ImuMat& gqgt() const { return gqgt_; }

 private:
  // The reading at the start of a step of dt that ends at `imu`: the buffered one, or `imu` itself
  // (zero-order hold) if the buffer does not hold the start
  ImuData startReading(const ImuData& imu, double dt);

  ImuMat gqgt_;
  double gravity_ = GRAVITY;
  ImuData prev_imu_{};
  bool has_prev_imu_ = false;
  double temp_ref_ = std::numeric_limits<double>::quiet_NaN();  // first temperature seen
};

}  // namespace ekf_vio
