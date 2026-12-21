// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/imu_preintegration.hpp"
#include "ekf_vio/types.hpp"

#include <cstdint>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  DynamicInitializer — initial IMU state and covariance for a start in motion.
//
//  Input: N+1 keyframe poses (R_i, p_i) of the body in the first body frame b0, from stereo
//  vision (metric, so there is no scale unknown), and the preintegrated IMU readings between
//  consecutive keyframes.  Unknowns, all in b0: the velocities v_0..v_N, gravity g, and the
//  biases b_g, b_a.  For each pair (i, j = i+1):
//
//    r_R = Log( ΔR(b_g)ᵀ R_iᵀ R_j )
//    r_v = R_iᵀ (v_j − v_i − g Δt) − Δv(b)
//    r_p = R_iᵀ (p_j − p_i − v_i Δt − ½ g Δt²) − Δp(b)
//
//  Steps:
//   1. b_g from r_R alone (3 unknowns, Gauss-Newton on the bias Jacobian).
//   2. v_i and g from r_v, r_p, which are linear in them.  ‖g‖ is free here and is the
//      first check: it must come out near the known magnitude.
//   3. Refinement of everything with ‖g‖ fixed (g = Exp(E α) g0, two unknowns α) and
//      Gaussian priors on the biases (MAP).  The accel bias is separated from gravity only by
//      rotation, so in a short or calm window it stays at its prior and the tilt carries
//      its uncertainty, as in a start from rest.
//   4. World frame: z up along −g, yaw fixed by the smallest rotation, origin at the last
//      keyframe.  P0 from the inverse Hessian, mapped to the filter's error state:
//        δv = R_wb0 (δv_N + [v_N]× E α̃),    δθ = −R_Nᵀ E α̃ − ε_N   (R_true = R̂ Exp(δθ))
//      with ε_N the rotation noise of the last pose and its correlation with the estimate.
//
//  Weights: the covariance of the preintegrated readings plus the vision pose noise.  Over
//  0.1 s the IMU position noise is 4e-5 m, 80 × below a 3 mm pose error, so vision dominates.
//  Neighbouring pairs share a pose, so the residual noise is block tridiagonal; it is kept
//  in full (one dense Cholesky of 9N × 9N).  With independent pairs the covariance of b_g and
//  of the velocity comes out 10 to 50 × too large (docs/ekf_vio_math.md §11.2).
//  The first keyframe defines b0 and carries no noise.
// ===========================================================================
class DynamicInitializer {
 public:
  struct Params {
    double gravity = GRAVITY;       // m/s², magnitude
    double sigma_theta = 2.0e-3;    // rad, vision rotation noise per keyframe pose
    double sigma_p = 3.0e-3;        // m, vision position noise per keyframe pose
    double gyro_bias_sigma = 0.05;  // rad/s, prior σ per axis
    double accel_bias_sigma = 0.1;  // m/s², prior σ per axis
    int min_keyframes = 10;         // keyframes needed (N+1)
    int iterations = 8;             // Gauss-Newton steps of the refinement, at most
    // Acceptance
    double max_gravity_error = 0.5;   // m/s², |‖g‖ − gravity| after step 2
    double max_tilt_sigma = 0.026;    // rad (1.5°), largest predicted tilt σ
    double max_velocity_sigma = 0.1;  // m/s, largest predicted velocity σ
    // Largest weighted squared residual per degree of freedom (9N + 6 − (3(N+1) + 8) = 6N − 5).
    // It is 1 on average when the noise model holds, with σ = √(2/dof) ≈ 0.09 for 2 s at
    // 20 Hz.  The predicted σ above do not depend on the data, so this is the only check that
    // the poses and the IMU agree (one pose outlier, a preintegration over the wrong interval).
    double max_chi2_per_dof = 1.5;
    // Variances of what the window does not observe (gauge and gyro scale)
    double position_var = 1.0e-6;
    double yaw_var = 1.0e-6;
    double gyro_scale_var = 2.5e-5;
  };

  struct Keyframe {
    double stamp = 0.0;
    Sophus::SE3d T_b0_b;  // pose of the body in the first body frame
  };

  enum class Status : std::uint8_t {
    kAccepted,
    kFewKeyframes,
    kGravityNorm,     // step 2 found a gravity magnitude far from the known one
    kWeakExcitation,  // predicted tilt or velocity σ above the limit
    kNotConverged,
    kPoorFit,   // residuals larger than the noise model allows
    kBadInput,  // an interval without duration, or non-finite numbers
  };

  struct Result {
    Status status = Status::kFewKeyframes;
    ImuState x0;  // state at the last keyframe, in the gravity-aligned world
    ImuMat P0 = ImuMat::Zero();
    double stamp = 0.0;
    Sophus::SO3d R_w_b0;          // world ← first body frame
    double chi2_per_dof = 0.0;    // weighted squared residual (priors included) per dof
    double gravity_norm = 0.0;    // ‖g‖ of step 2
    double tilt_sigma = 0.0;      // rad, largest predicted tilt σ
    double velocity_sigma = 0.0;  // m/s, largest predicted σ of the last velocity
    // The whole window in b0, for a joint refinement (VisualInertialWindow)
    std::vector<Eigen::Vector3d> velocities_b0;            // v_0 … v_N
    Eigen::Vector3d gravity_b0 = Eigen::Vector3d::Zero();  // after the refinement, ‖g‖ fixed
    Eigen::Vector3d b_g_step1 = Eigen::Vector3d::Zero();
    Eigen::Vector3d gravity_step2 = Eigen::Vector3d::Zero();  // in b0
  };

  // `prior` gives the prior means of the biases (the linearisation biases of the
  // preintegrations) and the values the window does not observe.
  explicit DynamicInitializer(const Params& params, ImuState prior = ImuState{});

  // keyframes.size() == preintegrations.size() + 1; preintegrations[i] spans keyframes i, i+1.
  //
  // `pose_cov`, when given, is the covariance of the keyframe pose errors of keyframes 1..N
  // in the order (ε_1, η_1, …, ε_N, η_N), 6N × 6N, with R̃_i = R_i Exp(ε_i), p̃_i = p_i + η_i
  // (StereoWindow::toBody).  It replaces sigma_theta and sigma_p in the residual noise, which
  // then holds the correlation between the frames that share landmarks.
  [[nodiscard]] Result solve(const std::vector<Keyframe>& keyframes,
                             const std::vector<ImuPreintegration>& preintegrations,
                             const Eigen::MatrixXd* pose_cov = nullptr) const;

 private:
  Params params_;
  ImuState prior_;
};

}  // namespace ekf_vio
