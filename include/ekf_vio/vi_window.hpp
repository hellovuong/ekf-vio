// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/dynamic_initializer.hpp"
#include "ekf_vio/imu_preintegration.hpp"
#include "ekf_vio/stereo_window.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  VisualInertialWindow — joint adjustment of the stereo tracks and the IMU over a window.
//
//  Why: with the poses taken from vision alone (StereoWindow) and then compared to the IMU
//  (DynamicInitializer), the rotation of the window is as good as the tracks.  On TUM-VI
//  (1 rad of rotation in 2 s, 512 px fisheye) they drift 13 mrad over the window, the gyro
//  5 mrad before and under 1 mrad after its bias is known, and the drift of tracked features
//  is not the white pixel noise the pose covariance assumes.  Here the poses are unknowns of
//  one problem and the gyro carries the rotation.
//
//  Unknowns, all in the first body frame b0:
//    per frame i:  R_i, p_i (body pose, frame 0 fixed), v_i
//    g = Exp(E α) g0 (two unknowns, ‖g‖ fixed), b_g, b_a
//    landmarks X_l
//  Residuals:
//    IMU, per consecutive pair, weighted by the covariance of the preintegration:
//      r_p = R_iᵀ (p_j − p_i − v_i Δt − ½ g Δt²) − Δp(b)
//      r_v = R_iᵀ (v_j − v_i − g Δt) − Δv(b)
//      r_R = Log( ΔR(b_g)ᵀ R_iᵀ R_j )
//    pixels, left and right:  π(T_c_i (R_iᵀ (X_l − p_i))) − uv,   Huber, σ = pixel_sigma
//    Gaussian priors on b_g, b_a
//  Perturbations: R_i ← R_i Exp(φ_i), everything else additive.
//
//  Levenberg-Marquardt on the reduced system (landmarks eliminated).  Start values: the poses
//  and landmarks of StereoWindow, the velocities, gravity and biases of DynamicInitializer.
//
//  P0: inverse of the reduced Hessian, mapped to the filter's error state at the last frame
//  with the gravity-aligned world of DynamicInitializer (step 4):
//    δv = R_wb0 (δv_N + [v_N]× E α̃),     δθ = φ_N − R_Nᵀ E α̃
// ===========================================================================
class VisualInertialWindow {
 public:
  struct Params {
    double gravity = GRAVITY;
    double pixel_sigma = 1.0;  // px, per coordinate
    double huber = 2.5;        // in units of pixel_sigma
    double gyro_bias_sigma = 0.05;
    double accel_bias_sigma = 0.1;
    int iterations = 20;
    double max_decrement = 0.01;  // cost the linear model still promises at the end, see solve()
    // Acceptance
    double max_tilt_sigma = 0.026;    // rad
    double max_velocity_sigma = 0.1;  // m/s
    // Fit: the cost added by the IMU, Δ = (cost at the solution) − (pixel cost at the start,
    // which is the vision-only optimum), per degree of freedom.  The IMU adds 9(N−1) residuals
    // and 6 prior rows for 3N velocities, 2 gravity angles and 6 biases, so Δ ~ χ²(6N − 11)
    // when vision and IMU agree within their noise: mean 1, σ = √(2/dof) = 0.09 for 40 frames.
    // (The IMU residuals themselves are no test: the IMU is weighted far above the pixels and
    // its residuals are near zero after the fit, whatever the data.)
    double max_fit_per_dof = 2.0;
    // Variances of what the window does not observe
    double position_var = 1.0e-6;
    double yaw_var = 1.0e-6;
    double gyro_scale_var = 2.5e-5;
  };

  enum class Status : std::uint8_t {
    kAccepted,
    kBadInput,
    kNotConverged,
    kWeakExcitation,
    kPoorFit
  };

  struct Result {
    Status status = Status::kBadInput;
    ImuState x0;
    ImuMat P0 = ImuMat::Zero();
    double stamp = 0.0;
    double tilt_sigma = 0.0;
    double velocity_sigma = 0.0;
    double fit_per_dof = 0.0;  // Δ / (6N − 11), see Params::max_fit_per_dof
    double imu_chi2_per_dof =
        0.0;                 // mean squared whitened IMU residual per component (information only)
    double pixel_rms = 0.0;  // px per coordinate, Huber-weighted
    int iterations = 0;
    double decrement = 0.0;  // bᵀH⁻¹b at the end; converged when below Params::max_decrement
    std::vector<Sophus::SE3d> T_b0_b;  // refined poses
  };

  VisualInertialWindow(const Params& params, ImuState prior)
      : params_(params), prior_(std::move(prior)) {}

  // `stamps`: the frame times.  `vision`: poses and landmarks of the window (StereoWindow).
  // `pre[i]`: frames i → i+1.  `start`: velocities, gravity and biases to start from.
  [[nodiscard]] Result solve(const std::vector<double>& stamps, const StereoWindow::Result& vision,
                             const StereoRig& rig, const std::vector<ImuPreintegration>& pre,
                             const DynamicInitializer::Result& start) const;

 private:
  Params params_;
  ImuState prior_;
};

}  // namespace ekf_vio
