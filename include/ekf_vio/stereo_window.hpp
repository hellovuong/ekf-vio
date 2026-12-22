// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/camera_model.hpp"
#include "ekf_vio/types.hpp"

#include <vector>

namespace ekf_vio {

// ===========================================================================
//  StereoWindow — camera poses of a short window from the stereo tracks alone.
//
//  The input of DynamicInitializer: the pose of every frame relative to the first one,
//  metric through the stereo baseline, with its covariance.  A bundle adjustment over the
//  window: unknowns are the left-camera poses T_i (frame i in frame 0, T_0 = I fixed) and the
//  landmarks X_l in frame 0; the residuals are the pixel errors in the left image and, for
//  stereo features, in the right image:
//
//    p_c0 = R_iᵀ (X_l − t_i),   r_left = π_0(p_c0) − uv_l,   r_right = π_1(T_c1_c0 p_c0) − uv_r
//
//  Perturbations: R_i ← R_i Exp(φ_i), t_i ← t_i + δt_i, X_l ← X_l + δX_l.
//    ∂p_c0/∂φ = [p_c0]×,   ∂p_c0/∂δt = −R_iᵀ,   ∂p_c0/∂δX = R_iᵀ
//
//  Start values: frame by frame, the pose from the landmarks known so far (pose-only
//  Gauss-Newton), then new landmarks from the stereo triangulation of the tracker.
//  Solution: Levenberg-Marquardt on the reduced camera system (landmarks eliminated,
//  S = H_pp − Σ_l W_l V_l⁻¹ W_lᵀ), Huber weights.
//
//  Covariance of the poses: S⁻¹ times the variance factor σ̂² = cost / (residuals − unknowns),
//  so the pixel noise is measured from the window and not taken from a parameter.  It holds
//  the correlation between the frames (they share the landmarks), which the solver needs.
// ===========================================================================
class StereoWindow {
 public:
  struct Params {
    double pixel_sigma = 0.5;  // px, scale of the residuals (the variance factor corrects it)
    double huber = 2.5;        // in units of pixel_sigma
    int min_points = 15;       // landmarks needed per frame
    int min_frames = 4;        // frames a landmark must be seen in
    int max_landmarks = 250;   // longest tracks first
    int iterations = 15;
    double max_decrement = 0.01;  // cost the linear model still promises at the end, see solve()
    // After convergence, pixel pairs with an error above `outlier` (in units of the measured
    // noise, pixel_sigma √variance_factor) are removed and the adjustment is repeated,
    // `trim_rounds` times.  Huber alone leaves a wrong match with its full pull on one landmark.
    double outlier = 3.0;
    int trim_rounds = 2;
    double min_depth = 0.2;  // m, of the first triangulation
    double max_depth = 40.0;
  };

  struct Frame {
    double stamp = 0.0;
    std::vector<Feature> features;
  };

  // One pixel pair of a landmark in one frame, and whether it survived the outlier removal
  struct Observation {
    int frame = 0;
    Eigen::Vector2d uv_l = Eigen::Vector2d::Zero();
    Eigen::Vector2d uv_r = Eigen::Vector2d::Zero();
    bool stereo = false;
    Eigen::Vector3d p_c = Eigen::Vector3d::Zero();  // the tracker's triangulation, left camera
    bool use_left = true;
    bool use_right = true;
  };
  struct Landmark {
    std::vector<Observation> obs;
    Eigen::Vector3d X = Eigen::Vector3d::Zero();  // in the left camera of frame 0
    bool known = false;
  };

  struct Result {
    bool ok = false;
    std::vector<Landmark> landmarks_c0;  // the landmarks used (known == true) and their pixels
    std::vector<Sophus::SE3d> T_c0_c;    // left camera of frame i in the left camera of frame 0
    // Covariance of (φ_1, δt_1, …, φ_N, δt_N), 6N × 6N
    Eigen::MatrixXd cov;
    int landmarks = 0;
    int observations = 0;  // pixel pairs (left and right count separately)
    double rms_px = 0.0;   // RMS pixel error per coordinate, Huber-weighted
    double variance_factor = 0.0;
    int iterations = 0;
    double decrement = 0.0;  // remaining predicted cost decrease; ok needs it below max_decrement
    int removed = 0;         // pixel pairs removed as outliers
  };

  explicit StereoWindow(const Params& params) : params_(params) {}

  [[nodiscard]] Result solve(const std::vector<Frame>& frames, const StereoRig& rig) const;

  // Body (IMU) poses in the first body frame and their covariance in the solver's order:
  // per frame 1..N the rotation error ε (R̃ = R Exp(ε)) and the position error η (p̃ = p + η).
  //   T_b0_bi = T_i_c0 T_i T_c0_i,    ε = R_ic φ,    η = R_ic (δt − R_i [p_ci]× φ)
  struct BodyPoses {
    std::vector<Sophus::SE3d> T_b0_b;
    Eigen::MatrixXd cov;
  };
  [[nodiscard]] static BodyPoses toBody(const Result& result, const StereoRig& rig);

 private:
  Params params_;
};

}  // namespace ekf_vio
