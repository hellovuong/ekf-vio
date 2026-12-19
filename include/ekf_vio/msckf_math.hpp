// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// ===========================================================================
//  Building blocks of the MSCKF feature update, kept free of filter state so
//  each one can be unit-tested on its own.
//
//  Measurement per observation (rectified stereo):  z = [u_l, v_l, u_r]
//    u_l = f_x x/z + c_x,   v_l = f_y y/z + c_y,   u_r = f_x (x − b)/z + c_x
//  v_r ≡ v_l for rectified stereo, so it is not an independent measurement.
//
//  Clone error state: δπ = [δp; δθ] with R = R̂ Exp(δθ) (body frame).
// ===========================================================================

#include "ekf_vio/types.hpp"

#include <Eigen/Dense>

#include <vector>

namespace ekf_vio::msckf {

// One observation of a feature: which pose saw it and what was measured.
struct Observation {
  Sophus::SE3d T_wb;  // pose of the clone that observed the feature
  Eigen::Vector3d z;  // [u_l, v_l, u_r]
};

// Predicted stereo measurement of a camera-frame point.
Eigen::Vector3d projectStereo(const StereoCamera& cam, const Eigen::Vector3d& p_c);

// ∂z/∂p_c (3×3) of projectStereo.
Eigen::Matrix3d projectStereoJacobian(const StereoCamera& cam, const Eigen::Vector3d& p_c);

// Linearise one observation of world point p_f seen from body pose T_wb.
//   r      = z − h(T_wb, p_f)
//   H_pose = ∂h/∂[δp, δθ]   (3×6)
//   H_f    = ∂h/∂p_f        (3×3)
// Returns false if the point is not in front of the camera.
bool linearizeObservation(const StereoCamera& cam, const Sophus::SE3d& T_wb,
                          const Eigen::Vector3d& p_f, const Eigen::Vector3d& z, Eigen::Vector3d& r,
                          Eigen::Matrix<double, 3, 6>& H_pose, Eigen::Matrix3d& H_f);

struct TriangulationParams {
  double min_depth = 0.2;          // m, in every observing camera
  double max_depth = 60.0;         // m
  double max_reproj_rms_px = 3.0;  // reject tracks that do not fit one point
  int max_iterations = 10;
};

// Gauss-Newton triangulation in inverse-depth form anchored at the first
// observation's camera:  p_A = (1/ρ) [α, β, 1].
//   p_c_init : the anchor camera-frame point used as initial guess (stereo).
// Returns false if the point is badly conditioned, behind a camera, or does
// not fit the observations.  On success p_w holds the world point.
bool triangulate(const StereoCamera& cam, const std::vector<Observation>& obs,
                 const Eigen::Vector3d& p_c_init, const TriangulationParams& params,
                 Eigen::Vector3d& p_w);

// Left-nullspace projection of H_f.  On input H_x (m×n), H_f (m×3, rank 3)
// and r (m).  On output H_x and r hold Q₂ᵀH_x and Q₂ᵀr ((m−3) rows), where Q₂
// spans the left nullspace of H_f.  Q₂ has orthonormal columns, so isotropic
// measurement noise σ²I stays σ²I.
void nullspaceProject(Eigen::MatrixXd& H_x, const Eigen::MatrixXd& H_f, Eigen::VectorXd& r);

// If H has more rows than columns, replace (H, r) by (T_H, Q₁ᵀr) from the
// thin QR H = Q₁ T_H.  Exact for isotropic noise: the update is unchanged.
void compressMeasurement(Eigen::MatrixXd& H, Eigen::VectorXd& r);

// 95th percentile of χ²(dof) (Wilson–Hilferty approximation, <1% error for
// dof ≥ 2).
double chi2Quantile95(int dof);

}  // namespace ekf_vio::msckf
