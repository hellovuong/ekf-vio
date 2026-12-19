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

// The same with first-estimates Jacobians: the residual and the projection
// Jacobian ∂z/∂p_c use the current estimates (T_wb, p_f); the geometric parts
// ∂p_c/∂(pose, point) use the first estimates (T_fej, p_fej).  Then
// H_pose N_pose + H_f N_f = 0 holds exactly for N taken at the first
// estimates, so an update adds no information on global position and yaw.
bool linearizeObservation(const StereoCamera& cam, const Sophus::SE3d& T_wb,
                          const Eigen::Vector3d& p_f, const Sophus::SE3d& T_fej,
                          const Eigen::Vector3d& p_fej, const Eigen::Vector3d& z,
                          Eigen::Vector3d& r, Eigen::Matrix<double, 3, 6>& H_pose,
                          Eigen::Matrix3d& H_f);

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

// QR split of a linearised feature system  r = H_x δx + H_f δp_f + n  by the
// Householder QR of H_f (m×3, rank 3):
//   Qᵀ[H_x | H_f | r] = [[H_x1, R_f, r_1],
//                        [H_x2,  0 , r_2]]
// On output H_x and r hold the bottom part (H_x2, r_2: the nullspace residual,
// m−3 rows) and the returned struct the top part.  Q is orthonormal, so the
// noise of both parts stays σ²I and the two parts are independent.
struct FeatureSplit {
  Eigen::MatrixXd H_x1;  // 3×n
  Eigen::Matrix3d R_f;   // upper triangular
  Eigen::Vector3d r_1;
};
FeatureSplit splitFeature(Eigen::MatrixXd& H_x, const Eigen::MatrixXd& H_f, Eigen::VectorXd& r);

// Left-nullspace projection of H_f.  On input H_x (m×n), H_f (m×3, rank 3)
// and r (m).  On output H_x and r hold Q₂ᵀH_x and Q₂ᵀr ((m−3) rows), where Q₂
// spans the left nullspace of H_f.  Q₂ has orthonormal columns, so isotropic
// measurement noise σ²I stays σ²I.
void nullspaceProject(Eigen::MatrixXd& H_x, const Eigen::MatrixXd& H_f, Eigen::VectorXd& r);

// If H has more rows than columns, replace (H, r) by (T_H, Q₁ᵀr) from the
// thin QR H = Q₁ T_H.  Exact for isotropic noise: the update is unchanged.
void compressMeasurement(Eigen::MatrixXd& H, Eigen::VectorXd& r);

// Schmidt-Kalman update with isotropic noise σ²I.
//   P (n×n) is ordered [active (n_active) | consider (n − n_active)].
//   H (m × (n − h0)) holds the Jacobian columns h0..n−1; columns before h0
//   are zero (e.g. the IMU block for clone and landmark measurements).
// Active states get the optimal gain K_A = (P Hᵀ)_A S⁻¹; consider states get
// K = 0 and their mean is not changed.  The covariance is the Joseph form for
// that gain, which reduces to
//   P_AA ← P_AA − K_A S K_Aᵀ,   P_AC ← P_AC − K_A (H P)_C,   P_CC unchanged.
// With n_active = n this is the ordinary EKF update.
// Returns false (and leaves P unchanged) if S is not positive definite or the
// correction is not finite.  dx has size n, zero for consider states.
bool schmidtUpdate(Eigen::MatrixXd& P, Eigen::Index n_active, Eigen::Index h0,
                   const Eigen::MatrixXd& H, const Eigen::VectorXd& r, double sigma2,
                   Eigen::VectorXd& dx);

// The same update from precomputed PHt = P Hᵀ (n×m) and S = H P Hᵀ + σ²I,
// for callers that exploit the sparsity of H to form them.
bool schmidtUpdate(Eigen::MatrixXd& P, Eigen::Index n_active, const Eigen::MatrixXd& PHt,
                   const Eigen::MatrixXd& S, const Eigen::VectorXd& r, Eigen::VectorXd& dx);

// 95th percentile of χ²(dof) (Wilson–Hilferty approximation, <1% error for
// dof ≥ 2).
double chi2Quantile95(int dof);

}  // namespace ekf_vio::msckf
