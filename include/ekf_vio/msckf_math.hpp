// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// ===========================================================================
//  Building blocks of the MSCKF feature update, kept free of filter state so
//  each one can be unit-tested on its own.
//
//  Clone error state: δπ = [δp; δθ] with R = R̂ Exp(δθ) (body frame).
// ===========================================================================

#include "ekf_vio/camera_model.hpp"
#include "ekf_vio/types.hpp"

#include <Eigen/Dense>

#include <optional>
#include <vector>

namespace ekf_vio::msckf {

struct TriangulationParams {
  double min_depth = 0.2;          // m, in every observing camera
  double max_depth = 60.0;         // m
  double max_reproj_rms_px = 3.0;  // reject tracks that do not fit one point
  int max_iterations = 10;
};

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

// Schmidt-Kalman update from PHt = P Hᵀ (n×m) and S = H P Hᵀ + σ²I, which the caller forms from
// the sparsity of H.
//   P (n×n) is ordered [active (n_active) | consider (n − n_active)].
// Active states get the optimal gain K_A = (P Hᵀ)_A S⁻¹; consider states get
// K = 0 and their mean is not changed.  The covariance is the Joseph form for
// that gain, which reduces to
//   P_AA ← P_AA − K_A S K_Aᵀ,   P_AC ← P_AC − K_A (H P)_C,   P_CC unchanged.
// With n_active = n this is the ordinary EKF update.
// Returns the correction δx (size n, zero for consider states), or nothing (and leaves P
// unchanged) if S is not positive definite or the correction is not finite.
[[nodiscard]] std::optional<Eigen::VectorXd> schmidtUpdate(Eigen::MatrixXd& P,
                                                           Eigen::Index n_active,
                                                           const Eigen::MatrixXd& PHt,
                                                           const Eigen::MatrixXd& S,
                                                           const Eigen::VectorXd& r);

// The same with every state active: a plain EKF update.  It forms half of the symmetric product, so
// it takes about half the time of schmidtUpdate.
[[nodiscard]] std::optional<Eigen::VectorXd> ekfUpdate(Eigen::MatrixXd& P,
                                                       const Eigen::MatrixXd& PHt,
                                                       const Eigen::MatrixXd& S,
                                                       const Eigen::VectorXd& r);

// Schmidt update with an arbitrary set of consider states: active[i] = false means state i gets
// gain 0 and its mean is not changed (calibration blocks in "consider" mode sit between active
// states).  With A the active and C the consider indices:
//   K_A = (P Hᵀ)_A S⁻¹,   P_AA ← P_AA − K_A (P Hᵀ)_Aᵀ,   P_AC ← P_AC − K_A (P Hᵀ)_Cᵀ,
//   P_CC unchanged.
// Equal to the contiguous schmidtUpdate when the active states come first.
[[nodiscard]] std::optional<Eigen::VectorXd> schmidtUpdateMasked(Eigen::MatrixXd& P,
                                                                 const std::vector<bool>& active,
                                                                 const Eigen::MatrixXd& PHt,
                                                                 const Eigen::MatrixXd& S,
                                                                 const Eigen::VectorXd& r);

// 95th percentile of χ²(dof) (Wilson–Hilferty approximation, <1% error for
// dof ≥ 2).
double chi2Quantile95(int dof);

// ===========================================================================
//  Stereo-rig measurement model (camera interface, 4 rows per stereo view).
//
//  z = [u_l, v_l, u_r, v_r] for a stereo observation, [u_l, v_l] for a left-only one.
//  For a feature p_f seen from a clone with pose (R, p):
//    p_I  = Rᵀ (p_f − p),   p_C0 = R_CI p_I + p_CI,   p_C1 = R_S p_C0 + p_S
//    z_l = π₀(p_C0),        z_r = π₁(p_C1)
//  Rotations are perturbed on the right (R = R̂ Exp(δθ), R_CI = R̂_CI Exp(δθ_CI),
//  R_S = R̂_S Exp(δθ_S)); translations additively.  With J₀ = ∂π₀/∂p at p_C0 and
//  J₁ = ∂π₁/∂p at p_C1:
//    left:  δp: −J₀ R_CI Rᵀ    δθ: J₀ R_CI [p_I]×   δp_f: J₀ R_CI Rᵀ
//           δθ_CI: −J₀ R_CI [p_I]×   δp_CI: J₀                           δξ₀: J_ξ0
//    right: δp: −J₁ R_S R_CI Rᵀ   δθ: J₁ R_S R_CI [p_I]×   δp_f: J₁ R_S R_CI Rᵀ
//           δθ_CI: −J₁ R_S R_CI [p_I]×   δp_CI: J₁ R_S   δθ_S: −J₁ R_S [p_C0]×   δp_S: J₁
//           δξ₁: J_ξ1
//  The clone and feature factors (Rᵀ, p_I inside them) use the first estimates; J_π, the
//  residual and the calibration factors use the current estimates.  H N = 0 still holds: J_π
//  and R_CI, R_S multiply from the left, and the calibration states have zero rows in N.
// ===========================================================================

// Calibration columns of the measurement Jacobian of one unit.  They are also the order in the
// filter state when the rig is one stereo pair (CalibLayout):
//   [δθ_CI (3), δp_CI (3), δθ_S (3), δp_S (3), δt_d (1), δξ₀ (8), δξ₁ (8)]
// The time offset has no measurement column (it enters at cloning) and is kept for the layout.
constexpr int kCalibDim = 29;
constexpr int kCalibThetaCI = 0;
constexpr int kCalibPCI = 3;
constexpr int kCalibThetaS = 6;
constexpr int kCalibPS = 9;
constexpr int kCalibTd = 12;
constexpr int kCalibXi0 = 13;
constexpr int kCalibXi1 = 21;

// Where the calibration states of each unit sit in the calibration block of the filter.  The first
// unit has the columns above, the time offset that all cameras share included; the others follow
// without a time offset.  A single camera leaves out the blocks of the right camera, so a unit
// takes 14 states per camera:
//   dim = 1 + 14 · (number of cameras)
struct CalibLayout {
  struct Unit {
    int theta_ci = 0;
    int p_ci = 0;
    int theta_s = -1;  // −1: no right camera
    int p_s = -1;
    int xi0 = 0;
    int xi1 = -1;
  };
  std::vector<Unit> units;
  int td = 0;
  int dim = 0;

  CalibLayout() = default;
  explicit CalibLayout(const CameraRig& rig);
  // Copy the columns H_unit (rows × kCalibDim, from linearizeRig) of unit u into H (rows × dim)
  void scatter(int u, const Eigen::MatrixXd& H_unit, Eigen::Ref<Eigen::MatrixXd> H) const;
};

// Rows of an observation: 4 for stereo, 2 for left only.
constexpr int observationRows(bool stereo) {
  return stereo ? 4 : 2;
}

// Predicted measurement of a world point from body pose T_wb; false if a camera cannot project.
bool projectRig(const StereoRig& rig, const Sophus::SE3d& T_wb, const Eigen::Vector3d& p_f,
                bool stereo, Eigen::Vector4d& z);

// Linearise one observation (see above).  r, H_pose (rows×6), H_f (rows×3) and, if not null,
// H_calib (rows × kCalibDim) are resized to rows = observationRows(stereo).
bool linearizeRig(const StereoRig& rig, const Sophus::SE3d& T_wb, const Eigen::Vector3d& p_f,
                  const Sophus::SE3d& T_fej, const Eigen::Vector3d& p_fej, const Eigen::Vector4d& z,
                  bool stereo, Eigen::VectorXd& r, Eigen::MatrixXd& H_pose, Eigen::MatrixXd& H_f,
                  Eigen::MatrixXd* H_calib);

struct RigObservation {
  Sophus::SE3d T_wb;  // pose of the clone that observed the feature
  Eigen::Vector4d z;  // [u_l, v_l, u_r, v_r]; the last two unused if !stereo
  bool stereo = true;
  int unit = 0;  // the unit of the rig that observed it
};

// Gauss-Newton triangulation in inverse-depth form anchored at the left camera of the first
// observation's unit, p_A = (1/ρ) [α, β, 1], over all rows of all observations.  The projection of
// either model is invariant to the scale 1/ρ, so each row is π(R [α, β, 1] + ρ t).
//   p_c_init: point in the anchor camera used as initial guess.
// Returns the world point, or nothing if it is badly conditioned, outside the depth limits in an
// observing camera, or does not fit the observations.
[[nodiscard]] std::optional<Eigen::Vector3d> triangulateRig(const CameraRig& rig,
                                                            const std::vector<RigObservation>& obs,
                                                            const Eigen::Vector3d& p_c_init,
                                                            const TriangulationParams& params);

}  // namespace ekf_vio::msckf
