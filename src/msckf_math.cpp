// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/msckf_math.hpp"

#include "ekf_vio/math_utils.hpp"
#include "ekf_vio/profiler.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace ekf_vio::msckf {

using math::skew;

FeatureSplit splitFeature(Eigen::MatrixXd& H_x, const Eigen::MatrixXd& H_f, Eigen::VectorXd& r) {
  const Eigen::Index m = H_f.rows();
  const Eigen::HouseholderQR<Eigen::MatrixXd> qr(H_f);
  // Qᵀ H_f = [R_f; 0] → rows 0..2 of Qᵀ[H_x | r] pair with R_f, rows 3..m are
  // the nullspace part.
  const Eigen::MatrixXd QtHx = qr.householderQ().adjoint() * H_x;
  const Eigen::VectorXd Qtr = qr.householderQ().adjoint() * r;
  FeatureSplit top;
  top.H_x1 = QtHx.topRows(3);
  top.R_f = qr.matrixQR().topLeftCorner<3, 3>().triangularView<Eigen::Upper>();
  top.r_1 = Qtr.head<3>();
  H_x = QtHx.bottomRows(m - 3);
  r = Qtr.tail(m - 3);
  return top;
}

void nullspaceProject(Eigen::MatrixXd& H_x, const Eigen::MatrixXd& H_f, Eigen::VectorXd& r) {
  (void)splitFeature(H_x, H_f, r);
}

std::optional<Eigen::VectorXd> schmidtUpdate(Eigen::MatrixXd& P, Eigen::Index n_active,
                                             const Eigen::MatrixXd& PHt, const Eigen::MatrixXd& S,
                                             const Eigen::VectorXd& r) {
  const Eigen::Index n = P.rows();
  const Eigen::Index nc = n - n_active;  // consider states
  const Eigen::LLT<Eigen::MatrixXd> llt(S);
  if (llt.info() != Eigen::Success) return std::nullopt;

  // K_A = (P Hᵀ)_A S⁻¹
  const Eigen::MatrixXd K_A = llt.solve(PHt.topRows(n_active).transpose()).transpose();
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(n);
  dx.head(n_active) = K_A * r;
  if (!dx.allFinite()) return std::nullopt;

  // (H P)_X = ((P Hᵀ)_X)ᵀ, and K_A S K_Aᵀ = K_A (H P)_A for the optimal K_A
  P.topLeftCorner(n_active, n_active).noalias() -= K_A * PHt.topRows(n_active).transpose();
  if (nc > 0) {
    const Eigen::MatrixXd P_AC =
        P.topRightCorner(n_active, nc) - (K_A * PHt.bottomRows(nc).transpose());
    P.topRightCorner(n_active, nc) = P_AC;
    P.bottomLeftCorner(nc, n_active) = P_AC.transpose();
  }
  const Eigen::MatrixXd P_AA = P.topLeftCorner(n_active, n_active);
  P.topLeftCorner(n_active, n_active) = 0.5 * (P_AA + P_AA.transpose());
  return dx;
}

std::optional<Eigen::VectorXd> ekfUpdate(Eigen::MatrixXd& P, const Eigen::MatrixXd& PHt,
                                         const Eigen::MatrixXd& S, const Eigen::VectorXd& r) {
  const Eigen::LLT<Eigen::MatrixXd> llt(S);
  if (llt.info() != Eigen::Success) return std::nullopt;
  // S = L Lᵀ and W = L⁻¹ (P Hᵀ)ᵀ:  K r = Wᵀ L⁻¹ r,  K S Kᵀ = Wᵀ W
  Eigen::MatrixXd W = PHt.transpose();
  llt.matrixL().solveInPlace(W);
  Eigen::VectorXd dx = W.transpose() * llt.matrixL().solve(r);
  if (!dx.allFinite()) return std::nullopt;
  P.selfadjointView<Eigen::Lower>().rankUpdate(W.transpose(), -1.0);
  P.triangularView<Eigen::StrictlyUpper>() = P.transpose();
  return dx;
}

std::optional<Eigen::VectorXd> schmidtUpdateMasked(Eigen::MatrixXd& P,
                                                   const std::vector<bool>& active,
                                                   const Eigen::MatrixXd& PHt,
                                                   const Eigen::MatrixXd& S,
                                                   const Eigen::VectorXd& r) {
  const Eigen::Index n = P.rows();
  std::vector<Eigen::Index> A;
  std::vector<Eigen::Index> C;
  for (Eigen::Index i = 0; i < n; ++i)
    (active[i] ? A : C).push_back(i);
  const Eigen::LLT<Eigen::MatrixXd> llt(S);
  if (llt.info() != Eigen::Success) return std::nullopt;
  const Eigen::MatrixXd PHt_A = PHt(A, Eigen::all);
  const Eigen::MatrixXd K_A = llt.solve(PHt_A.transpose()).transpose();
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(n);
  dx(A) = K_A * r;
  if (!dx.allFinite()) return std::nullopt;
  Eigen::MatrixXd P_AA = P(A, A) - (K_A * PHt_A.transpose());
  P_AA = 0.5 * (P_AA + P_AA.transpose()).eval();
  P(A, A) = P_AA;
  if (!C.empty()) {
    const Eigen::MatrixXd P_AC = P(A, C) - (K_A * PHt(C, Eigen::all).transpose());
    P(A, C) = P_AC;
    P(C, A) = P_AC.transpose();
  }
  return dx;
}

void compressMeasurement(Eigen::MatrixXd& H, Eigen::VectorXd& r) {
  EASY_FUNCTION(profiler::colors::Green);
  const Eigen::Index m = H.rows();
  const Eigen::Index n = H.cols();
  if (m <= n) return;
  const Eigen::HouseholderQR<Eigen::MatrixXd> qr(H);
  const Eigen::MatrixXd R = qr.matrixQR().topRows(n).triangularView<Eigen::Upper>();
  const Eigen::VectorXd Qtr = qr.householderQ().adjoint() * r;
  H = R;
  r = Qtr.head(n);
}

double chi2Quantile95(int dof) {
  if (dof < 1) return 0.0;  // no degrees of freedom: nothing can pass the gate
  constexpr double z95 = 1.6448536269514722;
  const auto k = static_cast<double>(dof);
  const double a = 2.0 / (9.0 * k);
  const double c = 1.0 - a + (z95 * std::sqrt(a));
  return k * c * c * c;
}

CalibLayout::CalibLayout(const CameraRig& rig) {
  const auto take = [this](int size) { return std::exchange(dim, dim + size); };
  units.reserve(rig.units.size());
  for (const StereoRig& cameras : rig.units) {
    Unit u;
    u.theta_ci = take(3);
    u.p_ci = take(3);
    if (cameras.has_right) {
      u.theta_s = take(3);
      u.p_s = take(3);
    }
    if (units.empty()) td = take(1);
    u.xi0 = take(CameraModel::kNumIntrinsics);
    if (cameras.has_right) u.xi1 = take(CameraModel::kNumIntrinsics);
    units.push_back(u);
  }
}

void CalibLayout::scatter(int u, const Eigen::MatrixXd& H_unit,
                          Eigen::Ref<Eigen::MatrixXd> H) const {
  const Unit& to = units[static_cast<std::size_t>(u)];
  H.middleCols<3>(to.theta_ci) = H_unit.middleCols<3>(kCalibThetaCI);
  H.middleCols<3>(to.p_ci) = H_unit.middleCols<3>(kCalibPCI);
  H.middleCols<8>(to.xi0) = H_unit.middleCols<8>(kCalibXi0);
  if (to.xi1 < 0) return;
  H.middleCols<3>(to.theta_s) = H_unit.middleCols<3>(kCalibThetaS);
  H.middleCols<3>(to.p_s) = H_unit.middleCols<3>(kCalibPS);
  H.middleCols<8>(to.xi1) = H_unit.middleCols<8>(kCalibXi1);
}

// Stereo-rig measurement model
bool projectRig(const StereoRig& rig, const Sophus::SE3d& T_wb, const Eigen::Vector3d& p_f,
                bool stereo, Eigen::Vector4d& z) {
  const Eigen::Vector3d p_c0 = rig.T_c0_i * (T_wb.inverse() * p_f);
  Eigen::Vector2d uv;
  if (!rig.cam0.project(p_c0, uv)) return false;
  z.head<2>() = uv;
  z.tail<2>().setZero();
  if (stereo) {
    if (!rig.cam1.project(rig.T_c1_c0 * p_c0, uv)) return false;
    z.tail<2>() = uv;
  }
  return true;
}

bool linearizeRig(const StereoRig& rig, const Sophus::SE3d& T_wb, const Eigen::Vector3d& p_f,
                  const Sophus::SE3d& T_fej, const Eigen::Vector3d& p_fej, const Eigen::Vector4d& z,
                  bool stereo, Eigen::VectorXd& r, Eigen::MatrixXd& H_pose, Eigen::MatrixXd& H_f,
                  Eigen::MatrixXd* H_calib) {
  const int rows = observationRows(stereo);
  const Eigen::Matrix3d R_CI = rig.T_c0_i.rotationMatrix();
  const Eigen::Matrix3d R_S = rig.T_c1_c0.rotationMatrix();
  // Current estimates: residual, J_π and the calibration factors
  const Eigen::Vector3d p_I = T_wb.inverse() * p_f;
  const Eigen::Vector3d p_c0 = rig.T_c0_i * p_I;
  if (rig.cam0.type() == CameraModel::Type::kRadtan && p_c0.z() <= 1e-3) return false;
  Eigen::Vector2d uv0;
  Eigen::Matrix<double, 2, 3> J0;
  Eigen::Matrix<double, 2, 8> Jxi0;
  if (!rig.cam0.project(p_c0, uv0, &J0, &Jxi0)) return false;
  // First estimates: geometry of the clone and feature factors
  const Eigen::Matrix3d R_bw = T_fej.rotationMatrix().transpose();
  const Eigen::Vector3d p_I_fej = R_bw * (p_fej - T_fej.translation());

  r.resize(rows);
  H_pose.resize(rows, 6);
  H_f.resize(rows, 3);
  if (H_calib != nullptr) H_calib->setZero(rows, kCalibDim);

  const Eigen::Matrix3d A0 = R_CI * R_bw;  // ∂p_C0/∂p_f
  r.head<2>() = z.head<2>() - uv0;
  H_pose.topLeftCorner<2, 3>() = -J0 * A0;
  H_pose.topRightCorner<2, 3>() = J0 * R_CI * skew(p_I_fej);
  H_f.topRows<2>() = J0 * A0;
  if (H_calib != nullptr) {
    H_calib->block<2, 3>(0, kCalibThetaCI) = -J0 * R_CI * skew(p_I);
    H_calib->block<2, 3>(0, kCalibPCI) = J0;
    H_calib->block<2, 8>(0, kCalibXi0) = Jxi0;
  }
  if (!stereo) return true;

  const Eigen::Vector3d p_c1 = rig.T_c1_c0 * p_c0;
  if (rig.cam1.type() == CameraModel::Type::kRadtan && p_c1.z() <= 1e-3) return false;
  Eigen::Vector2d uv1;
  Eigen::Matrix<double, 2, 3> J1;
  Eigen::Matrix<double, 2, 8> Jxi1;
  if (!rig.cam1.project(p_c1, uv1, &J1, &Jxi1)) return false;
  const Eigen::Matrix<double, 2, 3> J1S = J1 * R_S;
  r.tail<2>() = z.tail<2>() - uv1;
  H_pose.bottomLeftCorner<2, 3>() = -J1S * A0;
  H_pose.bottomRightCorner<2, 3>() = J1S * R_CI * skew(p_I_fej);
  H_f.bottomRows<2>() = J1S * A0;
  if (H_calib != nullptr) {
    H_calib->block<2, 3>(2, kCalibThetaCI) = -J1S * R_CI * skew(p_I);
    H_calib->block<2, 3>(2, kCalibPCI) = J1S;
    H_calib->block<2, 3>(2, kCalibThetaS) = -J1S * skew(p_c0);
    H_calib->block<2, 3>(2, kCalibPS) = J1;
    H_calib->block<2, 8>(2, kCalibXi1) = Jxi1;
  }
  return true;
}

std::optional<Eigen::Vector3d> triangulateRig(const CameraRig& rig,
                                              const std::vector<RigObservation>& obs,
                                              const Eigen::Vector3d& p_c_init,
                                              const TriangulationParams& params) {
  if (obs.empty()) return std::nullopt;
  const Sophus::SE3d T_i_c0 = rig.unit(obs.front().unit).T_c0_i.inverse();
  const Sophus::SE3d T_w_cA = obs.front().T_wb * T_i_c0;

  // Per row block: camera model, transform anchor → that camera, measured pixel
  struct View {
    const CameraModel* cam;
    Eigen::Matrix3d R;
    Eigen::Vector3d t;
    Eigen::Vector2d z;
  };
  std::vector<View> views;
  views.reserve(2 * obs.size());
  for (const auto& o : obs) {
    const StereoRig& cameras = rig.unit(o.unit);
    const Sophus::SE3d T_c0A = cameras.T_c0_i * o.T_wb.inverse() * T_w_cA;
    views.push_back({.cam = &cameras.cam0,
                     .R = T_c0A.rotationMatrix(),
                     .t = T_c0A.translation(),
                     .z = o.z.head<2>()});
    if (o.stereo) {
      const Sophus::SE3d T_c1A = cameras.T_c1_c0 * T_c0A;
      views.push_back({.cam = &cameras.cam1,
                       .R = T_c1A.rotationMatrix(),
                       .t = T_c1A.translation(),
                       .z = o.z.tail<2>()});
    }
  }

  const double z0 = (p_c_init.z() > params.min_depth) ? p_c_init.z() : 5.0;
  Eigen::Vector3d theta(p_c_init.x() / z0, p_c_init.y() / z0, 1.0 / z0);  // [α, β, ρ]

  const auto n = static_cast<Eigen::Index>(views.size());
  auto evaluate = [&](const Eigen::Vector3d& th, Eigen::VectorXd& res,
                      Eigen::MatrixXd* Jac) -> bool {
    res.resize(2 * n);
    if (Jac != nullptr) Jac->resize(2 * n, 3);
    for (Eigen::Index i = 0; i < n; ++i) {
      const View& v = views[i];
      // h = ρ p_c  (the projection does not see the positive scale ρ)
      const Eigen::Vector3d h = (v.R * Eigen::Vector3d(th(0), th(1), 1.0)) + (th(2) * v.t);
      Eigen::Vector2d uv;
      Eigen::Matrix<double, 2, 3> Jp;
      if (!v.cam->project(h, uv, Jac != nullptr ? &Jp : nullptr)) return false;
      res.segment<2>(2 * i) = v.z - uv;
      if (Jac != nullptr) {
        Eigen::Matrix3d dh_dth;
        dh_dth.col(0) = v.R.col(0);
        dh_dth.col(1) = v.R.col(1);
        dh_dth.col(2) = v.t;
        Jac->block<2, 3>(2 * i, 0) = -Jp * dh_dth;
      }
    }
    return true;
  };

  Eigen::VectorXd res;
  Eigen::MatrixXd Jac;
  if (!evaluate(theta, res, &Jac)) return std::nullopt;
  double cost = res.squaredNorm();
  double lambda = 1e-3;
  for (int it = 0; it < params.max_iterations; ++it) {
    const Eigen::Matrix3d A = Jac.transpose() * Jac;
    const Eigen::Vector3d g = Jac.transpose() * res;
    Eigen::Matrix3d A_damped = A;
    A_damped.diagonal() *= (1.0 + lambda);
    const Eigen::Vector3d delta = A_damped.ldlt().solve(-g);
    if (!delta.allFinite()) return std::nullopt;
    const Eigen::Vector3d cand = theta + delta;
    Eigen::VectorXd res_c;
    if (cand(2) > 0.0 && evaluate(cand, res_c, nullptr) && res_c.squaredNorm() < cost) {
      theta = cand;
      cost = res_c.squaredNorm();
      evaluate(theta, res, &Jac);
      lambda = std::max(lambda * 0.1, 1e-9);
      if (delta.norm() < 1e-8) break;
    } else {
      lambda *= 10.0;
      if (lambda > 1e6) break;
    }
  }

  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(Jac.transpose() * Jac);
  const double ev_min = es.eigenvalues()(0);
  const double ev_max = es.eigenvalues()(2);
  if (ev_min <= 0.0 || ev_max / ev_min > 1e10) return std::nullopt;

  const double rho = theta(2);
  if (rho <= 0.0) return std::nullopt;
  const Eigen::Vector3d p_A = Eigen::Vector3d(theta(0), theta(1), 1.0) / rho;
  for (const auto& v : views) {
    const double depth = ((v.R * p_A) + v.t).z();
    if (depth < params.min_depth || depth > params.max_depth) return std::nullopt;
  }
  const double rms = std::sqrt(cost / static_cast<double>(res.size()));
  if (rms > params.max_reproj_rms_px) return std::nullopt;

  return T_w_cA * p_A;
}

}  // namespace ekf_vio::msckf
