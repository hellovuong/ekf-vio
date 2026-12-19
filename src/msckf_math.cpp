// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/msckf_math.hpp"

#include "ekf_vio/math_utils.hpp"

#include <cmath>

namespace ekf_vio::msckf {

using math::skew;

Eigen::Vector3d projectStereo(const StereoCamera& cam, const Eigen::Vector3d& p_c) {
  const double inv_z = 1.0 / p_c.z();
  return {(cam.fx * p_c.x() * inv_z) + cam.cx, (cam.fy * p_c.y() * inv_z) + cam.cy,
          (cam.fx * (p_c.x() - cam.baseline) * inv_z) + cam.cx};
}

Eigen::Matrix3d projectStereoJacobian(const StereoCamera& cam, const Eigen::Vector3d& p_c) {
  const double inv_z = 1.0 / p_c.z();
  const double inv_z2 = inv_z * inv_z;
  Eigen::Matrix3d J;
  J << cam.fx * inv_z, 0.0, -cam.fx * p_c.x() * inv_z2,  //
      0.0, cam.fy * inv_z, -cam.fy * p_c.y() * inv_z2,   //
      cam.fx * inv_z, 0.0, -cam.fx * (p_c.x() - cam.baseline) * inv_z2;
  return J;
}

// p_c = R_cb R_wbᵀ (p_f − p) + t_cb
//   ∂p_c/∂δp  = −R_cb R_wbᵀ = −R_cw
//   ∂p_c/∂δθ  = R_cb [R_wbᵀ (p_f − p)]×      (R_wb ← R_wb Exp(δθ))
//   ∂p_c/∂p_f = R_cw
bool linearizeObservation(const StereoCamera& cam, const Sophus::SE3d& T_wb,
                          const Eigen::Vector3d& p_f, const Sophus::SE3d& T_fej,
                          const Eigen::Vector3d& p_fej, const Eigen::Vector3d& z,
                          Eigen::Vector3d& r, Eigen::Matrix<double, 3, 6>& H_pose,
                          Eigen::Matrix3d& H_f) {
  const Eigen::Vector3d p_c = cam.T_cam_imu * (T_wb.inverse() * p_f);
  if (p_c.z() <= 1e-3) return false;

  const Eigen::Matrix3d J = projectStereoJacobian(cam, p_c);
  const Eigen::Matrix3d R_cb = cam.T_cam_imu.rotationMatrix();
  const Eigen::Matrix3d R_bw = T_fej.rotationMatrix().transpose();
  const Eigen::Vector3d p_b = R_bw * (p_fej - T_fej.translation());
  const Eigen::Matrix3d R_cw = R_cb * R_bw;
  r = z - projectStereo(cam, p_c);
  H_pose.leftCols<3>() = -J * R_cw;
  H_pose.rightCols<3>() = J * R_cb * skew(p_b);
  H_f = J * R_cw;
  return true;
}

bool linearizeObservation(const StereoCamera& cam, const Sophus::SE3d& T_wb,
                          const Eigen::Vector3d& p_f, const Eigen::Vector3d& z, Eigen::Vector3d& r,
                          Eigen::Matrix<double, 3, 6>& H_pose, Eigen::Matrix3d& H_f) {
  return linearizeObservation(cam, T_wb, p_f, T_wb, p_f, z, r, H_pose, H_f);
}

bool triangulate(const StereoCamera& cam, const std::vector<Observation>& obs,
                 const Eigen::Vector3d& p_c_init, const TriangulationParams& params,
                 Eigen::Vector3d& p_w) {
  if (obs.empty()) return false;
  const Sophus::SE3d T_bc = cam.T_cam_imu.inverse();
  const Sophus::SE3d T_w_cA = obs.front().T_wb * T_bc;

  // Relative poses anchor camera → observing camera
  std::vector<Sophus::SE3d> T_iA;
  T_iA.reserve(obs.size());
  for (const auto& o : obs)
    T_iA.push_back(cam.T_cam_imu * o.T_wb.inverse() * T_w_cA);

  const double z0 = (p_c_init.z() > params.min_depth) ? p_c_init.z() : 5.0;
  Eigen::Vector3d theta(p_c_init.x() / z0, p_c_init.y() / z0, 1.0 / z0);  // [α, β, ρ]

  // Residuals and Jacobian of the stacked observations at theta.
  auto evaluate = [&](const Eigen::Vector3d& th, Eigen::VectorXd& res,
                      Eigen::MatrixXd* Jac) -> bool {
    const auto n = static_cast<Eigen::Index>(obs.size());
    res.resize(3 * n);
    if (Jac != nullptr) Jac->resize(3 * n, 3);
    for (Eigen::Index i = 0; i < n; ++i) {
      const auto& T = T_iA[static_cast<std::size_t>(i)];
      const Eigen::Matrix3d R = T.rotationMatrix();
      const Eigen::Vector3d t = T.translation();
      // h = ρ p_c  (homogeneous camera-frame point, scale 1/ρ dropped)
      const Eigen::Vector3d h = (R * Eigen::Vector3d(th(0), th(1), 1.0)) + (th(2) * t);
      if (h.z() <= 1e-9) return false;
      const double inv_hz = 1.0 / h.z();
      const double hx_r = h.x() - (th(2) * cam.baseline);
      const Eigen::Vector3d pred((cam.fx * h.x() * inv_hz) + cam.cx,
                                 (cam.fy * h.y() * inv_hz) + cam.cy,
                                 (cam.fx * hx_r * inv_hz) + cam.cx);
      res.segment<3>(3 * i) = obs[static_cast<std::size_t>(i)].z - pred;
      if (Jac != nullptr) {
        Eigen::Matrix3d dz_dh;
        dz_dh << cam.fx * inv_hz, 0.0, -cam.fx * h.x() * inv_hz * inv_hz,  //
            0.0, cam.fy * inv_hz, -cam.fy * h.y() * inv_hz * inv_hz,       //
            cam.fx * inv_hz, 0.0, -cam.fx * hx_r * inv_hz * inv_hz;
        Eigen::Matrix3d dh_dth;
        dh_dth.col(0) = R.col(0);
        dh_dth.col(1) = R.col(1);
        dh_dth.col(2) = t;
        Eigen::Matrix3d Ji = dz_dh * dh_dth;
        Ji(2, 2) += -cam.fx * cam.baseline * inv_hz;  // ∂u_r/∂ρ through −ρb
        Jac->block<3, 3>(3 * i, 0) = -Ji;             // Jacobian of the residual
      }
    }
    return true;
  };

  Eigen::VectorXd res;
  Eigen::MatrixXd Jac;
  if (!evaluate(theta, res, &Jac)) return false;
  double cost = res.squaredNorm();
  double lambda = 1e-3;
  for (int it = 0; it < params.max_iterations; ++it) {
    const Eigen::Matrix3d A = Jac.transpose() * Jac;
    const Eigen::Vector3d g = Jac.transpose() * res;
    Eigen::Matrix3d A_damped = A;
    A_damped.diagonal() *= (1.0 + lambda);
    const Eigen::Vector3d delta = A_damped.ldlt().solve(-g);
    if (!delta.allFinite()) return false;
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

  // Conditioning: the 3×3 normal matrix must not be (near) singular.
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(Jac.transpose() * Jac);
  const double ev_min = es.eigenvalues()(0);
  const double ev_max = es.eigenvalues()(2);
  if (ev_min <= 0.0 || ev_max / ev_min > 1e10) return false;

  const double rho = theta(2);
  if (rho <= 0.0) return false;
  const Eigen::Vector3d p_A = Eigen::Vector3d(theta(0), theta(1), 1.0) / rho;
  for (const auto& T : T_iA) {
    const double depth = (T * p_A).z();
    if (depth < params.min_depth || depth > params.max_depth) return false;
  }
  const double rms = std::sqrt(cost / static_cast<double>(res.size()));
  if (rms > params.max_reproj_rms_px) return false;

  p_w = T_w_cA * p_A;
  return true;
}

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

bool schmidtUpdate(Eigen::MatrixXd& P, Eigen::Index n_active, Eigen::Index h0,
                   const Eigen::MatrixXd& H, const Eigen::VectorXd& r, double sigma2,
                   Eigen::VectorXd& dx) {
  const Eigen::Index nh = P.rows() - h0;
  const Eigen::MatrixXd PHt = P.rightCols(nh) * H.transpose();  // n × m
  Eigen::MatrixXd S = H * PHt.bottomRows(nh);
  S.diagonal().array() += sigma2;
  return schmidtUpdate(P, n_active, PHt, S, r, dx);
}

bool schmidtUpdate(Eigen::MatrixXd& P, Eigen::Index n_active, const Eigen::MatrixXd& PHt,
                   const Eigen::MatrixXd& S, const Eigen::VectorXd& r, Eigen::VectorXd& dx) {
  const Eigen::Index n = P.rows();
  const Eigen::Index nc = n - n_active;  // consider states
  const Eigen::LLT<Eigen::MatrixXd> llt(S);
  if (llt.info() != Eigen::Success) return false;

  // K_A = (P Hᵀ)_A S⁻¹
  const Eigen::MatrixXd K_A = llt.solve(PHt.topRows(n_active).transpose()).transpose();
  Eigen::VectorXd dx_new = Eigen::VectorXd::Zero(n);
  dx_new.head(n_active) = K_A * r;
  if (!dx_new.allFinite()) return false;
  dx = std::move(dx_new);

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
  return true;
}

void compressMeasurement(Eigen::MatrixXd& H, Eigen::VectorXd& r) {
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

}  // namespace ekf_vio::msckf
