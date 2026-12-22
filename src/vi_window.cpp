// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/vi_window.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <ekf_vio/math_utils.hpp>

namespace ekf_vio {

namespace {

using math::skew;
using Matrix9 = Eigen::Matrix<double, 9, 9>;
using Observation = StereoWindow::Observation;

struct State {
  std::vector<Sophus::SE3d> T;     // body pose of frame i in b0
  std::vector<Eigen::Vector3d> v;  // in b0
  Eigen::Vector3d g;               // in b0
  Eigen::Vector3d b_g, b_a;
  std::vector<Eigen::Vector3d> X;  // landmarks in b0
};

Eigen::Matrix<double, 3, 2> tangentBasis(const Eigen::Vector3d& g) {
  const Eigen::Vector3d n = g.normalized();
  Eigen::Matrix<double, 3, 2> E;
  E.col(0) = n.unitOrthogonal();
  E.col(1) = n.cross(E.col(0));
  return E;
}

// One pixel pair: residual in units of σ and its Jacobians against (φ, p) of the frame and
// against the landmark
struct Row {
  Eigen::Vector2d r;
  Eigen::Matrix<double, 2, 6> J_pose;
  Eigen::Matrix<double, 2, 3> J_point;
};

int pixelRows(const Observation& o, const Sophus::SE3d& T, const Eigen::Vector3d& X,
              const StereoRig& rig, double inv_sigma, std::array<Row, 2>& out) {
  const Eigen::Matrix3d Rt = T.rotationMatrix().transpose();
  const Eigen::Vector3d p_b = Rt * (X - T.translation());
  const Eigen::Matrix3d R_ci = rig.T_c0_i.rotationMatrix();
  const Eigen::Vector3d p0 = rig.T_c0_i * p_b;
  Eigen::Matrix<double, 3, 6> dp0;
  dp0 << R_ci * skew(p_b), -R_ci * Rt;
  const Eigen::Matrix3d dX = R_ci * Rt;
  int n = 0;
  Eigen::Vector2d uv;
  Eigen::Matrix<double, 2, 3> J;
  if (o.use_left && rig.cam0.project(p0, uv, &J)) {
    out[static_cast<std::size_t>(n)] = {.r = (uv - o.uv_l) * inv_sigma,
                                        .J_pose = J * dp0 * inv_sigma,
                                        .J_point = J * dX * inv_sigma};
    ++n;
  }
  if (o.stereo && o.use_right) {
    const Eigen::Matrix3d R_s = rig.T_c1_c0.rotationMatrix();
    if (rig.cam1.project(rig.T_c1_c0 * p0, uv, &J)) {
      out[static_cast<std::size_t>(n)] = {.r = (uv - o.uv_r) * inv_sigma,
                                          .J_pose = J * R_s * dp0 * inv_sigma,
                                          .J_point = J * R_s * dX * inv_sigma};
      ++n;
    }
  }
  return n;
}

double huberWeight(double norm, double k) {
  return norm <= k ? 1.0 : k / norm;
}
double huberCost(double norm, double k) {
  return norm <= k ? norm * norm : (2.0 * k * norm) - (k * k);
}

// IMU residual of the pair (i, j) in the order (p, v, θ)
Eigen::Matrix<double, 9, 1> imuResidual(const State& s, const ImuPreintegration& pre,
                                        std::size_t i) {
  const auto d = pre.corrected(s.b_g, s.b_a);
  const Sophus::SE3d& Ti = s.T[i];
  const Sophus::SE3d& Tj = s.T[i + 1];
  const Eigen::Matrix3d Rt = Ti.rotationMatrix().transpose();
  const double dt = pre.dt;
  Eigen::Matrix<double, 9, 1> r;
  r.segment<3>(0) =
      Rt * (Tj.translation() - Ti.translation() - (s.v[i] * dt) - (0.5 * dt * dt * s.g)) - d.dp;
  r.segment<3>(3) = Rt * (s.v[i + 1] - s.v[i] - (s.g * dt)) - d.dv;
  r.segment<3>(6) = (d.dR.inverse() * Ti.so3().inverse() * Tj.so3()).log();
  return r;
}

}  // namespace

VisualInertialWindow::Result VisualInertialWindow::solve(
    const std::vector<double>& stamps, const StereoWindow::Result& vision, const StereoRig& rig,
    const std::vector<ImuPreintegration>& pre, const DynamicInitializer::Result& start) const {
  Result out;
  const std::size_t nf = stamps.size();
  if (nf < 3 || !vision.ok || vision.T_c0_c.size() != nf || pre.size() + 1 != nf ||
      start.velocities_b0.size() != nf || !start.gravity_b0.allFinite() ||
      !(start.gravity_b0.norm() > 0.0)) {
    return out;
  }
  const auto n_frames = static_cast<Eigen::Index>(nf);
  const double inv_sigma = 1.0 / params_.pixel_sigma;
  const double k = params_.huber;
  const std::vector<StereoWindow::Landmark>& lms = vision.landmarks_c0;

  // ── Start values, in b0 ─────────────────────────────────────────────────────────────────
  const Sophus::SE3d T_i_c = rig.T_c0_i.inverse();
  State s;
  for (std::size_t i = 0; i < nf; ++i)
    s.T.push_back(T_i_c * vision.T_c0_c[i] * rig.T_c0_i);
  s.v = start.velocities_b0;
  s.g = start.gravity_b0.normalized() * params_.gravity;
  s.b_g = start.x0.b_g;
  s.b_a = start.x0.b_a;
  for (const auto& lm : lms)
    s.X.emplace_back(T_i_c * lm.X);

  // Square-root information of every IMU residual
  std::vector<Matrix9> sqrt_info(pre.size());
  for (std::size_t i = 0; i < pre.size(); ++i) {
    const Eigen::LLT<Matrix9> llt(pre[i].cov);
    if (llt.info() != Eigen::Success || !(pre[i].dt > 0.0)) return out;
    sqrt_info[i] = llt.matrixL().solve(Matrix9::Identity());
  }
  const double wg = 1.0 / (params_.gyro_bias_sigma * params_.gyro_bias_sigma);
  const double wa = 1.0 / (params_.accel_bias_sigma * params_.accel_bias_sigma);

  // Unknowns of the reduced system: per frame [φ, p, v], then [α, b_g, b_a]
  const Eigen::Index ng = 9 * n_frames;
  const Eigen::Index n = ng + 8;
  Eigen::MatrixXd H(n, n);
  Eigen::VectorXd b(n);
  struct Block {
    int frame;
    Eigen::Matrix<double, 6, 3> W;
  };
  std::vector<std::vector<Block>> W(lms.size());
  std::vector<Eigen::Matrix3d> Vinv(lms.size());
  std::vector<Eigen::Vector3d> bl(lms.size());
  std::array<Row, 2> row;
  Eigen::Matrix<double, 3, 2> E = tangentBasis(s.g);

  const auto pixelCost = [&](const State& st) {
    double c = 0.0;
    for (std::size_t l = 0; l < lms.size(); ++l) {
      for (const Observation& o : lms[l].obs) {
        const int m =
            pixelRows(o, st.T[static_cast<std::size_t>(o.frame)], st.X[l], rig, inv_sigma, row);
        for (int q = 0; q < m; ++q)
          c += huberCost(row[static_cast<std::size_t>(q)].r.norm(), k);
      }
    }
    return c;
  };
  const auto cost = [&](const State& st) {
    double c = pixelCost(st) + (wg * (st.b_g - prior_.b_g).squaredNorm()) +
               (wa * (st.b_a - prior_.b_a).squaredNorm());
    for (std::size_t i = 0; i < pre.size(); ++i)
      c += (sqrt_info[i] * imuResidual(st, pre[i], i)).squaredNorm();
    return c;
  };

  // Reduced normal equations at the state `st` with damping `lambda`
  const auto build = [&](const State& st, double lambda) {
    H.setZero();
    b.setZero();
    E = tangentBasis(st.g);
    const Eigen::Matrix<double, 3, 2> dg = -skew(st.g) * E;  // ∂g/∂α
    // IMU
    for (std::size_t i = 0; i < pre.size(); ++i) {
      const double dt = pre[i].dt;
      const Sophus::SE3d& Ti = st.T[i];
      const Sophus::SE3d& Tj = st.T[i + 1];
      const Eigen::Matrix3d Rt = Ti.rotationMatrix().transpose();
      const Eigen::Matrix<double, 9, 1> r = imuResidual(st, pre[i], i);
      const Eigen::Vector3d a_p =
          Rt * (Tj.translation() - Ti.translation() - (st.v[i] * dt) - (0.5 * dt * dt * st.g));
      const Eigen::Vector3d a_v = Rt * (st.v[i + 1] - st.v[i] - (st.g * dt));
      // Columns: frame i [φ p v] (0..8), frame j [φ p v] (9..17), [α b_g b_a] (18..25)
      Eigen::Matrix<double, 9, 26> J = Eigen::Matrix<double, 9, 26>::Zero();
      J.block<3, 3>(0, 0) = skew(a_p);
      J.block<3, 3>(0, 3) = -Rt;
      J.block<3, 3>(0, 6) = -Rt * dt;
      J.block<3, 3>(0, 12) = Rt;
      J.block<3, 2>(0, 18) = -0.5 * dt * dt * Rt * dg;
      J.block<3, 3>(3, 0) = skew(a_v);
      J.block<3, 3>(3, 6) = -Rt;
      J.block<3, 3>(3, 15) = Rt;
      J.block<3, 2>(3, 18) = -dt * Rt * dg;
      J.block<3, 3>(6, 0) = -(Tj.so3().inverse() * Ti.so3()).matrix();
      J.block<3, 3>(6, 9).setIdentity();
      J.block<9, 6>(0, 20) = -pre[i].J;
      const Eigen::Matrix<double, 9, 26> Jw = sqrt_info[i] * J;
      const Eigen::Matrix<double, 9, 1> rw = sqrt_info[i] * r;
      const Eigen::Matrix<double, 26, 26> JtJ = Jw.transpose() * Jw;
      const Eigen::Matrix<double, 26, 1> Jtr = Jw.transpose() * rw;
      const Eigen::Index a = 9 * static_cast<Eigen::Index>(i);
      // Frames i and j are adjacent in the state: one 18-block, then the globals
      H.block<18, 18>(a, a) += JtJ.topLeftCorner<18, 18>();
      H.block<18, 8>(a, ng) += JtJ.topRightCorner<18, 8>();
      H.block<8, 18>(ng, a) += JtJ.bottomLeftCorner<8, 18>();
      H.block<8, 8>(ng, ng) += JtJ.bottomRightCorner<8, 8>();
      b.segment<18>(a) -= Jtr.head<18>();
      b.segment<8>(ng) -= Jtr.tail<8>();
    }
    // Bias priors
    H.block<3, 3>(ng + 2, ng + 2).diagonal().array() += wg;
    H.block<3, 3>(ng + 5, ng + 5).diagonal().array() += wa;
    b.segment<3>(ng + 2) -= wg * (st.b_g - prior_.b_g);
    b.segment<3>(ng + 5) -= wa * (st.b_a - prior_.b_a);
    // Pixels
    std::vector<Eigen::Matrix3d> V(lms.size(), Eigen::Matrix3d::Zero());
    for (std::size_t l = 0; l < lms.size(); ++l) {
      W[l].clear();
      bl[l].setZero();
      for (const Observation& o : lms[l].obs) {
        const int m =
            pixelRows(o, st.T[static_cast<std::size_t>(o.frame)], st.X[l], rig, inv_sigma, row);
        if (m == 0) continue;
        Block blk{.frame = o.frame, .W = Eigen::Matrix<double, 6, 3>::Zero()};
        const Eigen::Index a = 9 * static_cast<Eigen::Index>(o.frame);
        for (int q = 0; q < m; ++q) {
          const Row& r = row[static_cast<std::size_t>(q)];
          const double w = huberWeight(r.r.norm(), k);
          V[l] += w * r.J_point.transpose() * r.J_point;
          bl[l] -= w * r.J_point.transpose() * r.r;
          H.block<6, 6>(a, a) += w * r.J_pose.transpose() * r.J_pose;
          b.segment<6>(a) -= w * r.J_pose.transpose() * r.r;
          blk.W += w * r.J_pose.transpose() * r.J_point;
        }
        W[l].push_back(blk);
      }
    }
    if (lambda > 0.0) H.diagonal() *= 1.0 + lambda;
    for (std::size_t l = 0; l < lms.size(); ++l) {
      Eigen::Matrix3d Vd = V[l];
      Vd.diagonal() *= 1.0 + lambda;
      Vd.diagonal().array() += 1e-12;
      Vinv[l] = Vd.inverse();
      for (const Block& p : W[l]) {
        const Eigen::Matrix<double, 6, 3> Y = p.W * Vinv[l];
        b.segment<6>(9 * static_cast<Eigen::Index>(p.frame)) -= Y * bl[l];
        for (const Block& q : W[l]) {
          H.block<6, 6>(9 * static_cast<Eigen::Index>(p.frame),
                        9 * static_cast<Eigen::Index>(q.frame)) -= Y * q.W.transpose();
        }
      }
    }
    // The pose of frame 0 defines b0: not an unknown
    H.topRows<6>().setZero();
    H.leftCols<6>().setZero();
    H.topLeftCorner<6, 6>().setIdentity();
    b.head<6>().setZero();
  };

  const auto apply = [&](const State& st, const Eigen::VectorXd& d) {
    State o = st;
    for (std::size_t i = 0; i < nf; ++i) {
      const Eigen::Index a = 9 * static_cast<Eigen::Index>(i);
      o.T[i] = Sophus::SE3d(st.T[i].so3() * Sophus::SO3d::exp(d.segment<3>(a)),
                            st.T[i].translation() + d.segment<3>(a + 3));
      o.v[i] += d.segment<3>(a + 6);
    }
    o.g = Sophus::SO3d::exp(E * d.segment<2>(ng)) * st.g;
    o.g *= params_.gravity / o.g.norm();
    o.b_g += d.segment<3>(ng + 2);
    o.b_a += d.segment<3>(ng + 5);
    for (std::size_t l = 0; l < lms.size(); ++l) {
      Eigen::Vector3d rhs = bl[l];
      for (const Block& p : W[l])
        rhs -= p.W.transpose() * d.segment<6>(9 * static_cast<Eigen::Index>(p.frame));
      o.X[l] += Vinv[l] * rhs;
    }
    return o;
  };

  // ── Levenberg-Marquardt ─────────────────────────────────────────────────────────────────
  const double c_vision = pixelCost(s);  // the start is the optimum of the pixels alone
  double c = cost(s);
  double lambda = 1e-4;
  for (out.iterations = 0; out.iterations < params_.iterations; ++out.iterations) {
    build(s, lambda);
    const Eigen::VectorXd d = H.ldlt().solve(b);
    if (!d.allFinite()) return out;
    State trial = apply(s, d);
    const double c_new = cost(trial);
    if (c_new < c) {
      const bool done = (c - c_new) < 1e-6 * c;
      s = std::move(trial);
      c = c_new;
      lambda = std::max(lambda / 5.0, 1e-9);
      if (done) break;
    } else {
      lambda *= 10.0;
      if (lambda > 1e6) break;  // no step improves; whether this is a minimum is tested below
    }
  }

  // ── Covariance, state and checks ────────────────────────────────────────────────────────
  build(s, 0.0);
  const Eigen::LDLT<Eigen::MatrixXd> H_ldlt(H);
  if (H_ldlt.info() != Eigen::Success) return out;
  // Convergence: the cost the linear model still promises, bᵀH⁻¹b.  A step d that is left has
  // dᵀHd equal to it, so it bounds what remains in units of the covariance: below 0.01 the
  // state is within 0.1 σ of the minimum in every direction.  A run that stalled, or stopped
  // at the iteration limit, away from a minimum has a large value and is refused.
  out.decrement = b.dot(H_ldlt.solve(b));
  const bool converged = out.decrement <= params_.max_decrement;
  // Columns of H⁻¹ for [φ_N, v_N, α, b_g, b_a]
  const Eigen::Index aN = 9 * (n_frames - 1);
  std::array<Eigen::Index, 14> idx{};
  for (Eigen::Index q = 0; q < 3; ++q) {
    idx[static_cast<std::size_t>(q)] = aN + q;          // φ_N
    idx[static_cast<std::size_t>(3 + q)] = aN + 6 + q;  // v_N
  }
  for (Eigen::Index q = 0; q < 8; ++q)
    idx[static_cast<std::size_t>(6 + q)] = ng + q;
  Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(n, 14);
  for (Eigen::Index q = 0; q < 14; ++q)
    rhs(idx[static_cast<std::size_t>(q)], q) = 1.0;
  const Eigen::MatrixXd cols = H_ldlt.solve(rhs);
  Eigen::Matrix<double, 14, 14> S;
  for (Eigen::Index q = 0; q < 14; ++q)
    S.row(q) = cols.row(idx[static_cast<std::size_t>(q)]);
  S = 0.5 * (S + S.transpose()).eval();
  if (!S.allFinite()) return out;

  const Sophus::SO3d R_w_b0 = math::rotationToVertical(-s.g.normalized());
  const Sophus::SE3d& T_N = s.T.back();
  const Eigen::Vector3d v_N = s.v.back();
  out.stamp = stamps.back();
  out.T_b0_b = s.T;
  out.x0 = prior_;
  out.x0.T_wb = Sophus::SE3d(R_w_b0 * T_N.so3(), Eigen::Vector3d::Zero());
  out.x0.v = R_w_b0 * v_N;
  out.x0.b_g = s.b_g;
  out.x0.b_a = s.b_a;

  // s = [φ_N, δv_N, α̃, δb_g, δb_a] → filter [δv, δθ, δb_g, δb_a]
  Eigen::Matrix<double, 12, 14> T = Eigen::Matrix<double, 12, 14>::Zero();
  T.block<3, 3>(0, 3) = R_w_b0.matrix();
  T.block<3, 2>(0, 6) = R_w_b0.matrix() * skew(v_N) * E;
  T.block<3, 3>(3, 0).setIdentity();
  T.block<3, 2>(3, 6) = -T_N.rotationMatrix().transpose() * E;
  T.block<6, 6>(6, 8).setIdentity();
  const Eigen::Matrix<double, 12, 12> Pf = T * S * T.transpose();
  const Eigen::Vector3d z_body = out.x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
  out.P0.setZero();
  out.P0.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * params_.position_var;
  out.P0.block<12, 12>(3, 3) = Pf;
  out.P0.block<3, 3>(6, 6) += params_.yaw_var * z_body * z_body.transpose();
  out.P0.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * params_.gyro_scale_var;
  out.P0 = 0.5 * (out.P0 + out.P0.transpose()).eval();

  // Tilt: the part of δθ normal to ẑ
  Eigen::Matrix<double, 3, 2> B;
  B.col(0) = z_body.unitOrthogonal();
  B.col(1) = z_body.cross(B.col(0));
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> tilt(
      (B.transpose() * Pf.block<3, 3>(3, 3) * B).eval());
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> vel(Pf.block<3, 3>(0, 0).eval());
  out.tilt_sigma = std::sqrt(std::max(0.0, tilt.eigenvalues().maxCoeff()));
  out.velocity_sigma = std::sqrt(std::max(0.0, vel.eigenvalues().maxCoeff()));

  double imu_sq = 0.0;
  for (std::size_t i = 0; i < pre.size(); ++i)
    imu_sq += (sqrt_info[i] * imuResidual(s, pre[i], i)).squaredNorm();
  out.imu_chi2_per_dof = imu_sq / (9.0 * static_cast<double>(pre.size()));
  out.fit_per_dof = (c - c_vision) / ((6.0 * static_cast<double>(nf)) - 11.0);
  double px_sq = 0.0;
  double px_w = 0.0;
  for (std::size_t l = 0; l < lms.size(); ++l) {
    for (const Observation& o : lms[l].obs) {
      const int m =
          pixelRows(o, s.T[static_cast<std::size_t>(o.frame)], s.X[l], rig, inv_sigma, row);
      for (int q = 0; q < m; ++q) {
        const double norm = row[static_cast<std::size_t>(q)].r.norm();
        const double w = huberWeight(norm, k);
        px_sq += w * norm * norm;
        px_w += w;
      }
    }
  }
  out.pixel_rms = params_.pixel_sigma * std::sqrt(px_sq / (2.0 * std::max(px_w, 1.0)));

  if (!out.P0.allFinite() || !std::isfinite(out.fit_per_dof)) {
    out.status = Status::kBadInput;
  } else if (!converged) {
    out.status = Status::kNotConverged;
  } else if (out.fit_per_dof > params_.max_fit_per_dof) {
    out.status = Status::kPoorFit;
  } else if (out.tilt_sigma > params_.max_tilt_sigma ||
             out.velocity_sigma > params_.max_velocity_sigma) {
    out.status = Status::kWeakExcitation;
  } else {
    out.status = Status::kAccepted;
  }
  return out;
}

}  // namespace ekf_vio
