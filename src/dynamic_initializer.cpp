// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/dynamic_initializer.hpp"

#include "ekf_vio/math_utils.hpp"
#include "ekf_vio/profiler.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <utility>

namespace ekf_vio {

namespace {

using math::skew;

// Two unit vectors spanning the plane normal to g: the directions gravity can turn in
Eigen::Matrix<double, 3, 2> tangentBasis(const Eigen::Vector3d& g) {
  const Eigen::Vector3d n = g.normalized();
  Eigen::Matrix<double, 3, 2> E;
  E.col(0) = n.unitOrthogonal();
  E.col(1) = n.cross(E.col(0));
  return E;
}

}  // namespace

DynamicInitializer::DynamicInitializer(const Params& params, ImuState prior)
    : params_(params), prior_(std::move(prior)) {}

DynamicInitializer::Result DynamicInitializer::solve(
    const std::vector<Keyframe>& keyframes, const std::vector<ImuPreintegration>& preintegrations,
    const Eigen::MatrixXd* pose_cov) const {
  EASY_BLOCK("Linear start", profiler::colors::Purple);
  Result out;
  const auto n_kf = static_cast<Eigen::Index>(keyframes.size());
  const Eigen::Index n_pairs = n_kf - 1;
  if (std::cmp_less(keyframes.size(), std::max(params_.min_keyframes, 3)) ||
      preintegrations.size() + 1 != keyframes.size()) {
    out.status = Status::kFewKeyframes;
    return out;
  }
  const auto kf = [&](Eigen::Index i) -> const Sophus::SE3d& { return keyframes[i].T_b0_b; };
  const auto pre = [&](Eigen::Index i) -> const ImuPreintegration& { return preintegrations[i]; };

  // Every interval must have a duration and finite, positive definite noise: an empty one
  // (start() without add()) has zero covariance and would give infinite weights below.
  for (Eigen::Index i = 0; i < n_pairs; ++i) {
    const ImuPreintegration& p = pre(i);
    const bool finite = p.dv.allFinite() && p.dp.allFinite() && p.dR.matrix().allFinite() &&
                        p.J.allFinite() && p.cov.allFinite() && kf(i).matrix().allFinite() &&
                        kf(i + 1).matrix().allFinite();
    if (!finite || !(p.dt > 0.0) || !(p.cov.diagonal().minCoeff() > 0.0)) {
      out.status = Status::kBadInput;
      return out;
    }
  }

  const double st2 = params_.sigma_theta * params_.sigma_theta;
  const double sp2 = params_.sigma_p * params_.sigma_p;

  // ── Step 1: gyro bias from the rotations ────────────────────────────────────────────────
  Eigen::Vector3d b_g = prior_.b_g;
  Eigen::Vector3d b_a = prior_.b_a;
  for (int it = 0; it < 4; ++it) {
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    for (Eigen::Index i = 0; i < n_pairs; ++i) {
      const Sophus::SO3d dR = pre(i).corrected(b_g, pre(i).b_a).dR;
      const Eigen::Vector3d r = (dR.inverse() * kf(i).so3().inverse() * kf(i + 1).so3()).log();
      const Eigen::Matrix3d J = -pre(i).J.block<3, 3>(6, 0);  // ∂r_R/∂b_g, small residual
      H += J.transpose() * J;
      rhs -= J.transpose() * r;
    }
    const Eigen::Vector3d step = H.ldlt().solve(rhs);
    b_g += step;
    if (step.norm() < 1e-9) break;
  }
  out.b_g_step1 = b_g;

  // ── Step 2: velocities and gravity, linear ──────────────────────────────────────────────
  // Unknowns x = [v_0 .. v_N, g].  Rows per pair, in b0 (multiplied by R_i):
  //   v_i Δt + ½ g Δt²      = p_j − p_i − R_i Δp
  //   v_j − v_i − g Δt      = R_i Δv
  const Eigen::Index nv = 3 * n_kf;
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(6 * n_pairs, nv + 3);
  Eigen::VectorXd y = Eigen::VectorXd::Zero(6 * n_pairs);
  for (Eigen::Index i = 0; i < n_pairs; ++i) {
    const auto d = pre(i).corrected(b_g, b_a);
    const double dt = pre(i).dt;
    const Eigen::Matrix3d R_i = kf(i).rotationMatrix();
    const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
    // Scalar weights: the two row blocks have different units
    const double wp = 1.0 / std::sqrt((2.0 * sp2) + (st2 * d.dp.squaredNorm()) + pre(i).cov(0, 0));
    const double wv = 1.0 / std::sqrt((st2 * d.dv.squaredNorm()) + pre(i).cov(3, 3));
    const Eigen::Index r = 6 * i;
    A.block<3, 3>(r, 3 * i) = wp * dt * I3;
    A.block<3, 3>(r, nv) = wp * 0.5 * dt * dt * I3;
    y.segment<3>(r) = wp * (kf(i + 1).translation() - kf(i).translation() - (R_i * d.dp));
    A.block<3, 3>(r + 3, 3 * i) = -wv * I3;
    A.block<3, 3>(r + 3, 3 * (i + 1)) = wv * I3;
    A.block<3, 3>(r + 3, nv) = -wv * dt * I3;
    y.segment<3>(r + 3) = wv * (R_i * d.dv);
  }
  const Eigen::VectorXd x_lin = A.colPivHouseholderQr().solve(y);
  out.gravity_step2 = x_lin.tail<3>();
  out.gravity_norm = out.gravity_step2.norm();
  // Written so that a non-finite norm is refused too
  if (!(std::abs(out.gravity_norm - params_.gravity) <= params_.max_gravity_error)) {
    out.status = Status::kGravityNorm;
    return out;
  }

  // ── Step 3: refinement with ‖g‖ fixed and bias priors ───────────────────────────────────
  // z = [v_0 .. v_N (3 each), α (2), b_g (3), b_a (3)],  g = Exp(E α) g0
  //
  // Noise of the stacked residuals.  With the measured poses R̃_i = R_i Exp(ε_i),
  // p̃_i = p_i + η_i (ε_0 = η_0 = 0: the first keyframe defines b0), to first order
  //   r_p ← [Δp]× ε_i + R_iᵀ (η_j − η_i)
  //   r_v ← [Δv]× ε_i
  //   r_R ← ε_j − ΔRᵀ ε_i
  // so neighbouring pairs share a pose error and the covariance is block tridiagonal:
  //   C = blockdiag(cov_i) + G Σ_e Gᵀ
  // Treating the pairs as independent instead makes the bias and velocity covariance several
  // times too large (their errors telescope: the rotation over the whole window is known to
  // √2 σ_θ, not √(2N) σ_θ).  C is 9N × 9N, a few hundred rows: one dense Cholesky.
  const Eigen::Index ia = nv;
  const Eigen::Index ibg = nv + 2;
  const Eigen::Index iba = nv + 5;
  const Eigen::Index nz = nv + 8;
  const Eigen::Index nr = 9 * n_pairs;
  Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nr, 6 * n_kf);  // per keyframe: ε (3), η (3)
  Eigen::MatrixXd C = Eigen::MatrixXd::Zero(nr, nr);
  for (Eigen::Index i = 0; i < n_pairs; ++i) {
    const auto d = pre(i).corrected(b_g, b_a);
    const Eigen::Matrix3d Rt = kf(i).rotationMatrix().transpose();
    const Eigen::Index r = 9 * i;
    C.block<9, 9>(r, r) = pre(i).cov;
    if (i > 0) {
      G.block<3, 3>(r, 6 * i) = skew(d.dp);
      G.block<3, 3>(r + 3, 6 * i) = skew(d.dv);
      G.block<3, 3>(r + 6, 6 * i) = -d.dR.matrix().transpose();
      G.block<3, 3>(r, (6 * i) + 3) = -Rt;
    }
    G.block<3, 3>(r + 6, 6 * (i + 1)).setIdentity();
    G.block<3, 3>(r, (6 * (i + 1)) + 3) = Rt;
  }
  // Σ_e of all keyframes (the first one is exact) and Cov(residual noise, pose noise) = G Σ_e
  Eigen::MatrixXd GS;
  Eigen::Matrix3d cov_eps_last = st2 * Eigen::Matrix3d::Identity();
  if (pose_cov != nullptr) {
    const Eigen::Index m = 6 * n_pairs;
    if (pose_cov->rows() != m || pose_cov->cols() != m || !pose_cov->allFinite()) {
      out.status = Status::kBadInput;
      return out;
    }
    GS = Eigen::MatrixXd::Zero(nr, 6 * n_kf);
    GS.rightCols(m).noalias() = G.rightCols(m) * (*pose_cov);
    C.noalias() += GS * G.transpose();
    cov_eps_last = pose_cov->block<3, 3>(m - 6, m - 6);
  } else {
    Eigen::VectorXd sigma_e(6 * n_kf);
    for (Eigen::Index i = 0; i < n_kf; ++i)
      sigma_e.segment<6>(6 * i) << st2, st2, st2, sp2, sp2, sp2;
    GS = G * sigma_e.asDiagonal();
    // G Σ_e Gᵀ: keyframe k touches the residuals of pairs k−1 and k only
    for (Eigen::Index k = 1; k < n_kf; ++k) {
      const Eigen::Index r0 = 9 * (k - 1);
      const Eigen::Index rows = k < n_pairs ? 18 : 9;
      C.block(r0, r0, rows, rows).noalias() +=
          GS.block(r0, 6 * k, rows, 6) * G.block(r0, 6 * k, rows, 6).transpose();
    }
  }
  const Eigen::LLT<Eigen::MatrixXd> C_llt(C);
  if (C_llt.info() != Eigen::Success) {
    out.status = Status::kBadInput;
    return out;
  }

  Eigen::VectorXd v = x_lin.head(nv);
  Eigen::Vector3d g = out.gravity_step2.normalized() * params_.gravity;
  Eigen::MatrixXd H(nz, nz);
  Eigen::MatrixXd J(nr, nz);
  Eigen::MatrixXd Jw(nr, nz);  // L⁻¹ J with C = L Lᵀ
  Eigen::VectorXd r(nr);
  Eigen::Matrix<double, 3, 2> E = tangentBasis(g);
  bool converged = false;
  double chi2 = 0.0;  // rᵀC⁻¹r plus the prior terms, at the estimate H is built at
  for (int it = 0; it <= params_.iterations; ++it) {
    E = tangentBasis(g);
    const Eigen::Matrix<double, 3, 2> dg = -skew(g) * E;  // ∂g/∂α at α = 0
    J.setZero();
    for (Eigen::Index i = 0; i < n_pairs; ++i) {
      const auto d = pre(i).corrected(b_g, b_a);
      const double dt = pre(i).dt;
      const Eigen::Matrix3d Rt = kf(i).rotationMatrix().transpose();
      const Eigen::Vector3d v_i = v.segment<3>(3 * i);
      const Eigen::Vector3d v_j = v.segment<3>(3 * (i + 1));
      const Eigen::Index k = 9 * i;
      r.segment<3>(k) =
          Rt * (kf(i + 1).translation() - kf(i).translation() - (v_i * dt) - (0.5 * dt * dt * g)) -
          d.dp;
      r.segment<3>(k + 3) = Rt * (v_j - v_i - (g * dt)) - d.dv;
      r.segment<3>(k + 6) = (d.dR.inverse() * kf(i).so3().inverse() * kf(i + 1).so3()).log();
      J.block<3, 3>(k, 3 * i) = -Rt * dt;
      J.block<3, 2>(k, ia) = -0.5 * dt * dt * Rt * dg;
      J.block<3, 3>(k + 3, 3 * i) = -Rt;
      J.block<3, 3>(k + 3, 3 * (i + 1)) = Rt;
      J.block<3, 2>(k + 3, ia) = -dt * Rt * dg;
      J.block<9, 6>(k, ibg) = -pre(i).J;  // the deltas enter every residual with a minus sign
    }
    Jw = C_llt.matrixL().solve(J);
    const Eigen::VectorXd rw = C_llt.matrixL().solve(r);
    H.noalias() = Jw.transpose() * Jw;
    Eigen::VectorXd rhs = -Jw.transpose() * rw;
    // Bias priors
    const double wg = 1.0 / (params_.gyro_bias_sigma * params_.gyro_bias_sigma);
    const double wa = 1.0 / (params_.accel_bias_sigma * params_.accel_bias_sigma);
    H.block<3, 3>(ibg, ibg).diagonal().array() += wg;
    H.block<3, 3>(iba, iba).diagonal().array() += wa;
    rhs.segment<3>(ibg) -= wg * (b_g - prior_.b_g);
    rhs.segment<3>(iba) -= wa * (b_a - prior_.b_a);
    chi2 = rw.squaredNorm() + (wg * (b_g - prior_.b_g).squaredNorm()) +
           (wa * (b_a - prior_.b_a).squaredNorm());
    if (it == params_.iterations || converged) break;  // H and Jw are at the final estimate

    const Eigen::VectorXd dz = H.ldlt().solve(rhs);
    v += dz.head(nv);
    g = Sophus::SO3d::exp(E * dz.segment<2>(ia)) * g;
    g *= params_.gravity / g.norm();
    b_g += dz.segment<3>(ibg);
    b_a += dz.segment<3>(iba);
    converged =
        dz.segment<2>(ia).norm() < 1e-7 && dz.head(nv).norm() < 1e-6 && dz.tail<6>().norm() < 1e-7;
  }

  // ── Step 4: state and covariance in the gravity-aligned world ───────────────────────────
  // The estimate's error is δz = z_true − ẑ = K ν with K = H⁻¹ Jᵀ C⁻¹ and ν the residual
  // noise, so  Cov(δz) = H⁻¹  and  Cov(δz, ε_N) = K G Σ_e [·, ε_N].
  const Eigen::LDLT<Eigen::MatrixXd> H_ldlt(H);
  const Eigen::MatrixXd Sigma = H_ldlt.solve(Eigen::MatrixXd::Identity(nz, nz));
  const Eigen::MatrixXd GS_last = GS.middleCols(6 * (n_kf - 1), 3);  // Cov(ν, ε_N)
  const Eigen::MatrixXd X = H_ldlt.solve(Jw.transpose() * C_llt.matrixL().solve(GS_last));
  const Sophus::SO3d R_w_b0 = math::rotationToVertical(-g.normalized());
  const Sophus::SE3d& T_N = kf(n_kf - 1);
  const Eigen::Vector3d v_N = v.tail<3>();

  out.R_w_b0 = R_w_b0;
  out.gravity_b0 = g;
  for (Eigen::Index i = 0; i < n_kf; ++i)
    out.velocities_b0.emplace_back(v.segment<3>(3 * i));
  out.stamp = keyframes.back().stamp;
  out.x0 = prior_;
  out.x0.T_wb = Sophus::SE3d(R_w_b0 * T_N.so3(), Eigen::Vector3d::Zero());
  out.x0.v = R_w_b0 * v_N;
  out.x0.b_g = b_g;
  out.x0.b_a = b_a;

  // s = [δv_N, α̃, δb_g, δb_a, ε_N] (the tail of z and the last pose's rotation noise) and
  // its map to the filter's [δv, δθ, δb_g, δb_a].  A gravity error φ = E α̃ in b0 is the
  // attitude error R_wb0,true = R̂_wb0 Exp(−φ), and R_N,true = R̃_N Exp(−ε_N), hence
  //   δv = R_wb0 (δv_N + [v_N]× E α̃),    δθ = −R̃_Nᵀ E α̃ − ε_N      (R_true = R̂ Exp(δθ))
  Eigen::Matrix<double, 14, 14> S;
  S.topLeftCorner<11, 11>() = Sigma.bottomRightCorner<11, 11>();
  S.topRightCorner<11, 3>() = X.bottomRows<11>();
  S.bottomLeftCorner<3, 11>() = X.bottomRows<11>().transpose();
  S.bottomRightCorner<3, 3>() = cov_eps_last;
  Eigen::Matrix<double, 12, 14> T = Eigen::Matrix<double, 12, 14>::Zero();
  T.block<3, 3>(0, 0) = R_w_b0.matrix();
  T.block<3, 2>(0, 3) = R_w_b0.matrix() * skew(v_N) * E;
  T.block<3, 2>(3, 3) = -T_N.rotationMatrix().transpose() * E;
  T.block<3, 3>(3, 11) = -Eigen::Matrix3d::Identity();
  T.block<6, 6>(6, 5).setIdentity();
  const Eigen::Matrix<double, 12, 12> Pf = T * S * T.transpose();

  const Eigen::Vector3d z_body = out.x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
  out.P0.setZero();
  out.P0.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * params_.position_var;
  out.P0.block<12, 12>(3, 3) = Pf;
  // Yaw is free (about ẑ in the body)
  out.P0.block<3, 3>(6, 6) += params_.yaw_var * z_body * z_body.transpose();
  out.P0.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * params_.gyro_scale_var;
  out.P0 = 0.5 * (out.P0 + out.P0.transpose()).eval();

  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> tilt(S.block<2, 2>(3, 3).eval());
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> vel(Pf.block<3, 3>(0, 0));
  out.tilt_sigma = std::sqrt(std::max(0.0, tilt.eigenvalues().maxCoeff()));
  out.velocity_sigma = std::sqrt(std::max(0.0, vel.eigenvalues().maxCoeff()));
  // Residuals 9N and 6 prior rows against 3(N+1) + 8 unknowns
  out.chi2_per_dof = chi2 / static_cast<double>((6 * n_pairs) - 5);
  if (!out.P0.allFinite() || !std::isfinite(chi2)) {
    out.status = Status::kBadInput;
  } else if (!converged) {
    out.status = Status::kNotConverged;
  } else if (out.chi2_per_dof > params_.max_chi2_per_dof) {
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
