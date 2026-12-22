// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/stereo_window.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <ekf_vio/math_utils.hpp>
#include <numbers>
#include <unordered_map>
#include <utility>

namespace ekf_vio {

namespace {

using math::skew;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
using Vector6 = Eigen::Matrix<double, 6, 1>;

using Observation = StereoWindow::Observation;
using Landmark = StereoWindow::Landmark;

// One pixel pair: residual (in units of σ) and its Jacobians against the pose and the point
struct Row {
  Eigen::Vector2d r;
  Eigen::Matrix<double, 2, 6> J_pose;
  Eigen::Matrix<double, 2, 3> J_point;
};

// Residual rows of one observation (left, and right if stereo).  Returns the number of rows.
int rows(const Observation& o, const Sophus::SE3d& T, const Eigen::Vector3d& X,
         const StereoRig& rig, double inv_sigma, std::array<Row, 2>& out) {
  const Eigen::Matrix3d Rt = T.rotationMatrix().transpose();
  const Eigen::Vector3d p0 = Rt * (X - T.translation());
  Eigen::Matrix<double, 3, 6> dp0;
  dp0 << skew(p0), -Rt;
  int n = 0;
  Eigen::Vector2d uv;
  Eigen::Matrix<double, 2, 3> J;
  if (o.use_left && rig.cam0.project(p0, uv, &J)) {
    out[n].r = (uv - o.uv_l) * inv_sigma;
    out[n].J_pose = J * dp0 * inv_sigma;
    out[n].J_point = J * Rt * inv_sigma;
    ++n;
  }
  if (o.stereo && o.use_right) {
    const Eigen::Matrix3d R_s = rig.T_c1_c0.rotationMatrix();
    const Eigen::Vector3d p1 = rig.T_c1_c0 * p0;
    if (rig.cam1.project(p1, uv, &J)) {
      out[n].r = (uv - o.uv_r) * inv_sigma;
      out[n].J_pose = J * R_s * dp0 * inv_sigma;
      out[n].J_point = J * R_s * Rt * inv_sigma;
      ++n;
    }
  }
  return n;
}

// Huber: weight of a row and its contribution to the cost
// First column of the pose of frame f (frame 0 is fixed and has none)
Eigen::Index col(int f) {
  return 6 * static_cast<Eigen::Index>(f - 1);
}

double huberWeight(double norm, double k) {
  return norm <= k ? 1.0 : k / norm;
}
double huberCost(double norm, double k) {
  return norm <= k ? norm * norm : (2.0 * k * norm) - (k * k);
}

Sophus::SE3d retract(const Sophus::SE3d& T, const Vector6& d) {
  return {T.so3() * Sophus::SO3d::exp(d.head<3>()), T.translation() + d.tail<3>()};
}

double totalCost(const std::vector<Landmark>& lms, const std::vector<Sophus::SE3d>& poses,
                 const StereoRig& rig, double inv_sigma, double k) {
  double cost = 0.0;
  std::array<Row, 2> row;
  for (const Landmark& lm : lms) {
    if (!lm.known) continue;
    for (const Observation& o : lm.obs) {
      const int n = rows(o, poses[static_cast<std::size_t>(o.frame)], lm.X, rig, inv_sigma, row);
      for (int i = 0; i < n; ++i)
        cost += huberCost(row[static_cast<std::size_t>(i)].r.norm(), k);
    }
  }
  return cost;
}

}  // namespace

StereoWindow::Result StereoWindow::solve(const std::vector<Frame>& frames,
                                         const StereoRig& rig) const {
  Result out;
  const int n_frames = static_cast<int>(frames.size());
  if (n_frames < 2) return out;
  const double inv_sigma = 1.0 / params_.pixel_sigma;
  const double k = params_.huber;

  // ── Tracks ──────────────────────────────────────────────────────────────────────────────
  std::unordered_map<int, std::size_t> index;
  std::vector<Landmark> all;
  for (int f = 0; f < n_frames; ++f) {
    for (const Feature& ft : frames[static_cast<std::size_t>(f)].features) {
      auto [it, added] = index.try_emplace(ft.id, all.size());
      if (added) all.emplace_back();
      Observation o;
      o.frame = f;
      o.uv_l = Eigen::Vector2d(ft.u_l, ft.v_l);
      o.uv_r = Eigen::Vector2d(ft.u_r, ft.v_r);
      o.stereo = ft.stereo;
      o.p_c = ft.p_c;
      all[it->second].obs.push_back(o);
    }
  }
  // Long tracks with at least one stereo observation of usable depth
  const auto usable = [&](const Observation& o) {
    return o.stereo && o.p_c.allFinite() && o.p_c.z() > params_.min_depth &&
           o.p_c.norm() < params_.max_depth;
  };
  std::vector<Landmark> lms;
  for (Landmark& lm : all) {
    if (std::cmp_less(lm.obs.size(), params_.min_frames)) continue;
    if (std::ranges::none_of(lm.obs, usable)) continue;
    lms.push_back(std::move(lm));
  }
  std::ranges::stable_sort(
      lms, [](const Landmark& a, const Landmark& b) { return a.obs.size() > b.obs.size(); });
  // The longest tracks up to the budget; then, for frames that got fewer than twice the
  // minimum (the tracks of a frame late in the window are short), the longest of their own.
  if (std::cmp_greater(lms.size(), params_.max_landmarks)) {
    std::vector<int> per_frame(static_cast<std::size_t>(n_frames), 0);
    std::vector<Landmark> kept;
    const auto take = [&](Landmark& lm) {
      for (const Observation& o : lm.obs) {
        ++per_frame[static_cast<std::size_t>(o.frame)];
      }
      kept.push_back(lm);
      lm.obs.clear();  // marks it as taken
    };
    for (std::size_t i = 0; std::cmp_less(i, params_.max_landmarks); ++i)
      take(lms[i]);
    for (auto i = static_cast<std::size_t>(params_.max_landmarks); i < lms.size(); ++i) {
      const bool needed = std::ranges::any_of(lms[i].obs, [&](const Observation& o) {
        return per_frame[static_cast<std::size_t>(o.frame)] < 2 * params_.min_points;
      });
      if (needed) take(lms[i]);
    }
    lms = std::move(kept);
  }

  // ── Start values: pose by pose ──────────────────────────────────────────────────────────
  std::vector<Sophus::SE3d> poses(static_cast<std::size_t>(n_frames));
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> seen(
      static_cast<std::size_t>(n_frames));  // per frame: (landmark, observation)
  for (std::size_t l = 0; l < lms.size(); ++l) {
    for (std::size_t j = 0; j < lms[l].obs.size(); ++j)
      seen[static_cast<std::size_t>(lms[l].obs[j].frame)].emplace_back(l, j);
  }

  std::array<Row, 2> row;
  for (int f = 0; f < n_frames; ++f) {
    const auto fi = static_cast<std::size_t>(f);
    Sophus::SE3d& T = poses[fi];
    if (f > 0) {
      T = poses[fi - 1];
      int used = 0;
      for (int it = 0; it < 10; ++it) {
        Matrix6 H = Matrix6::Zero();
        Vector6 b = Vector6::Zero();
        used = 0;
        for (const auto& [l, j] : seen[fi]) {
          if (!lms[l].known) continue;
          const int n = rows(lms[l].obs[j], T, lms[l].X, rig, inv_sigma, row);
          used += static_cast<int>(n > 0);
          for (int i = 0; i < n; ++i) {
            const Row& r = row[static_cast<std::size_t>(i)];
            const double w = huberWeight(r.r.norm(), k);
            H += w * r.J_pose.transpose() * r.J_pose;
            b -= w * r.J_pose.transpose() * r.r;
          }
        }
        if (used < params_.min_points) return out;
        H.diagonal().array() += 1e-9;
        const Vector6 d = H.ldlt().solve(b);
        if (!d.allFinite()) return out;
        T = retract(T, d);
        if (d.norm() < 1e-8) break;
      }
    }
    for (const auto& [l, j] : seen[fi]) {
      if (lms[l].known || !usable(lms[l].obs[j])) continue;
      lms[l].X = T * lms[l].obs[j].p_c;
      lms[l].known = true;
    }
  }

  // ── Bundle adjustment on the reduced camera system ──────────────────────────────────────
  const Eigen::Index np = 6 * static_cast<Eigen::Index>(n_frames - 1);
  Eigen::MatrixXd S(np, np);
  Eigen::VectorXd g(np);
  struct Block {
    int frame;
    Eigen::Matrix<double, 6, 3> W;
  };
  std::vector<std::vector<Block>> W(lms.size());
  std::vector<Eigen::Matrix3d> V(lms.size());
  std::vector<Eigen::Vector3d> bl(lms.size());

  // Builds S, g (with damping lambda on the landmark and pose diagonals) at the current values
  const auto build = [&](double lambda) {
    S.setZero();
    g.setZero();
    for (std::size_t l = 0; l < lms.size(); ++l) {
      W[l].clear();
      V[l].setZero();
      bl[l].setZero();
      if (!lms[l].known) continue;
      for (const Observation& o : lms[l].obs) {
        const int n =
            rows(o, poses[static_cast<std::size_t>(o.frame)], lms[l].X, rig, inv_sigma, row);
        if (n == 0) continue;
        Block blk{.frame = o.frame, .W = Eigen::Matrix<double, 6, 3>::Zero()};
        for (int i = 0; i < n; ++i) {
          const Row& r = row[static_cast<std::size_t>(i)];
          const double w = huberWeight(r.r.norm(), k);
          V[l] += w * r.J_point.transpose() * r.J_point;
          bl[l] -= w * r.J_point.transpose() * r.r;
          if (o.frame > 0) {
            const Eigen::Index a = col(o.frame);
            S.block<6, 6>(a, a) += w * r.J_pose.transpose() * r.J_pose;
            g.segment<6>(a) -= w * r.J_pose.transpose() * r.r;
            blk.W += w * r.J_pose.transpose() * r.J_point;
          }
        }
        if (o.frame > 0) W[l].push_back(blk);
      }
    }
    if (lambda > 0.0) S.diagonal() *= 1.0 + lambda;
    for (std::size_t l = 0; l < lms.size(); ++l) {
      if (!lms[l].known) continue;
      Eigen::Matrix3d Vd = V[l];
      Vd.diagonal() *= 1.0 + lambda;
      Vd.diagonal().array() += 1e-12;
      const Eigen::Matrix3d Vinv = Vd.inverse();
      V[l] = Vinv;  // kept inverted for the back substitution
      for (const Block& a : W[l]) {
        const Eigen::Matrix<double, 6, 3> Y = a.W * Vinv;
        g.segment<6>(col(a.frame)) -= Y * bl[l];
        for (const Block& b : W[l])
          S.block<6, 6>(col(a.frame), col(b.frame)) -= Y * b.W.transpose();
      }
    }
  };

  const auto optimise = [&]() {
    double cost = totalCost(lms, poses, rig, inv_sigma, k);
    double lambda = 1e-4;
    for (out.iterations = 0; out.iterations < params_.iterations; ++out.iterations) {
      build(lambda);
      const Eigen::VectorXd dp = S.ldlt().solve(g);
      if (!dp.allFinite()) return false;
      std::vector<Sophus::SE3d> new_poses = poses;
      for (int f = 1; f < n_frames; ++f) {
        new_poses[static_cast<std::size_t>(f)] =
            retract(poses[static_cast<std::size_t>(f)], dp.segment<6>(col(f)));
      }
      std::vector<Landmark> new_lms = lms;
      double max_dx = 0.0;
      for (std::size_t l = 0; l < lms.size(); ++l) {
        if (!lms[l].known) continue;
        Eigen::Vector3d rhs = bl[l];
        for (const Block& a : W[l])
          rhs -= a.W.transpose() * dp.segment<6>(col(a.frame));
        const Eigen::Vector3d dx = V[l] * rhs;
        new_lms[l].X += dx;
        max_dx = std::max(max_dx, dx.norm() / std::max(1.0, lms[l].X.norm()));
      }
      const double new_cost = totalCost(new_lms, new_poses, rig, inv_sigma, k);
      if (new_cost < cost) {
        const bool done = (cost - new_cost) < 1e-6 * cost && dp.norm() < 1e-6;
        poses = std::move(new_poses);
        lms = std::move(new_lms);
        cost = new_cost;
        lambda = std::max(lambda / 5.0, 1e-9);
        if (done) break;
      } else {
        lambda *= 10.0;
        if (lambda > 1e6) break;
      }
    }
    return true;
  };
  if (!optimise()) return out;
  // Remove the pixel pairs that do not fit, and the landmarks left with too little
  for (int round = 0; round < params_.trim_rounds; ++round) {
    double sq = 0.0;
    int n_rows = 0;
    for (const Landmark& lm : lms) {
      if (!lm.known) continue;
      for (const Observation& o : lm.obs) {
        const int n = rows(o, poses[static_cast<std::size_t>(o.frame)], lm.X, rig, inv_sigma, row);
        for (int i = 0; i < n; ++i) {
          const double norm = row[static_cast<std::size_t>(i)].r.norm();
          sq += huberWeight(norm, k) * norm * norm;
          ++n_rows;
        }
      }
    }
    if (n_rows == 0) return out;
    // Per pixel pair (two coordinates): robust scale from the Huber-weighted mean square
    const double limit =
        params_.outlier * std::max(std::sqrt(sq / (2.0 * n_rows)), 0.2) * std::numbers::sqrt2;
    int removed = 0;
    for (Landmark& lm : lms) {
      if (!lm.known) continue;
      int left = 0;
      int stereo = 0;
      for (Observation& o : lm.obs) {
        const Sophus::SE3d& T = poses[static_cast<std::size_t>(o.frame)];
        const Eigen::Vector3d p0 = T.rotationMatrix().transpose() * (lm.X - T.translation());
        Eigen::Vector2d uv;
        if (o.use_left && (!rig.cam0.project(p0, uv) || (uv - o.uv_l).norm() * inv_sigma > limit)) {
          o.use_left = false;
          ++removed;
        }
        if (o.stereo && o.use_right &&
            (!rig.cam1.project(rig.T_c1_c0 * p0, uv) || (uv - o.uv_r).norm() * inv_sigma > limit)) {
          o.use_right = false;
          ++removed;
        }
        left += static_cast<int>(o.use_left);
        stereo += static_cast<int>(o.use_left && o.stereo && o.use_right);
      }
      if (left < params_.min_frames || stereo == 0) lm.known = false;
    }
    out.removed += removed;
    if (removed == 0) break;
    if (!optimise()) return out;
  }

  // ── Covariance and statistics ───────────────────────────────────────────────────────────
  build(0.0);
  const Eigen::LDLT<Eigen::MatrixXd> S_ldlt(S);
  if (S_ldlt.info() != Eigen::Success || !S_ldlt.isPositive()) return out;
  // Convergence: the cost the linear model still promises, split by the Schur complement into
  // the landmark part Σ b_lᵀ V_l⁻¹ b_l and the pose part gᵀS⁻¹g.  The step that is left has
  // dᵀHd equal to it, so below `max_decrement` = 0.01 nothing is further than 0.1 σ from the
  // minimum.  The loop above also ends when no step improves or at the iteration limit; those
  // are not a minimum unless this holds.
  out.decrement = g.dot(S_ldlt.solve(g));
  for (std::size_t l = 0; l < lms.size(); ++l)
    if (lms[l].known) out.decrement += bl[l].dot(V[l] * bl[l]);
  if (!(out.decrement <= params_.max_decrement)) return out;
  int n_rows = 0;
  double sq = 0.0;
  double wsum = 0.0;
  int n_lm = 0;
  std::vector<int> per_frame(static_cast<std::size_t>(n_frames), 0);
  for (const Landmark& lm : lms) {
    if (!lm.known) continue;
    ++n_lm;
    for (const Observation& o : lm.obs) {
      const int n = rows(o, poses[static_cast<std::size_t>(o.frame)], lm.X, rig, inv_sigma, row);
      per_frame[static_cast<std::size_t>(o.frame)] += static_cast<int>(n > 0);
      for (int i = 0; i < n; ++i) {
        const double norm = row[static_cast<std::size_t>(i)].r.norm();
        const double w = huberWeight(norm, k);
        sq += w * norm * norm;
        wsum += w;
        ++n_rows;
      }
    }
  }
  // Every frame must still be held by enough landmarks after the outliers are gone
  if (std::ranges::min(per_frame) < params_.min_points) return out;
  const double dof = (2.0 * n_rows) - static_cast<double>(np) - (3.0 * n_lm);
  if (dof <= 0.0) return out;
  out.variance_factor = sq / dof;
  out.rms_px = params_.pixel_sigma * std::sqrt(sq / (2.0 * std::max(wsum, 1.0)));
  out.cov = S_ldlt.solve(Eigen::MatrixXd::Identity(np, np)) * out.variance_factor;
  out.cov = 0.5 * (out.cov + out.cov.transpose()).eval();
  out.landmarks = n_lm;
  out.observations = n_rows;
  out.T_c0_c = std::move(poses);
  std::erase_if(lms, [](const Landmark& lm) { return !lm.known; });
  out.landmarks_c0 = std::move(lms);
  out.ok = out.cov.allFinite();
  return out;
}

StereoWindow::BodyPoses StereoWindow::toBody(const Result& result, const StereoRig& rig) {
  BodyPoses out;
  const auto n = static_cast<Eigen::Index>(result.T_c0_c.size());
  const Sophus::SE3d T_i_c = rig.T_c0_i.inverse();
  const Eigen::Matrix3d R_ic = T_i_c.rotationMatrix();
  const Eigen::Vector3d p_ci = rig.T_c0_i.translation();
  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(6 * (n - 1), 6 * (n - 1));
  for (Eigen::Index i = 0; i < n; ++i) {
    const Sophus::SE3d& T = result.T_c0_c[static_cast<std::size_t>(i)];
    out.T_b0_b.push_back(T_i_c * T * rig.T_c0_i);
    if (i == 0) continue;
    const Eigen::Index a = 6 * (i - 1);
    M.block<3, 3>(a, a) = R_ic;
    M.block<3, 3>(a + 3, a) = -R_ic * T.rotationMatrix() * skew(p_ci);
    M.block<3, 3>(a + 3, a + 3) = R_ic;
  }
  out.cov = M * result.cov * M.transpose();
  return out;
}

}  // namespace ekf_vio
