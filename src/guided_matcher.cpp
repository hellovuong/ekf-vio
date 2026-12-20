// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/guided_matcher.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace ekf_vio {

namespace {

bool curvePoint(const StereoRig& rig, const Eigen::Vector3d& b, double lambda, Eigen::Vector2d& uv) {
  const Eigen::Vector3d p = (rig.T_c1_c0.so3() * b) + (lambda * rig.T_c1_c0.translation());
  return rig.cam1.project(p, uv);
}

// Zero-mean normalised cross-correlation of two equally sized float patches
double zncc(const cv::Mat& a, const cv::Mat& b) {
  cv::Scalar ma;
  cv::Scalar sa;
  cv::Scalar mb;
  cv::Scalar sb;
  cv::meanStdDev(a, ma, sa);
  cv::meanStdDev(b, mb, sb);
  if (sa[0] < 1e-6 || sb[0] < 1e-6) return -1.0;
  const double n = static_cast<double>(a.total());
  const double cov = (a - ma[0]).dot(b - mb[0]) / n;
  return cov / (sa[0] * sb[0]);
}

cv::Mat patchAt(const cv::Mat& img, const Eigen::Vector2d& uv, int size) {
  cv::Mat out;
  cv::getRectSubPix(img, cv::Size(size, size), cv::Point2f(static_cast<float>(uv.x()),
                                                           static_cast<float>(uv.y())),
                    out, CV_32F);
  return out;
}

}  // namespace

std::vector<std::pair<double, Eigen::Vector2d>> sampleEpipolarCurve(const StereoRig& rig,
                                                                    const Eigen::Vector3d& b,
                                                                    double lo, double hi,
                                                                    double max_step) {
  std::vector<std::pair<double, Eigen::Vector2d>> out;
  const double base = std::max((hi - lo) / 64.0, 1e-6);
  // Below this the curve has a jump (the projection leaves its domain and comes back, or the
  // fisheye model folds near max_theta): accept the gap instead of refining forever.
  const double floor = base * 1e-4;
  constexpr int kMaxSamples = 20000;
  double lambda = lo;
  double step = base;
  Eigen::Vector2d uv;
  if (curvePoint(rig, b, lambda, uv)) out.emplace_back(lambda, uv);
  for (int it = 0; lambda < hi && it < kMaxSamples; ++it) {
    double next = std::min(hi, lambda + step);
    Eigen::Vector2d uv_next;
    bool ok = curvePoint(rig, b, next, uv_next);
    // Halve the step until the pixel moves at most max_step
    while (ok && !out.empty() && (uv_next - out.back().second).norm() > max_step &&
           step > floor) {
      step *= 0.5;
      next = std::min(hi, lambda + step);
      ok = curvePoint(rig, b, next, uv_next);
    }
    if (ok) {
      const double moved = out.empty() ? 0.0 : (uv_next - out.back().second).norm();
      out.emplace_back(next, uv_next);
      if (moved > max_step) {
        step = base;  // a jump: start the next segment with the base step
      } else if (moved < 0.5 * max_step) {
        step *= 2.0;
      }
    } else {
      step = base;  // outside the model's domain: move on
    }
    lambda = next;
  }
  return out;
}

std::vector<GuidedMatch> matchLeftToRight(const cv::Mat& left, const cv::Mat& right,
                                          const StereoRig& rig,
                                          const std::vector<Eigen::Vector2d>& left_px,
                                          const std::vector<double>& seeds,
                                          const Eigen::Matrix<double, 6, 6>* P_S,
                                          const GuidedMatchParams& params) {
  const std::size_t n = left_px.size();
  std::vector<GuidedMatch> out(n);
  const double lambda_max = 1.0 / params.min_range;
  const double margin = 0.5 * params.patch + 1.0;

  std::vector<Eigen::Vector3d> rays(n);
  std::vector<cv::Mat> lpatch(n);
  std::vector<cv::Point2f> lk_left;
  std::vector<cv::Point2f> lk_right;
  std::vector<std::size_t> lk_index;

  // 1. Seed along the curve
  for (std::size_t i = 0; i < n; ++i) {
    if (!rig.cam0.inImage(left_px[i], margin) || !rig.cam0.unproject(left_px[i], rays[i])) continue;
    lpatch[i] = patchAt(left, left_px[i], params.patch);
    double lo = 0.0;
    double hi = lambda_max;
    const bool seeded = i < seeds.size() && seeds[i] > 0.0;
    if (seeded) {
      lo = std::max(0.0, seeds[i] * (1.0 - params.seed_window));
      hi = std::min(lambda_max, seeds[i] * (1.0 + params.seed_window));
    }
    const auto curve = sampleEpipolarCurve(rig, rays[i], lo, hi);
    double best = -2.0;
    Eigen::Vector2d best_uv;
    for (const auto& [lambda, uv] : curve) {
      if (!rig.cam1.inImage(uv, margin)) continue;
      const double s = zncc(lpatch[i], patchAt(right, uv, params.patch));
      if (s > best) {
        best = s;
        best_uv = uv;
      }
    }
    if (best < params.min_zncc - 0.2) continue;  // nothing like the patch on the curve
    lk_left.emplace_back(static_cast<float>(left_px[i].x()), static_cast<float>(left_px[i].y()));
    lk_right.emplace_back(static_cast<float>(best_uv.x()), static_cast<float>(best_uv.y()));
    lk_index.push_back(i);
  }
  if (lk_index.empty()) return out;

  // 2. Two-dimensional refinement
  std::vector<uchar> status;
  std::vector<float> err;
  const cv::TermCriteria crit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
  cv::calcOpticalFlowPyrLK(left, right, lk_left, lk_right, status, err,
                           cv::Size(params.lk_win, params.lk_win), params.lk_levels, crit,
                           cv::OPTFLOW_USE_INITIAL_FLOW);

  // 3. Checks and gate
  for (std::size_t k = 0; k < lk_index.size(); ++k) {
    if (!status[k]) continue;
    const std::size_t i = lk_index[k];
    GuidedMatch& m = out[i];
    m.uv_r = Eigen::Vector2d(lk_right[k].x, lk_right[k].y);
    if (!rig.cam1.inImage(m.uv_r, margin)) continue;
    m.zncc = zncc(lpatch[i], patchAt(right, m.uv_r, params.patch));
    // Nearest point of the curve: densest sampling over the full range, then the segment
    const auto curve = sampleEpipolarCurve(rig, rays[i], 0.0, lambda_max, 0.5);
    double best_d = std::numeric_limits<double>::infinity();
    Eigen::Vector2d normal = Eigen::Vector2d::UnitY();
    for (std::size_t j = 0; j + 1 < curve.size(); ++j) {
      const Eigen::Vector2d a = curve[j].second;
      const Eigen::Vector2d d = curve[j + 1].second - a;
      const double len2 = d.squaredNorm();
      const double t = len2 > 0.0 ? std::clamp((m.uv_r - a).dot(d) / len2, 0.0, 1.0) : 0.0;
      const Eigen::Vector2d q = a + t * d;
      const double dist = (m.uv_r - q).norm();
      if (dist < best_d) {
        best_d = dist;
        m.lambda = curve[j].first + t * (curve[j + 1].first - curve[j].first);
        if (len2 > 0.0) normal = Eigen::Vector2d(-d.y(), d.x()) / std::sqrt(len2);
        m.curve_dist = (m.uv_r - q).dot(normal);
      }
    }
    if (!std::isfinite(best_d)) continue;
    // σ_e² = nᵀ J P_S Jᵀ n,  J = ∂c/∂(θ_S, p_S) by central differences
    double var = 0.0;
    if (P_S != nullptr) {
      Eigen::Matrix<double, 2, 6> J;
      constexpr double h = 1e-6;
      bool ok = true;
      for (int c = 0; c < 6 && ok; ++c) {
        StereoRig rp = rig;
        StereoRig rm = rig;
        Eigen::Vector3d d = Eigen::Vector3d::Zero();
        d(c % 3) = h;
        if (c < 3) {
          rp.T_c1_c0.so3() = rig.T_c1_c0.so3() * Sophus::SO3d::exp(d);
          rm.T_c1_c0.so3() = rig.T_c1_c0.so3() * Sophus::SO3d::exp(-d);
        } else {
          rp.T_c1_c0.translation() += d;
          rm.T_c1_c0.translation() -= d;
        }
        Eigen::Vector2d up;
        Eigen::Vector2d um;
        ok = curvePoint(rp, rays[i], m.lambda, up) && curvePoint(rm, rays[i], m.lambda, um);
        J.col(c) = (up - um) / (2.0 * h);
      }
      if (ok) var = normal.dot(J * (*P_S) * J.transpose() * normal);
    }
    m.gate = std::max(params.min_gate_px, params.gate_sigmas * std::sqrt(std::max(var, 0.0)));
    m.ok = m.zncc >= params.min_zncc && m.lambda >= 0.0 && m.lambda <= lambda_max &&
           std::abs(m.curve_dist) <= m.gate;
  }
  return out;
}

}  // namespace ekf_vio
