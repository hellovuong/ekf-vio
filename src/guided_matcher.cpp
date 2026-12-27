// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/guided_matcher.hpp"

#include "ekf_vio/patch_aligner.hpp"
#include "ekf_vio/profiler.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <ranges>
#include <utility>

namespace ekf_vio {

namespace {

bool curvePoint(const StereoRig& rig, const Eigen::Vector3d& b, double lambda,
                Eigen::Vector2d& uv) {
  const Eigen::Vector3d p = (rig.T_c1_c0.so3() * b) + (lambda * rig.T_c1_c0.translation());
  return rig.cam1.project(p, uv);
}

void patchAt(const cv::Mat& img, const Eigen::Vector2d& uv, int size, cv::Mat& out) {
  cv::getRectSubPix(img, cv::Size(size, size),
                    cv::Point2f(static_cast<float>(uv.x()), static_cast<float>(uv.y())), out,
                    CV_32F);
}

// A left patch with zero mean and unit norm, as znccAt takes it.  Empty if the patch is flat.
cv::Mat normalisedPatch(const cv::Mat& img, const Eigen::Vector2d& uv, int size) {
  cv::Mat a;
  patchAt(img, uv, size, a);
  cv::Scalar m;
  cv::Scalar sd;
  cv::meanStdDev(a, m, sd);
  if (sd[0] < 1e-6) return {};
  return (a - m[0]) / (sd[0] * std::sqrt(static_cast<double>(a.total())));
}

struct NearestPoint {
  double dist = std::numeric_limits<double>::infinity();
  double signed_dist = 0.0;  // along the normal
  double lambda = 0.0;
  std::size_t segment = 0;
  Eigen::Vector2d normal = Eigen::Vector2d::UnitY();
};

// Nearest point of a sampled curve (polyline of (λ, pixel)) to uv
NearestPoint nearestOnPolyline(const std::vector<std::pair<double, Eigen::Vector2d>>& curve,
                               const Eigen::Vector2d& uv) {
  NearestPoint out;
  for (std::size_t j = 0; j + 1 < curve.size(); ++j) {
    const Eigen::Vector2d a = curve[j].second;
    const Eigen::Vector2d d = curve[j + 1].second - a;
    const double len2 = d.squaredNorm();
    const double t = len2 > 0.0 ? std::clamp((uv - a).dot(d) / len2, 0.0, 1.0) : 0.0;
    const Eigen::Vector2d q = a + (t * d);
    const double dist = (uv - q).norm();
    if (dist < out.dist) {
      out.dist = dist;
      out.segment = j;
      out.lambda = curve[j].first + (t * (curve[j + 1].first - curve[j].first));
      if (len2 > 0.0) out.normal = Eigen::Vector2d(-d.y(), d.x()) / std::sqrt(len2);
      out.signed_dist = (uv - q).dot(out.normal);
    }
  }
  return out;
}

constexpr double kCoarseStep = 4.0;  // px
constexpr double kFineStep = 0.5;    // px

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
    while (ok && !out.empty() && (uv_next - out.back().second).norm() > max_step && step > floor) {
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

namespace {

// Align the left patch, warped into the right image for its inverse range, from the predicted right
// pixel uv.  On success uv is the match.
bool alignRight(const cv::Mat& left, const cv::Mat& right, const StereoRig& rig,
                const Eigen::Vector2d& left_px, double inv_range, const GuidedMatchParams& params,
                Eigen::Vector2d& uv) {
  constexpr double kMaxShift = 3.0;  // px from the prediction
  Eigen::Matrix2d warp;
  PatchTemplate patch;
  if (!patchWarp(rig.cam0, rig.cam1, rig.T_c1_c0, left_px, inv_range, warp) ||
      !makeTemplate(left, left_px, warp.inverse(), patch)) {
    return false;
  }
  Eigen::Vector2d px = uv;
  const PatchAlignment fit = alignPatch(patch, right, px);
  if (!fit.converged || fit.zncc <= params.min_zncc || (px - uv).norm() >= kMaxShift) return false;
  uv = px;
  return true;
}

// Steps 1 to 3 of matchLeftToRight: seed, refine, check.  With `direct` the refinement of a
// seeded point starts at c(seed), without the ZNCC search.
std::vector<GuidedMatch> matchOnce(const cv::Mat& left, const cv::Mat& right, const StereoRig& rig,
                                   const std::vector<Eigen::Vector2d>& left_px,
                                   const std::vector<double>& seeds,
                                   const Eigen::Matrix<double, 6, 6>* P_S,
                                   const GuidedMatchParams& params, bool direct,
                                   const std::vector<cv::Mat>* left_pyr,
                                   const std::vector<cv::Mat>* right_pyr) {
  const std::size_t n = left_px.size();
  std::vector<GuidedMatch> out(n);
  const double lambda_max = 1.0 / params.min_range;
  const double margin = (0.5 * params.patch) + 1.0;

  std::vector<Eigen::Vector3d> rays(n);
  std::vector<cv::Mat> lpatch(n);
  std::vector<cv::Point2f> lk_left;
  std::vector<cv::Point2f> lk_right;
  std::vector<std::size_t> lk_index;
  std::vector<std::pair<std::size_t, cv::Point2f>> aligned;  // right pixels found without LK

  // 1. Seed along the curve
  for (std::size_t i = 0; i < n; ++i) {
    if (!rig.cam0.inImage(left_px[i], margin) || !rig.cam0.unproject(left_px[i], rays[i])) continue;
    lpatch[i] = normalisedPatch(left, left_px[i], params.patch);
    if (lpatch[i].empty()) continue;  // flat patch: nothing to match
    double lo = 0.0;
    double hi = lambda_max;
    const bool seeded = i < seeds.size() && seeds[i] > 0.0;
    if (seeded && direct) {
      Eigen::Vector2d uv;
      if (curvePoint(rig, rays[i], std::min(seeds[i], lambda_max), uv) &&
          rig.cam1.inImage(uv, margin)) {
        out[i].direct = true;
        if (params.align_patches &&
            alignRight(left, right, rig, left_px[i], seeds[i], params, uv)) {
          aligned.emplace_back(i,
                               cv::Point2f(static_cast<float>(uv.x()), static_cast<float>(uv.y())));
          continue;
        }
        lk_left.emplace_back(static_cast<float>(left_px[i].x()),
                             static_cast<float>(left_px[i].y()));
        lk_right.emplace_back(static_cast<float>(uv.x()), static_cast<float>(uv.y()));
        lk_index.push_back(i);
        continue;
      }
    }
    if (seeded) {
      lo = std::max(0.0, seeds[i] * (1.0 - params.seed_window));
      hi = std::min(lambda_max, seeds[i] * (1.0 + params.seed_window));
    }
    const auto curve = sampleEpipolarCurve(rig, rays[i], lo, hi);
    double best = -2.0;
    Eigen::Vector2d best_uv;
    for (const auto& [lambda, uv] : curve) {
      if (!rig.cam1.inImage(uv, margin)) continue;
      const double s = znccAt(lpatch[i].ptr<float>(), params.patch, right, uv);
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
  if (lk_index.empty() && aligned.empty()) return out;

  // 2. Two-dimensional refinement
  std::vector<uchar> status;
  std::vector<float> err;
  const cv::TermCriteria crit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
  if (lk_index.empty()) {
    // every match came from the aligner
  } else if (left_pyr != nullptr && right_pyr != nullptr) {
    cv::calcOpticalFlowPyrLK(*left_pyr, *right_pyr, lk_left, lk_right, status, err,
                             cv::Size(params.lk_win, params.lk_win), params.lk_levels, crit,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
  } else {
    cv::calcOpticalFlowPyrLK(left, right, lk_left, lk_right, status, err,
                             cv::Size(params.lk_win, params.lk_win), params.lk_levels, crit,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
  }

  for (const auto& [i, px] : aligned) {
    lk_index.push_back(i);
    lk_right.push_back(px);
    status.push_back(1);
  }

  // 3. Checks and gate
  for (std::size_t k = 0; k < lk_index.size(); ++k) {
    if (!status[k]) continue;
    const std::size_t i = lk_index[k];
    GuidedMatch& m = out[i];
    m.uv_r = Eigen::Vector2d(lk_right[k].x, lk_right[k].y);
    if (!rig.cam1.inImage(m.uv_r, margin)) continue;
    m.zncc = znccAt(lpatch[i].ptr<float>(), params.patch, right, m.uv_r);
    // Nearest point of the curve: a coarse sampling of the full range finds the segment, a
    // 0.5 px sampling of it and its neighbours gives the point.  A coarse segment is within its
    // sagitta (well under a pixel at 4 px steps) of the curve, so the nearest point lies in it
    // or next to it.
    const auto coarse = sampleEpipolarCurve(rig, rays[i], 0.0, lambda_max, kCoarseStep);
    const NearestPoint near = nearestOnPolyline(coarse, m.uv_r);
    if (!std::isfinite(near.dist)) continue;
    const std::size_t j0 = near.segment > 0 ? near.segment - 1 : 0;
    const std::size_t j1 = std::min(near.segment + 2, coarse.size() - 1);
    const auto fine =
        sampleEpipolarCurve(rig, rays[i], coarse[j0].first, coarse[j1].first, kFineStep);
    const NearestPoint best = nearestOnPolyline(fine, m.uv_r);
    if (!std::isfinite(best.dist)) continue;
    m.lambda = best.lambda;
    m.curve_dist = best.signed_dist;
    const Eigen::Vector2d normal = best.normal;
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

}  // namespace

std::vector<GuidedMatch> matchLeftToRight(
    const cv::Mat& left, const cv::Mat& right, const StereoRig& rig,
    const std::vector<Eigen::Vector2d>& left_px, const std::vector<double>& seeds,
    const Eigen::Matrix<double, 6, 6>* P_S, const GuidedMatchParams& params,
    const std::vector<cv::Mat>* left_pyr, const std::vector<cv::Mat>* right_pyr) {
  EASY_FUNCTION(profiler::colors::Blue);
  auto out = matchOnce(left, right, rig, left_px, seeds, P_S, params, true, left_pyr, right_pyr);
  // 4. A direct seed that failed (a wrong or drifted range) searches its seed window instead,
  // so a bad seed cannot keep a track mono for good.  This costs time only on failures.
  std::vector<std::size_t> retry;
  std::vector<Eigen::Vector2d> retry_px;
  std::vector<double> retry_seeds;
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (out[i].ok || !out[i].direct) continue;
    retry.push_back(i);
    retry_px.push_back(left_px[i]);
    retry_seeds.push_back(seeds[i]);
  }
  if (retry.empty()) return out;
  EASY_BLOCK("Seed window search", profiler::colors::Blue);
  const auto again =
      matchOnce(left, right, rig, retry_px, retry_seeds, P_S, params, false, left_pyr, right_pyr);
  for (const auto& [i, match] : std::views::zip(retry, again))
    out[i] = match;
  return out;
}

}  // namespace ekf_vio
