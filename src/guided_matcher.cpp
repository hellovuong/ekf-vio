// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/guided_matcher.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <chrono>

namespace ekf_vio {
double g_match_t[4] = {0, 0, 0, 0};
int g_match_ecc = 0;

namespace {
// zero-mean, unit-norm template; false if flat
bool unitTemplate(const cv::Mat& ref, const cv::Point2f& p, int win, cv::Mat& t) {
  cv::getRectSubPix(ref, cv::Size(win, win), p, t, CV_32F);
  t -= cv::mean(t)[0];
  const double n = cv::norm(t);
  if (n < 1e-3 * win) return false;
  t /= n;
  return true;
}
bool eccStep(const cv::Mat& t, const cv::Mat& img, cv::Point2f& p, int win, int iters,
             double& score) {
  cv::Mat big;
  const cv::Point2f p0 = p;
  score = -1.0;
  for (int it = 0; it < iters; ++it) {
    if (p.x < win || p.y < win || p.x > img.cols - win - 1 || p.y > img.rows - win - 1) return false;
    cv::getRectSubPix(img, cv::Size(win + 2, win + 2), p, big, CV_32F);
    double mi = 0;
    double mx = 0;
    double my = 0;
    const int n = win * win;
    for (int y = 1; y <= win; ++y) {
      const float* r0 = big.ptr<float>(y - 1);
      const float* r1 = big.ptr<float>(y);
      const float* r2 = big.ptr<float>(y + 1);
      for (int x = 1; x <= win; ++x) {
        mi += r1[x];
        mx += 0.5 * (r1[x + 1] - r1[x - 1]);
        my += 0.5 * (r2[x] - r0[x]);
      }
    }
    mi /= n;
    mx /= n;
    my /= n;
    double hxx = 0, hxy = 0, hyy = 0, gix = 0, giy = 0, gtx = 0, gty = 0, ii = 0, ti = 0;
    for (int y = 1; y <= win; ++y) {
      const float* r0 = big.ptr<float>(y - 1);
      const float* r1 = big.ptr<float>(y);
      const float* r2 = big.ptr<float>(y + 1);
      const float* tr = t.ptr<float>(y - 1);
      for (int x = 1; x <= win; ++x) {
        const double i = r1[x] - mi;
        const double gx = (0.5 * (r1[x + 1] - r1[x - 1])) - mx;
        const double gy = (0.5 * (r2[x] - r0[x])) - my;
        const double tv = tr[x - 1];
        hxx += gx * gx;
        hxy += gx * gy;
        hyy += gy * gy;
        gix += gx * i;
        giy += gy * i;
        gtx += gx * tv;
        gty += gy * tv;
        ii += i * i;
        ti += tv * i;
      }
    }
    if (ii < 1e-6) return false;
    score = ti / std::sqrt(ii);
    const double det = (hxx * hyy) - (hxy * hxy);
    if (det < 1e-9 * hxx * hyy || det <= 0.0) return false;
    // H⁻¹ Gᵀi and H⁻¹ Gᵀt
    const double ax = ((hyy * gix) - (hxy * giy)) / det;
    const double ay = ((hxx * giy) - (hxy * gix)) / det;
    const double bx = ((hyy * gtx) - (hxy * gty)) / det;
    const double by = ((hxx * gty) - (hxy * gtx)) / det;
    const double num = ii - ((gix * ax) + (giy * ay));
    const double den = ti - ((gtx * ax) + (gty * ay));
    const double lambda = den > 1e-9 ? num / den : std::sqrt(ii);
    const double dx = (lambda * bx) - ax;
    const double dy = (lambda * by) - ay;
    p.x += static_cast<float>(dx);
    p.y += static_cast<float>(dy);
    if (std::abs(p.x - p0.x) > 4.0f || std::abs(p.y - p0.y) > 4.0f) return false;
    if ((dx * dx) + (dy * dy) < 1e-4) break;
  }
  return true;
}
bool nccGrid(const cv::Mat& t, const cv::Mat& img, cv::Point2f& p, int win, int radius,
             double& score) {
  const int side = win + (2 * radius);
  if (p.x < side || p.y < side || p.x > img.cols - side - 1 || p.y > img.rows - side - 1)
    return false;
  cv::Mat big;
  cv::getRectSubPix(img, cv::Size(side, side), p, big, CV_32F);
  cv::Mat resp;
  cv::matchTemplate(big, t, resp, cv::TM_CCOEFF_NORMED);  // (2r+1)², ZNCC
  double mv = 0;
  cv::Point ml;
  cv::minMaxLoc(resp, nullptr, &mv, nullptr, &ml);
  score = mv;
  if (ml.x == 0 || ml.y == 0 || ml.x == resp.cols - 1 || ml.y == resp.rows - 1) return false;
  const auto sub = [](float a, float b, float c) {
    const float d = 2.0f * (a - (2.0f * b) + c);
    return std::abs(d) > 1e-6f ? (a - c) / d : 0.0f;
  };
  const float sx = sub(resp.at<float>(ml.y, ml.x - 1), resp.at<float>(ml.y, ml.x),
                       resp.at<float>(ml.y, ml.x + 1));
  const float sy = sub(resp.at<float>(ml.y - 1, ml.x), resp.at<float>(ml.y, ml.x),
                       resp.at<float>(ml.y + 1, ml.x));
  p.x += static_cast<float>(ml.x - radius) + sx;
  p.y += static_cast<float>(ml.y - radius) + sy;
  return true;
}
}  // namespace

bool alignPatch(const cv::Mat& ref, const cv::Mat& img, const cv::Point2f& p_ref, cv::Point2f& p,
                int win, int mode, int radius, double& score) {
  cv::Mat t;
  score = -1.0;
  if (p_ref.x < win || p_ref.y < win || p_ref.x > ref.cols - win - 1 || p_ref.y > ref.rows - win - 1)
    return false;
  if (!unitTemplate(ref, p_ref, win, t)) return false;
  if (mode == 4) {  // score only, at p
    cv::Mat b;
    cv::getRectSubPix(img, cv::Size(win, win), p, b, CV_32F);
    b -= cv::mean(b)[0];
    const double n = cv::norm(b);
    score = n > 1e-6 ? t.dot(b) / n : -1.0;
    return true;
  }
  if (mode == 1) return eccStep(t, img, p, win, 10, score);
  if (!nccGrid(t, img, p, win, radius, score)) return false;
  if (mode == 3) return eccStep(t, img, p, win, 5, score);
  return true;
}

namespace {
double nowS() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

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

// A left patch normalised once: (a − mean) / (std · n), so that the ZNCC with a patch b is
// Σ â·b / std(b) (the mean of b drops out because Σ â = 0).  Empty if the patch is flat.
cv::Mat normalisedPatch(const cv::Mat& img, const Eigen::Vector2d& uv, int size) {
  cv::Mat a;
  patchAt(img, uv, size, a);
  cv::Scalar m;
  cv::Scalar sd;
  cv::meanStdDev(a, m, sd);
  if (sd[0] < 1e-6) return {};
  return (a - m[0]) / (sd[0] * static_cast<double>(a.total()));
}

// ZNCC of a normalised left patch with the right patch at uv; `buf` is reused between calls
double zncc(const cv::Mat& a_hat, const cv::Mat& img, const Eigen::Vector2d& uv, int size,
            cv::Mat& buf) {
  if (a_hat.empty()) return -1.0;
  patchAt(img, uv, size, buf);
  cv::Scalar m;
  cv::Scalar sd;
  cv::meanStdDev(buf, m, sd);
  if (sd[0] < 1e-6) return -1.0;
  return a_hat.dot(buf) / sd[0];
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

std::vector<GuidedMatch> matchLeftToRight(const cv::Mat& left, const cv::Mat& right,
                                          const StereoRig& rig,
                                          const std::vector<Eigen::Vector2d>& left_px,
                                          const std::vector<double>& seeds,
                                          const Eigen::Matrix<double, 6, 6>* P_S,
                                          const GuidedMatchParams& params) {
  const std::size_t n = left_px.size();
  std::vector<GuidedMatch> out(n);
  const double lambda_max = 1.0 / params.min_range;
  const double margin = (0.5 * params.patch) + 1.0;

  std::vector<Eigen::Vector3d> rays(n);
  std::vector<cv::Mat> lpatch(n);
  std::vector<cv::Point2f> lk_left;
  std::vector<cv::Point2f> lk_right;
  std::vector<std::size_t> lk_index;
  cv::Mat rbuf;  // right patch, reused

  // 1. Seed along the curve
  const double t_a = nowS();
  for (std::size_t i = 0; i < n; ++i) {
    if (!rig.cam0.inImage(left_px[i], margin) || !rig.cam0.unproject(left_px[i], rays[i])) continue;
    lpatch[i] = normalisedPatch(left, left_px[i], params.patch);
    if (lpatch[i].empty()) continue;  // flat patch: nothing to match
    double lo = 0.0;
    double hi = lambda_max;
    const bool seeded = i < seeds.size() && seeds[i] > 0.0;
    if (seeded && params.direct) {
      Eigen::Vector2d uv0;
      if (!curvePoint(rig, rays[i], std::min(seeds[i], lambda_max), uv0) ||
          !rig.cam1.inImage(uv0, margin))
        continue;
      lk_left.emplace_back(static_cast<float>(left_px[i].x()), static_cast<float>(left_px[i].y()));
      lk_right.emplace_back(static_cast<float>(uv0.x()), static_cast<float>(uv0.y()));
      lk_index.push_back(i);
      continue;
    }
    if (seeded) {
      lo = std::max(0.0, seeds[i] * (1.0 - params.seed_window));
      hi = std::min(lambda_max, seeds[i] * (1.0 + params.seed_window));
    }
    const auto curve = sampleEpipolarCurve(rig, rays[i], lo, hi);
    double best = -2.0;
    Eigen::Vector2d best_uv;
    g_match_t[3] += static_cast<double>(curve.size());
    for (const auto& [lambda, uv] : curve) {
      if (!rig.cam1.inImage(uv, margin)) continue;
      const double s = zncc(lpatch[i], right, uv, params.patch, rbuf);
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
  const double t_b = nowS();
  g_match_t[0] += t_b - t_a;
  if (lk_index.empty()) return out;

  // 2. Two-dimensional refinement
  std::vector<uchar> status;
  std::vector<float> err;
  const cv::TermCriteria crit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
  if (g_match_ecc > 0) {
    status.assign(lk_left.size(), 0);
    for (std::size_t k = 0; k < lk_left.size(); ++k) {
      double sc = 0.0;
      cv::Point2f q = lk_right[k];
      if (alignPatch(left, right, lk_left[k], q, params.lk_win, g_match_ecc, 3, sc)) {
        lk_right[k] = q;
        status[k] = 1;
      }
    }
  } else {
  cv::calcOpticalFlowPyrLK(left, right, lk_left, lk_right, status, err,
                             cv::Size(params.lk_win, params.lk_win), params.lk_levels, crit,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
  }

  const double t_c = nowS();
  g_match_t[1] += t_c - t_b;
  // 3. Checks and gate
  for (std::size_t k = 0; k < lk_index.size(); ++k) {
    if (!status[k]) continue;
    const std::size_t i = lk_index[k];
    GuidedMatch& m = out[i];
    m.uv_r = Eigen::Vector2d(lk_right[k].x, lk_right[k].y);
    if (!rig.cam1.inImage(m.uv_r, margin)) continue;
    m.zncc = zncc(lpatch[i], right, m.uv_r, params.patch, rbuf);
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
  g_match_t[2] += nowS() - t_c;
  return out;
}

}  // namespace ekf_vio
