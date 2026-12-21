// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/patch_aligner.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>

namespace ekf_vio {

namespace {

// The centre at least one pixel inside the image (bilinear sampling)
bool inside(const cv::Mat& img, const cv::Point2f& p) {
  return p.x >= 1.0F && p.y >= 1.0F && p.x <= static_cast<float>(img.cols - 2) &&
         p.y <= static_cast<float>(img.rows - 2);
}

}  // namespace

EccResult alignEcc(const cv::Mat& ref, const cv::Point2f& p_ref, const cv::Mat& img,
                   const cv::Point2f& start, const EccParams& params) {
  EccResult r;
  r.p = start;
  const int win = params.win | 1;
  // Near the border getRectSubPix replicates the edge pixels, so only the centre must be inside
  // (as for Lucas-Kanade); a margin of the window would drop every track within 9 px of it
  if (!inside(ref, p_ref)) return r;

  // Zero-mean template with unit norm
  cv::Mat t;
  cv::getRectSubPix(ref, cv::Size(win, win), p_ref, t, CV_32F);
  t -= cv::mean(t)[0];
  const double t_norm = cv::norm(t);
  if (t_norm < 1e-3 * win) return r;  // flat
  t /= t_norm;

  const auto n = static_cast<double>(win * win);
  cv::Mat big;  // target patch with a one-pixel border for the central differences
  cv::Point2f p = start;
  for (int it = 0; it < params.max_iters; ++it) {
    if (!inside(img, p)) return r;
    cv::getRectSubPix(img, cv::Size(win + 2, win + 2), p, big, CV_32F);
    // Means of the patch and of its gradients, for the zero-mean forms
    double mi = 0.0;
    double mx = 0.0;
    double my = 0.0;
    for (int y = 1; y <= win; ++y) {
      const auto* r0 = big.ptr<float>(y - 1);
      const auto* r1 = big.ptr<float>(y);
      const auto* r2 = big.ptr<float>(y + 1);
      for (int x = 1; x <= win; ++x) {
        mi += r1[x];
        mx += 0.5 * (r1[x + 1] - r1[x - 1]);
        my += 0.5 * (r2[x] - r0[x]);
      }
    }
    mi /= n;
    mx /= n;
    my /= n;
    // GᵀG, Gᵀî, Gᵀt̂, îᵀî, t̂ᵀî
    double hxx = 0.0;
    double hxy = 0.0;
    double hyy = 0.0;
    double gix = 0.0;
    double giy = 0.0;
    double gtx = 0.0;
    double gty = 0.0;
    double ii = 0.0;
    double ti = 0.0;
    for (int y = 1; y <= win; ++y) {
      const auto* r0 = big.ptr<float>(y - 1);
      const auto* r1 = big.ptr<float>(y);
      const auto* r2 = big.ptr<float>(y + 1);
      const auto* tr = t.ptr<float>(y - 1);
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
    if (ii < 1e-9) return r;
    r.score = ti / std::sqrt(ii);
    const double det = (hxx * hyy) - (hxy * hxy);
    if (det <= 1e-9 * hxx * hyy) return r;
    // (GᵀG)⁻¹ Gᵀî and (GᵀG)⁻¹ Gᵀt̂
    const double ax = ((hyy * gix) - (hxy * giy)) / det;
    const double ay = ((hxx * giy) - (hxy * gix)) / det;
    const double bx = ((hyy * gtx) - (hxy * gty)) / det;
    const double by = ((hxx * gty) - (hxy * gtx)) / det;
    const double num = ii - ((gix * ax) + (giy * ay));
    const double den = ti - ((gtx * ax) + (gty * ay));
    // κ scales the template to the patch; a non-positive denominator (no correlation left
    // outside the gradient span) falls back to the patch norm
    const double kappa = den > 1e-12 ? num / den : std::sqrt(ii);
    const double dx = (kappa * bx) - ax;
    const double dy = (kappa * by) - ay;
    p.x += static_cast<float>(dx);
    p.y += static_cast<float>(dy);
    r.iters = it + 1;
    if (std::abs(p.x - start.x) > params.max_shift || std::abs(p.y - start.y) > params.max_shift)
      return r;
    if ((dx * dx) + (dy * dy) < params.eps * params.eps) break;
  }
  // Score at the final position
  if (!inside(img, p)) return r;
  cv::Mat b;
  cv::getRectSubPix(img, cv::Size(win, win), p, b, CV_32F);
  b -= cv::mean(b)[0];
  const double b_norm = cv::norm(b);
  if (b_norm < 1e-9) return r;
  r.score = t.dot(b) / b_norm;
  r.p = p;
  r.ok = r.score >= params.min_score;
  return r;
}

EccResult alignEccPyramid(const std::vector<cv::Mat>& ref_levels, const cv::Point2f& p_ref,
                          const std::vector<cv::Mat>& img_levels, const cv::Point2f& start,
                          const EccParams& params) {
  const std::size_t levels = std::min(ref_levels.size(), img_levels.size());
  if (levels == 0) return {};
  cv::Point2f p = start;
  // A coarse result moves the start only if it matches (ZNCC ≥ min_score); otherwise a false
  // peak at low resolution would throw a good prediction away
  const EccParams& coarse = params;
  for (std::size_t k = levels - 1; k > 0; --k) {
    const auto s = static_cast<float>(1.0 / static_cast<double>(1U << k));
    const EccResult r = alignEcc(ref_levels[k], p_ref * s, img_levels[k], p * s, coarse);
    if (r.ok) p = r.p * (1.0F / s);  // else keep the finer start
  }
  EccResult r = alignEcc(ref_levels[0], p_ref, img_levels[0], p, params);
  const double reach = params.max_shift * static_cast<double>(1U << (levels - 1));
  if (r.ok && (std::abs(r.p.x - start.x) > reach || std::abs(r.p.y - start.y) > reach))
    r.ok = false;
  return r;
}

}  // namespace ekf_vio
