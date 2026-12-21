// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace ekf_vio {

// ===========================================================================
//  ECC patch alignment (frontend stage 4)
//
//  Enhanced correlation coefficient (Evangelidis and Psarakis, 2008), for a
//  translation.  A square patch T of the reference image at p_ref is found in
//  the target image near a start p by maximising the zero-mean normalised
//  correlation
//      ρ(p) = t̂ᵀ î(p) / ‖î(p)‖,
//  t̂ the zero-mean template scaled to unit norm, î(p) the zero-mean target
//  patch.  ρ does not change under I → a I + b, so a change of exposure
//  between the images (auto-exposure, or the two cameras of a stereo pair)
//  does not bias the result, which it does for Lucas-Kanade's sum of squared
//  differences.  With î(p + Δ) ≈ î + G Δ (G the zero-mean gradients of the
//  target patch, n × 2) the maximum over Δ of the linearised ρ is
//      Δ = (GᵀG)⁻¹ Gᵀ (κ t̂ − î),
//      κ = (‖î‖² − îᵀ P î) / (t̂ᵀ î − t̂ᵀ P î),   P = G (GᵀG)⁻¹ Gᵀ,
//  iterated from p.  It is a local method: the start must be within a few
//  pixels (the motion prior gives 0.12 px median, 1.3 px at the 99th
//  percentile).
// ===========================================================================
struct EccParams {
  int win = 15;  // patch side [px], odd
  int max_iters = 10;
  double max_shift = 4.0;  // px from the start, larger: fail
  double eps = 0.01;       // px, stop when a step is smaller
  double min_score = 0.8;  // lowest ZNCC accepted
};

struct EccResult {
  bool ok = false;
  cv::Point2f p;        // aligned position in the target image
  double score = -1.0;  // ZNCC at p
  int iters = 0;
};

// ref and img: 8-bit or 32-bit float, one channel.  Fails if either patch leaves its image, the
// template is flat, the gradient matrix is singular, the step leaves max_shift, or the final
// ZNCC is below min_score.
EccResult alignEcc(const cv::Mat& ref, const cv::Point2f& p_ref, const cv::Mat& img,
                   const cv::Point2f& start, const EccParams& params = {});

// Coarse to fine: ref_levels[k] and img_levels[k] are the images at scale 1/2^k (k = 0 the full
// image).  Aligns at the coarsest level from start / 2^k, then refines level by level; only the
// final, full-resolution result is tested against min_score.  A single level only has the basin
// of its window: from 3 px a quarter of the starts on TUM-VI converge to a wrong optimum, biased
// towards the start (0.16 px on average); with one coarser level the bias is 0.003 px.
EccResult alignEccPyramid(const std::vector<cv::Mat>& ref_levels, const cv::Point2f& p_ref,
                          const std::vector<cv::Mat>& img_levels, const cv::Point2f& start,
                          const EccParams& params = {});

}  // namespace ekf_vio
