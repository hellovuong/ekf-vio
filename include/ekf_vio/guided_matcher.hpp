// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/camera_model.hpp"

#include <Eigen/Dense>

#include <opencv2/core.hpp>

#include <vector>

namespace ekf_vio {

// ===========================================================================
//  Left-to-right matching along the epipolar curve of the current rig estimate
//  (sensor model, stage 5).
//
//  A left pixel has the unit ray b = π₀⁻¹(u_l).  A point at inverse range λ on
//  it is b/λ in the left camera, and R_S b/λ + p_S in the right one, so its right
//  pixel is
//      c(λ) = π₁(R_S b + λ p_S),   λ ∈ [0, 1/r_min]
//  (λ = 0: infinitely far).  For a rectified pair c is the image row; for the
//  fisheye pair it is a curve.
//
//  1. Seed: λ from the feature's range in the previous frame if it has one,
//     otherwise the best ZNCC along c, sampled at most 1 px apart.
//  2. Refine in two dimensions with Lucas-Kanade from the seed: a full right
//     pixel (u_r, v_r), not constrained to the curve.
//  3. Accept if the ZNCC at the refined pixel is at least min_zncc, the
//     nearest curve point has λ in range, and the distance e of the pixel from
//     the curve passes the gate
//         |e| ≤ max(min_gate_px, k σ_e),  σ_e² = nᵀ J P_S Jᵀ n,
//     n the unit normal of c there, J = ∂c/∂(θ_S, p_S) and P_S their
//     covariance from the filter.  The gate widens while the transform is
//     uncertain and never drops below min_gate_px, so a confidently wrong
//     transform cannot starve itself of the matches that would correct it.
// ===========================================================================
struct GuidedMatchParams {
  double min_range = 0.3;  // m, largest λ = 1 / min_range
  int patch = 11;          // ZNCC patch side [px]
  double min_zncc = 0.8;
  int lk_win = 15;    // LK window side [px]
  int lk_levels = 1;  // pyramid levels above the base for the refinement
  double min_gate_px = 1.0;
  double gate_sigmas = 3.0;
  double seed_window = 0.3;  // with a seed: search λ within ±30 % of it (and at least ±2 px)
  bool direct = false;       // EXPERIMENT: seeded features go to LK from c(seed), no ZNCC scan
};

struct GuidedMatch {
  bool ok = false;
  Eigen::Vector2d uv_r = Eigen::Vector2d::Zero();
  double lambda = 0.0;  // inverse range of the nearest curve point [1/m]
  double zncc = -1.0;
  double curve_dist = 0.0;  // signed distance from the curve [px]
  double gate = 0.0;        // gate used [px]
};

// Samples of c(λ) for λ from lo to hi, consecutive pixels at most max_step px apart.
// Returns (λ, pixel) pairs; points that do not project are skipped.
std::vector<std::pair<double, Eigen::Vector2d>> sampleEpipolarCurve(const StereoRig& rig,
                                                                    const Eigen::Vector3d& b,
                                                                    double lo, double hi,
                                                                    double max_step = 1.0);

// Match every left pixel.  seeds[i] < 0: no seed.  P_S (6×6, [θ_S, p_S]) may be null (gate =
// min_gate_px).  left and right are 8-bit grayscale.
extern int g_match_ecc;  // EXPERIMENT: 1 = ECC instead of LK in the left-right refinement
// EXPERIMENT patch aligners, translation only, single level.  p: in the start, out the result.
// score: zero-mean NCC at the result.  mode 1 ECC, 2 NCC grid ±radius with parabola, 3 NCC then ECC
bool alignPatch(const cv::Mat& ref, const cv::Mat& img, const cv::Point2f& p_ref, cv::Point2f& p,
                int win, int mode, int radius, double& score);
extern double g_match_t[4];  // EXPERIMENT timers [s]: seed scan, LK, gate, samples
std::vector<GuidedMatch> matchLeftToRight(const cv::Mat& left, const cv::Mat& right,
                                          const StereoRig& rig,
                                          const std::vector<Eigen::Vector2d>& left_px,
                                          const std::vector<double>& seeds,
                                          const Eigen::Matrix<double, 6, 6>* P_S,
                                          const GuidedMatchParams& params = {});

}  // namespace ekf_vio
