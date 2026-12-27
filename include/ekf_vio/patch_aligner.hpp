// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/camera_model.hpp"

#include <sophus/se3.hpp>

#include <Eigen/Dense>

#include <opencv2/core.hpp>

#include <array>
#include <cstddef>

namespace ekf_vio {

// ===========================================================================
//  Alignment of a warped patch (math doc §21).
//
//  A reference patch is first resampled with the affine map that the known motion and the feature's
//  range predict (patchWarp, makeTemplate).  What is left is a shift d, found by minimising
//      Σ (I(p + x + d) − a T(x) − b)²
//  over d, the gain a and the offset b, so an exposure step does not move the minimum.  The
//  template's gradients are projected off T and the constant once, so the normal matrix is fixed
//  and an iteration only needs five sums over the patch (inverse compositional).
//
//  A pure shift gives every pixel the same four bilinear weights, so the sums vectorise: the loops
//  are plain C++ with `omp simd`, for NEON and SSE/AVX alike.
// ===========================================================================
struct PatchTemplate {
  static constexpr int kSize = 16;  // px, offsets −8 … 7: four NEON registers of float per row
  static constexpr std::size_t kPixels = std::size_t{kSize} * kSize;
  std::array<float, kPixels> value{};  // zero mean
  std::array<float, kPixels> gx{};     // gradients, projected off `value` and the constant
  std::array<float, kPixels> gy{};
  float energy = 0.0f;  // Σ value²
  float gxx = 0.0f;     // Σ gx², Σ gx gy, Σ gy²
  float gxy = 0.0f;
  float gyy = 0.0f;
};

// Resample `source` around `center`; `source_from_target` maps offsets in the target image to
// offsets in the source.  False if the patch leaves the image, is flat, or has texture in one
// direction only.
bool makeTemplate(const cv::Mat& source, const Eigen::Vector2d& center,
                  const Eigen::Matrix2d& source_from_target, PatchTemplate& out);

struct PatchAlignment {
  bool converged = false;
  double zncc = -1.0;  // at the last evaluated position
};

// Shift `px` until the template matches `image` there.
PatchAlignment alignPatch(const PatchTemplate& tmpl, const cv::Mat& image, Eigen::Vector2d& px);

// Affine map of pixel offsets from camera `from` to camera `to` (T = to ← from) around `px`, for a
// surface of constant inverse range.  False if a point does not project, or if the patch changes its
// area by more than 2.5 times.
bool patchWarp(const CameraModel& from, const CameraModel& to, const Sophus::SE3d& T,
               const Eigen::Vector2d& px, double inv_range, Eigen::Matrix2d& to_from);

// ZNCC of a size × size patch (size odd) with the image at px.  `unit` holds the patch with zero
// mean and unit norm.  −1 if the patch leaves the image or the image is flat there.
double znccAt(const float* unit, int size, const cv::Mat& image, const Eigen::Vector2d& px);

}  // namespace ekf_vio
