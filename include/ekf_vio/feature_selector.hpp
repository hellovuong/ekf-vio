// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/camera_model.hpp"

#include <Eigen/Dense>

#include <opencv2/core.hpp>

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  Choice of new corners by the information they add on the camera motion (math doc §22).
//
//  A corner with unit ray b at inverse range λ measures a small camera motion (θ, p) through
//      H = w P [ [b]×  λ I ],   P: the two directions across b,   w = f cos θ_b / σ
//  With C the covariance that the points chosen so far leave, it multiplies the determinant of the
//  information by det(I₂ + H C Hᵀ).  Corners are taken greedily, largest factor first, divided by
//  one plus the number of features already in the corner's cell.  Near points add mostly position,
//  far ones rotation only; the determinant balances the two.
// ===========================================================================
class FeatureSelector {
 public:
  static constexpr double kMinInvRange = 0.02;  // 1/m, of a point known to be far
  using Row = Eigen::Matrix<double, 2, 6>;      // d(residual)/d(rotation, translation), whitened

  struct Known {
    cv::Point2f px;
    double inv_range = 0.0;  // 1/m, ≤ 0: unknown
  };
  struct Corner {
    cv::Point2f px;
    float score = 0.0f;    // smaller eigenvalue of the gradient matrix (Shi-Tomasi)
    std::size_t cell = 0;  // grid cell
  };

  // `tracked`: the features of this frame.  Corners have no range yet and take a weighted mean of
  // the ranges of the tracked features near them.
  FeatureSelector(const CameraModel& cam, std::span<const Known> tracked);

  // Up to `count` indices into `corners`.  `occupied` holds the features per cell and is updated;
  // `accept` has the last word on a corner (distance to the others) and is called once per choice.
  std::vector<std::size_t> select(std::span<const Corner> corners, std::size_t count,
                                  std::vector<int>& occupied,
                                  const std::function<bool(const cv::Point2f&)>& accept);

 private:
  [[nodiscard]] double inverseRangeAt(const cv::Point2f& px) const;
  [[nodiscard]] bool jacobian(const cv::Point2f& px, double score, Row& H) const;

  const CameraModel& cam_;
  std::vector<Known> ranges_;
  Eigen::Matrix<double, 6, 6> C_;  // covariance of the motion given the points so far
};

}  // namespace ekf_vio
