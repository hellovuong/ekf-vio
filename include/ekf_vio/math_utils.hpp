// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <cmath>

namespace ekf_vio::math {

// ---------------------------------------------------------------------------
// Skew-symmetric matrix [v]×  such that [v]× u = v × u
// ---------------------------------------------------------------------------
inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  return Sophus::SO3d::hat(v);
}

// ---------------------------------------------------------------------------
// Smallest rotation R with R z = e_z, for a unit vector z: the attitude whose
// vertical axis, seen from the body, is z.  The rotation axis is horizontal,
// which fixes the yaw.
// ---------------------------------------------------------------------------
inline Sophus::SO3d rotationToVertical(const Eigen::Vector3d& z) {
  const Eigen::Vector3d axis = z.cross(Eigen::Vector3d::UnitZ());  // ‖axis‖ = sin(angle)
  const double sin_angle = axis.norm();
  const double angle = std::atan2(sin_angle, z.z());
  const Eigen::Vector3d unit =
      sin_angle > 1e-12 ? Eigen::Vector3d(axis / sin_angle) : Eigen::Vector3d::UnitX();
  return Sophus::SO3d::exp(angle * unit);
}

// ---------------------------------------------------------------------------
// Huber loss of a residual norm: quadratic up to k, linear above.  The weight
// is that of iteratively reweighted least squares.
// ---------------------------------------------------------------------------
inline double huberWeight(double norm, double k) {
  return norm <= k ? 1.0 : k / norm;
}
inline double huberCost(double norm, double k) {
  return norm <= k ? norm * norm : (2.0 * k * norm) - (k * k);
}

}  // namespace ekf_vio::math
