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
// Rotation vector → rotation matrix  (exp map on SO3)
// ---------------------------------------------------------------------------
inline Eigen::Matrix3d expSO3(const Eigen::Vector3d& omega) {
  return Sophus::SO3d::exp(omega).matrix();
}

// ---------------------------------------------------------------------------
// Rotation matrix → rotation vector  (log map on SO3)
// ---------------------------------------------------------------------------
inline Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
  return Sophus::SO3d(R).log();
}

// ---------------------------------------------------------------------------
// Quaternion ⊞ error-rotation-vector   (boxplus on SO3)
//   Body-frame (right-multiply) convention:  R_new = R * exp([δθ]×)
//   q_new = q ⊗ δq
// ---------------------------------------------------------------------------
inline Eigen::Quaterniond boxplus(const Eigen::Quaterniond& q, const Eigen::Vector3d& dtheta) {
  return (Sophus::SO3d(q) * Sophus::SO3d::exp(dtheta)).unit_quaternion();
}

// ---------------------------------------------------------------------------
// Left Jacobian of SO(3)
// ---------------------------------------------------------------------------
inline Eigen::Matrix3d leftJacobianSO3(const Eigen::Vector3d& omega) {
  return Sophus::SO3d::leftJacobian(omega);
}

// ---------------------------------------------------------------------------
// Inverse left Jacobian of SO(3)
// ---------------------------------------------------------------------------
inline Eigen::Matrix3d invLeftJacobianSO3(const Eigen::Vector3d& omega) {
  return Sophus::SO3d::leftJacobianInverse(omega);
}

// ---------------------------------------------------------------------------
// Gravity vector in world frame (ENU: up = +Z)
// ---------------------------------------------------------------------------
inline Eigen::Vector3d gravity() {
  return {0.0, 0.0, -9.81};
}

}  // namespace ekf_vio::math
