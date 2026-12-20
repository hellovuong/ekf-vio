// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// ===========================================================================
//  Camera models: one interface for the rectified pinhole pair and for the raw
//  equidistant fisheye (Kannala-Brandt, 4 coefficients) of TUM-VI.
//
//  Intrinsics vector ξ = [fx, fy, cx, cy, k1, k2, k3, k4] for both models; the
//  pinhole model ignores k1..k4 (their Jacobian columns are zero).
//
//  Pinhole:       u = fx x/z + cx,            v = fy y/z + cy
//  Equidistant:   r = √(x² + y²),  θ = atan2(r, z),
//                 d(θ) = θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸)
//                 u = fx d x/r + cx,          v = fy d y/r + cy
//  Its Jacobian, with ρ² = r² + z², d' = 1 + 3k1θ² + 5k2θ⁴ + 7k3θ⁶ + 9k4θ⁸ and
//  A = d' z / (r² ρ²) − d / r³:
//    ∂u/∂p = fx [d/r + x² A,  x y A,  −x d'/ρ²]
//    ∂v/∂p = fy [x y A,  d/r + y² A,  −y d'/ρ²]
//  Near the optical axis (r < 1e-8) the limit is the pinhole form at z.
//  Both projections are invariant to a positive scale of p.
// ===========================================================================

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <cstdint>
#include <utility>

namespace ekf_vio {

class CameraModel {
 public:
  enum class Type : std::uint8_t { kPinhole, kEquidistant };
  using Intrinsics = Eigen::Matrix<double, 8, 1>;  // fx, fy, cx, cy, k1..k4
  static constexpr int kNumIntrinsics = 8;

  CameraModel() = default;
  CameraModel(Type type, Intrinsics xi, int width, int height)
      : type_(type), xi_(std::move(xi)), width_(width), height_(height) {}

  static CameraModel pinhole(double fx, double fy, double cx, double cy, int width, int height) {
    Intrinsics xi;
    xi << fx, fy, cx, cy, 0.0, 0.0, 0.0, 0.0;
    return {Type::kPinhole, xi, width, height};
  }

  [[nodiscard]] Type type() const { return type_; }
  [[nodiscard]] const Intrinsics& intrinsics() const { return xi_; }
  void setIntrinsics(const Intrinsics& xi) { xi_ = xi; }
  [[nodiscard]] int width() const { return width_; }
  [[nodiscard]] int height() const { return height_; }
  // Largest angle from the optical axis that the fisheye model accepts [rad]
  void setMaxTheta(double theta) { max_theta_ = theta; }

  // Pixel of the camera-frame point p.  Returns false if p cannot be projected (behind a
  // pinhole camera, or beyond max_theta / where d(θ) stops increasing for the fisheye).
  // J_p (2×3) = ∂uv/∂p and J_xi (2×8) = ∂uv/∂ξ when not null.
  bool project(const Eigen::Vector3d& p, Eigen::Vector2d& uv,
               Eigen::Matrix<double, 2, 3>* J_p = nullptr,
               Eigen::Matrix<double, 2, 8>* J_xi = nullptr) const;

  // Unit ray of a pixel (inverse of project up to scale).  Returns false if the pixel lies
  // outside the model's domain.
  bool unproject(const Eigen::Vector2d& uv, Eigen::Vector3d& ray) const;

  // Is the pixel inside the image?
  [[nodiscard]] bool inImage(const Eigen::Vector2d& uv, double margin = 0.0) const {
    return uv.x() >= margin && uv.y() >= margin && uv.x() <= width_ - 1.0 - margin &&
           uv.y() <= height_ - 1.0 - margin;
  }

 private:
  Type type_ = Type::kPinhole;
  Intrinsics xi_ = Intrinsics::Zero();
  int width_ = 0;
  int height_ = 0;
  double max_theta_ = 1.9;  // ~109°
};

// Stereo rig: two camera models, the left camera against the IMU, and the right camera against
// the left one.  A point p_I in the IMU frame is
//   p_C0 = T_c0_i p_I = R_CI p_I + p_CI,     p_C1 = T_c1_c0 p_C0 = R_S p_C0 + p_S.
// The right camera is reached through the left one, so the left-right transform is its own
// quantity with its own (tighter) uncertainty.
struct StereoRig {
  CameraModel cam0;
  CameraModel cam1;
  Sophus::SE3d T_c0_i;   // left camera ← IMU
  Sophus::SE3d T_c1_c0;  // right camera ← left camera

  // Rectified pinhole pair: equal intrinsics, the right camera at (−b, 0, 0) in the left frame.
  static StereoRig rectified(double fx, double fy, double cx, double cy, double baseline,
                             const Sophus::SE3d& T_cam_imu, int width = 0, int height = 0) {
    StereoRig rig;
    rig.cam0 = CameraModel::pinhole(fx, fy, cx, cy, width, height);
    rig.cam1 = rig.cam0;
    rig.T_c0_i = T_cam_imu;
    rig.T_c1_c0 = Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(-baseline, 0.0, 0.0));
    return rig;
  }
  [[nodiscard]] const CameraModel& camera(int i) const { return i == 0 ? cam0 : cam1; }
};

}  // namespace ekf_vio
