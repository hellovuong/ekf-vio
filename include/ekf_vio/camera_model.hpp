// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// ===========================================================================
//  Camera models: one interface for the raw images of a pinhole camera with
//  radial-tangential distortion (EuRoC) and of an equidistant fisheye
//  (Kannala-Brandt, 4 coefficients; TUM-VI).
//
//  Intrinsics vector ξ = [fx, fy, cx, cy, d1, d2, d3, d4]; the last four are
//  [k1, k2, p1, p2] (radtan) or [k1, k2, k3, k4] (equidistant).
//
//  Radtan:        m = (x/z, y/z),  r² = ‖m‖²,  ρ = 1 + k1 r² + k2 r⁴
//                 a = mx ρ + 2 p1 mx my + p2 (r² + 2 mx²)
//                 b = my ρ + p1 (r² + 2 my²) + 2 p2 mx my
//                 u = fx a + cx,              v = fy b + cy
//  Without distortion it is the pinhole camera.  Its Jacobian is that of (a, b)
//  with respect to m times ∂m/∂p = [I, −m]/z.
//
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
#include <vector>

namespace ekf_vio {

class CameraModel {
 public:
  enum class Type : std::uint8_t { kRadtan, kEquidistant };
  using Intrinsics = Eigen::Matrix<double, 8, 1>;  // fx, fy, cx, cy, 4 distortion
  static constexpr int kNumIntrinsics = 8;

  CameraModel() = default;
  CameraModel(Type type, Intrinsics xi, int width, int height)
      : type_(type), xi_(std::move(xi)), width_(width), height_(height) {}

  // Without distortion
  static CameraModel pinhole(double fx, double fy, double cx, double cy, int width, int height) {
    Intrinsics xi;
    xi << fx, fy, cx, cy, 0.0, 0.0, 0.0, 0.0;
    return {Type::kRadtan, xi, width, height};
  }

  [[nodiscard]] Type type() const { return type_; }
  [[nodiscard]] const Intrinsics& intrinsics() const { return xi_; }
  void setIntrinsics(const Intrinsics& xi) { xi_ = xi; }
  [[nodiscard]] int width() const { return width_; }
  [[nodiscard]] int height() const { return height_; }
  // Largest angle from the optical axis that the fisheye model accepts [rad]
  void setMaxTheta(double theta) { max_theta_ = theta; }

  // Pixel of the camera-frame point p.  Returns false if p cannot be projected (radtan:
  // behind the camera, or where the distorted radius stops increasing; fisheye: beyond max_theta,
  // or where d(θ) stops increasing).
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
  Type type_ = Type::kRadtan;
  Intrinsics xi_ = Intrinsics::Zero();
  int width_ = 0;
  int height_ = 0;
  double max_theta_ = 1.9;  // ~109°
};

// One camera, or a stereo pair with overlapping views: the left camera against the IMU, and the
// right camera, if there is one, against the left one.  A point p_I in the IMU frame is
//   p_C0 = T_c0_i p_I = R_CI p_I + p_CI,     p_C1 = T_c1_c0 p_C0 = R_S p_C0 + p_S.
// The right camera is reached through the left one, so the left-right transform is its own
// quantity with its own (tighter) uncertainty.
struct StereoRig {
  CameraModel cam0;
  CameraModel cam1;
  Sophus::SE3d T_c0_i;    // left camera ← IMU
  Sophus::SE3d T_c1_c0;   // right camera ← left camera
  bool has_right = true;  // false: a single camera, cam1 and T_c1_c0 unused
  // Rolling shutter of a single camera: time from the first to the last row [s], negative if the
  // bottom row comes first.  0 = global shutter, the only choice for a pair.
  double readout = 0.0;

  // Exposure time of image row v relative to the middle row, which is at the time of the clone
  [[nodiscard]] double rowTime(double v) const {
    return readout == 0.0 ? 0.0 : readout * ((v / cam0.height()) - 0.5);
  }

  static StereoRig single(const CameraModel& camera, const Sophus::SE3d& T_cam_imu) {
    StereoRig rig;
    rig.cam0 = camera;
    rig.T_c0_i = T_cam_imu;
    rig.has_right = false;
    return rig;
  }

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

// All cameras on the IMU, exposed at the same time: a list of units, each a single camera or a
// stereo pair.  Features are detected, tracked and matched left to right within one unit.
//   EuRoC, TUM-VI      { pair }
//   Hilti 2026         { front, back }
//   Hilti 2022         { front pair, left, right, up }
struct CameraRig {
  std::vector<StereoRig> units;

  CameraRig() = default;
  explicit CameraRig(std::vector<StereoRig> all) : units(std::move(all)) {}
  // NOLINTNEXTLINE(google-explicit-constructor): one unit is a rig
  CameraRig(StereoRig unit) : units{std::move(unit)} {}

  [[nodiscard]] int size() const { return static_cast<int>(units.size()); }
  [[nodiscard]] const StereoRig& unit(int i) const { return units.at(static_cast<std::size_t>(i)); }
};

}  // namespace ekf_vio
