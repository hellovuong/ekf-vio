// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/types.hpp"

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <deque>

namespace ekf_vio {

// ===========================================================================
//  Motion prior for the tracker (frontend stage 1)
//
//  The filter knows the camera motion between two frames before the second
//  image is tracked: the state at the first exposure plus the IMU readings up
//  to the second.  The tracker uses it to
//    - predict where each feature lands:  û = π(R b + λ t)   (b unit ray,
//      λ inverse range, (R, t) = T_{c1 c0}), so optical flow starts within a
//      pixel and needs one pyramid level instead of four;
//    - reject outliers by the angle between the new ray and the epipolar arc
//      a(λ) = (R b + λ t)/‖R b + λ t‖, λ ∈ [0, λ_max], instead of RANSAC.
//  Derivation and measurements: docs/ekf_vio_math.md, section 17.
// ===========================================================================

// Propagates the mean of an IMU state over buffered readings (no covariance).
class ImuMeanPredictor {
 public:
  static constexpr double kMaxGap = 0.05;   // s, longest gap between readings
  static constexpr double kMaxHold = 0.02;  // s, hold the newest reading at most this long
  static constexpr double kKeep = 2.0;      // s, readings kept behind the newest

  explicit ImuMeanPredictor(double gravity = GRAVITY) : gravity_(gravity) {}

  // Readings in time order; older ones than kKeep behind the newest are dropped.
  void addImu(const ImuData& m);

  // Propagate x from t0 to t1 >= t0 with the same integrator as the filter (biases and IMU
  // intrinsics of x).  The reading at t0 is interpolated from the buffer.  Returns false and
  // leaves x unchanged if the readings do not cover [t0, t1 − kMaxHold] without a gap.
  [[nodiscard]] bool predict(ImuState& x, double t0, double t1) const;

  [[nodiscard]] bool empty() const { return buf_.empty(); }

 private:
  double gravity_;
  std::deque<ImuData> buf_;
};

// Motion of a camera between two body poses: T_{c1 c0} = T_ci T_wb1⁻¹ T_wb0 T_ci⁻¹
// (T_ci: camera ← IMU).
inline Sophus::SE3d cameraMotion(const Sophus::SE3d& T_wb0, const Sophus::SE3d& T_wb1,
                                 const Sophus::SE3d& T_ci) {
  return T_ci * T_wb1.inverse() * T_wb0 * T_ci.inverse();
}

// Angle [rad] between the unit ray b1 (camera 1) and the arc of directions in which a static
// point on the unit ray b0 (camera 0) can appear:
//   a(λ) = (R b0 + λ t) / ‖R b0 + λ t‖,  λ ∈ [0, lambda_max],  (R, t) = T_10.
// The out-of-plane angle where b1 projects onto the arc, the angle to the nearer end otherwise.
double angleToEpipolarArc(const Eigen::Vector3d& b0, const Eigen::Vector3d& b1,
                          const Sophus::SE3d& T_10, double lambda_max);

}  // namespace ekf_vio
