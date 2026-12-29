// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/row_motion.hpp"
#include "ekf_vio/types.hpp"

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <deque>
#include <limits>
#include <optional>

namespace ekf_vio {

// ===========================================================================
//  Motion prior for the tracker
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

  // Motion of the body within ± half_span seconds of time t, for the rows of an image whose middle
  // row was exposed at t.  x is the state at time t_x, which may be before or after t.  Rows after
  // the newest reading are predicted with that reading.  None if the readings do not cover the
  // rest without a gap.
  [[nodiscard]] std::optional<RowMotion> rowMotion(const ImuState& x, double t_x, double t,
                                                   double half_span) const;

  // Temperature that k_a of the predicted states is defined against: the filter's
  // (SchmidtMsckf::temperatureReference)
  void setTemperatureReference(double celsius) { temp_ref_ = celsius; }

  [[nodiscard]] bool empty() const { return buf_.empty(); }

 private:
  double gravity_;
  double temp_ref_ = std::numeric_limits<double>::quiet_NaN();
  std::deque<ImuData> buf_;
};

// The camera motion between the frame the tracker saw last and the next one, from the filter.
// Keeps the bookkeeping of which frame the filter state belongs to: the filter runs behind the
// tracker (frames wait in the Sequencer until the IMU covers their exposure), so when a frame
// is tracked the filter is either
//   - updated with the previous tracked frame (its posterior pose there is used, and the state,
//     at or after that exposure, is predicted on to the new one), or
//   - still before the previous frame's exposure (the state is predicted to it, then on), or
//   - past it without an update from it (the frame was dropped): no prior.
// Both poses come from the same estimate, so the relative motion is IMU integration only.
class MotionPriorSource {
 public:
  struct Prior {
    Sophus::SE3d T_c1_c0;  // left camera motion, previous frame → new one
    double dt;             // s between the two exposures
    // Camera motion within each exposure; empty without a rolling shutter
    RowMotion rows0;
    RowMotion rows1;
  };

  explicit MotionPriorSource(double gravity = GRAVITY) : predictor_(gravity) {}

  void addImu(const ImuData& m) { predictor_.addImu(m); }
  void setTemperatureReference(double celsius) { predictor_.setTemperatureReference(celsius); }
  // The filter state is now at time t (after a prediction step, or at initialisation)
  void onFilterTime(double t) { filter_time_ = t; }
  // The filter updated with the frame of `stamp` at its exposure time; T_wb its posterior pose
  void onUpdate(double stamp, double exposure_time, const Sophus::SE3d& T_wb);
  // The tracker processed the frame of `stamp`
  void onTracked(double stamp) { tracked_stamp_ = stamp; }

  // Motion from the last tracked frame to the frame of `stamp`, given the filter's current
  // state x (at the time of the last onFilterTime/onUpdate), time offset td (exposure = stamp
  // + td) and camera ← IMU transform T_ci.  None before the first tracked frame, when the
  // IMU readings do not cover the interval, or when the previous frame was dropped.
  // half_span is half the readout time of a rolling shutter.
  [[nodiscard]] std::optional<Prior> prior(double stamp, const ImuState& x, double td,
                                           const Sophus::SE3d& T_ci, double half_span = 0.0) const;
  // Body motion within the exposure at time t, x the filter state at that time
  [[nodiscard]] std::optional<RowMotion> rowMotion(const ImuState& x, double t,
                                                   double half_span) const {
    return predictor_.rowMotion(x, t, t, half_span);
  }

 private:
  ImuMeanPredictor predictor_;
  double filter_time_ = -1.0;
  double updated_stamp_ = -1.0;
  Sophus::SE3d updated_T_wb_;
  double tracked_stamp_ = -1.0;
};

// Motion of a camera between two body poses: T_{c1 c0} = T_ci T_wb1⁻¹ T_wb0 T_ci⁻¹
// (T_ci: camera ← IMU).
inline Sophus::SE3d cameraMotion(const Sophus::SE3d& T_wb0, const Sophus::SE3d& T_wb1,
                                 const Sophus::SE3d& T_ci) {
  return T_ci * T_wb1.inverse() * T_wb0 * T_ci.inverse();
}

// Inverse range in camera 1 of the point at inverse range lambda on the ray b of camera 0:
// the point b̂/λ is (R b̂ + λ t)/λ in camera 1, so its inverse range is λ / ‖R b̂ + λ t‖.
inline double movedInverseRange(const Sophus::SE3d& T_10, const Eigen::Vector3d& b, double lambda) {
  return lambda / ((T_10.so3() * b.normalized()) + (lambda * T_10.translation())).norm();
}

// Angle [rad] between the unit ray b1 (camera 1) and the arc of directions in which a static
// point on the unit ray b0 (camera 0) can appear:
//   a(λ) = (R b0 + λ t) / ‖R b0 + λ t‖,  λ ∈ [0, lambda_max],  (R, t) = T_10.
// The out-of-plane angle where b1 projects onto the arc, the angle to the nearer end otherwise.
double angleToEpipolarArc(const Eigen::Vector3d& b0, const Eigen::Vector3d& b1,
                          const Sophus::SE3d& T_10, double lambda_max);

// Edge scale of the epipolar-arc gate: 1/c², c = max(min(cos θ₀, cos θ₁), c_min), θ the angle of
// each ray from the optical axis.  The gate's threshold is divided by it, so it tightens at the
// fisheye edge; c_min keeps the scale finite (at most 25) for rays near 90°, which are tested,
// not passed.  On the normalised plane (x/z, y/z) an angle at θ grows by 1/cos²θ radially and
// 1/cos θ tangentially, so this is at least as tight as RANSAC there (math doc §19).
double edgeScale(const Eigen::Vector3d& b0, const Eigen::Vector3d& b1, double c_min = 0.2);

}  // namespace ekf_vio
