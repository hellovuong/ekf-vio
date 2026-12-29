// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/motion_prior.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <utility>

using ekf_vio::ImuMeanPredictor;
using ekf_vio::ImuState;

namespace {

constexpr double kG = 9.81;

// Body spinning about the world z axis at rate w, moving at constant velocity: the
// accelerometer reads +g along body z (z stays vertical), the gyro reads (0, 0, w).
ImuMeanPredictor spinningPredictor(double w, double t_end, double rate = 200.0) {
  ImuMeanPredictor pred(kG);
  for (int k = 0; k <= static_cast<int>(t_end * rate); ++k) {
    pred.addImu({.timestamp = k / rate,
                 .gyro = Eigen::Vector3d(0.0, 0.0, w),
                 .accel = Eigen::Vector3d(0.0, 0.0, kG)});
  }
  return pred;
}

ImuState movingState(const Eigen::Vector3d& v) {
  ImuState x;
  x.v = v;
  return x;
}

}  // namespace

// Constant rate and velocity: the prediction between two arbitrary times, neither on a sample,
// is exact up to the integrator's round-off.
TEST(ImuMeanPredictor, MatchesConstantRateAndVelocity) {
  const double w = 0.7;
  const auto pred = spinningPredictor(w, 1.0);
  const Eigen::Vector3d v(1.0, -0.5, 0.2);
  ImuState x = movingState(v);
  const double t0 = 0.0132;
  const double t1 = 0.0631;
  ASSERT_TRUE(pred.predict(x, t0, t1));
  const double dt = t1 - t0;
  EXPECT_NEAR(x.T_wb.so3().log().z(), w * dt, 1e-9);
  EXPECT_NEAR(x.T_wb.so3().log().head<2>().norm(), 0.0, 1e-9);
  EXPECT_LT((x.T_wb.translation() - (v * dt)).norm(), 1e-9);
  EXPECT_LT((x.v - v).norm(), 1e-9);
}

// The accelerometer bias follows the temperature: with the filter's slope and reference the
// prediction removes it, also at the interpolated start and end readings.
TEST(ImuMeanPredictor, UsesTheTemperatureSlope) {
  const Eigen::Vector3d slope(0.05, -0.02, 0.03);  // m/s²/K
  const auto temperature = [](double t) { return 30.0 - (4.0 * t); };
  constexpr double kReference = 34.0;
  ImuMeanPredictor pred(kG);
  for (int k = 0; k <= 200; ++k) {
    const double t = k / 200.0;
    pred.addImu({.timestamp = t,
                 .gyro = Eigen::Vector3d::Zero(),
                 .accel = Eigen::Vector3d(0.0, 0.0, kG) + ((temperature(t) - kReference) * slope),
                 .temperature = temperature(t)});
  }
  const Eigen::Vector3d v(1.0, -0.5, 0.2);
  ImuState x = movingState(v);
  x.k_a = slope;
  ImuState without = x;
  ASSERT_TRUE(pred.predict(without, 0.0132, 0.9631));  // no reference: the slope has no effect
  pred.setTemperatureReference(kReference);
  ASSERT_TRUE(pred.predict(x, 0.0132, 0.9631));
  EXPECT_LT((x.v - v).norm(), 1e-9);
  EXPECT_LT((x.T_wb.translation() - (v * 0.9499)).norm(), 1e-9);
  EXPECT_GT((without.v - v).norm(), 0.1);
}

TEST(ImuMeanPredictor, HoldsTheNewestReadingBriefly) {
  const double w = 0.4;
  const auto pred = spinningPredictor(w, 0.1);
  ImuState x;
  ASSERT_TRUE(pred.predict(x, 0.05, 0.1 + (0.5 * ImuMeanPredictor::kMaxHold)));
  EXPECT_NEAR(x.T_wb.so3().log().z(), w * (0.05 + (0.5 * ImuMeanPredictor::kMaxHold)), 1e-9);
}

TEST(ImuMeanPredictor, RefusesWhatTheReadingsDoNotCover) {
  auto pred = spinningPredictor(0.3, 0.1);
  ImuState x = movingState(Eigen::Vector3d(1.0, 0.0, 0.0));
  const ImuState before = x;
  EXPECT_FALSE(pred.predict(x, -0.01, 0.05));                                     // before
  EXPECT_FALSE(pred.predict(x, 0.05, 0.1 + (2.0 * ImuMeanPredictor::kMaxHold)));  // after
  EXPECT_FALSE(pred.predict(x, 0.05, 0.04));                                      // backwards
  pred.addImu({.timestamp = 0.1 + (2.0 * ImuMeanPredictor::kMaxGap),
               .gyro = Eigen::Vector3d::Zero(),
               .accel = Eigen::Vector3d(0.0, 0.0, kG)});
  EXPECT_FALSE(pred.predict(x, 0.05, 0.1 + ImuMeanPredictor::kMaxGap));  // gap
  EXPECT_EQ(x.T_wb.translation(), before.T_wb.translation());
  EXPECT_TRUE(pred.predict(x, 0.05, 0.05));  // zero step
}

TEST(MotionPrior, CameraMotionMapsPointsBetweenCameraFrames) {
  const Sophus::SE3d T_wb0(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.3)),
                           Eigen::Vector3d(1.0, 2.0, 0.5));
  const Sophus::SE3d T_wb1(Sophus::SO3d::exp(Eigen::Vector3d(0.15, -0.1, 0.45)),
                           Eigen::Vector3d(1.1, 2.05, 0.48));
  const Sophus::SE3d T_ci(Sophus::SO3d::exp(Eigen::Vector3d(1.5, 0.0, 0.1)),
                          Eigen::Vector3d(0.05, -0.07, 0.01));
  const Eigen::Vector3d p_w(3.0, -1.0, 2.0);
  const Eigen::Vector3d p_c0 = T_ci * T_wb0.inverse() * p_w;
  const Eigen::Vector3d p_c1 = T_ci * T_wb1.inverse() * p_w;
  EXPECT_LT((ekf_vio::cameraMotion(T_wb0, T_wb1, T_ci) * p_c0 - p_c1).norm(), 1e-12);
}

namespace {
// A camera motion with rotation and a translation across the view
Sophus::SE3d someMotion() {
  return {Sophus::SO3d::exp(Eigen::Vector3d(0.02, -0.05, 0.01)), Eigen::Vector3d(0.1, 0.02, 0.03)};
}
}  // namespace

TEST(AngleToEpipolarArc, ZeroForAStaticPointAtAnyAllowedRange) {
  const Sophus::SE3d T = someMotion();
  const Eigen::Vector3d b0 = Eigen::Vector3d(0.2, -0.1, 1.0).normalized();
  for (const double range : {0.5, 1.0, 3.0, 50.0}) {
    const Eigen::Vector3d b1 = (T * (range * b0)).normalized();
    EXPECT_LT(ekf_vio::angleToEpipolarArc(b0, b1, T, 1.0 / 0.3), 1e-9) << range;
  }
}

TEST(AngleToEpipolarArc, MeasuresTheAngleAcrossTheArc) {
  const Sophus::SE3d T = someMotion();
  const Eigen::Vector3d b0 = Eigen::Vector3d(-0.3, 0.2, 1.0).normalized();
  const Eigen::Vector3d on = (T * (2.0 * b0)).normalized();
  const Eigen::Vector3d far = (T.so3() * b0).normalized();
  const Eigen::Vector3d n = far.cross(on).normalized();  // normal of the arc's plane
  for (const double a : {1e-3, 5e-3, 2e-2}) {
    const Eigen::Vector3d b1 = Sophus::SO3d::exp(a * on.cross(n).normalized()) * on;
    EXPECT_NEAR(ekf_vio::angleToEpipolarArc(b0, b1, T, 1.0 / 0.3), a, 1e-9) << a;
  }
}

TEST(AngleToEpipolarArc, BeyondTheEndsMeasuresToTheNearerEnd) {
  const Sophus::SE3d T = someMotion();
  const Eigen::Vector3d b0 = Eigen::Vector3d(0.1, 0.1, 1.0).normalized();
  const double lambda_max = 1.0 / 0.3;
  // Closer than the nearest allowed range: beyond the near end of the arc
  const Eigen::Vector3d close = (T * (0.1 * b0)).normalized();
  const Eigen::Vector3d end = (T.so3() * b0 + (lambda_max * T.translation())).normalized();
  EXPECT_NEAR(ekf_vio::angleToEpipolarArc(b0, close, T, lambda_max),
              std::atan2(close.cross(end).norm(), close.dot(end)), 1e-9);
  EXPECT_GT(ekf_vio::angleToEpipolarArc(b0, close, T, lambda_max), 1e-3);
  // Moving against the translation: beyond the far end (the point at infinity)
  const Eigen::Vector3d behind = (T.so3() * b0 - (0.5 * T.translation())).normalized();
  const Eigen::Vector3d inf = (T.so3() * b0).normalized();
  EXPECT_NEAR(ekf_vio::angleToEpipolarArc(b0, behind, T, lambda_max),
              std::atan2(behind.cross(inf).norm(), behind.dot(inf)), 1e-9);
}

TEST(AngleToEpipolarArc, PureRotationIsAPoint) {
  const Sophus::SE3d T(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.1, 0.0)), Eigen::Vector3d::Zero());
  const Eigen::Vector3d b0 = Eigen::Vector3d(0.0, 0.0, 1.0);
  const Eigen::Vector3d b1 = Sophus::SO3d::exp(Eigen::Vector3d(0.004, 0.1, 0.0)) * b0;
  EXPECT_NEAR(ekf_vio::angleToEpipolarArc(b0, b1, T, 1.0 / 0.3),
              std::atan2((T.so3() * b0).cross(b1).norm(), (T.so3() * b0).dot(b1)), 1e-12);
}

// The gate's edge scale: 1/cos²θ of the ray further from the axis, clamped at cos θ = 0.2 so
// that rays near 90° are still tested (with the tightest threshold), not passed.
TEST(EdgeScale, TightensTowardsTheEdgeAndStaysFinite) {
  const auto ray = [](double c) { return Eigen::Vector3d(std::sqrt(1.0 - (c * c)), 0.0, c); };
  const Eigen::Vector3d centre(0.0, 0.0, 1.0);
  EXPECT_NEAR(ekf_vio::edgeScale(centre, centre), 1.0, 1e-12);
  EXPECT_NEAR(ekf_vio::edgeScale(centre, ray(0.9)), 1.0 / 0.81, 1e-12);
  EXPECT_NEAR(ekf_vio::edgeScale(ray(0.9), ray(0.21)), 1.0 / (0.21 * 0.21), 1e-9);
  EXPECT_NEAR(ekf_vio::edgeScale(ray(0.19), centre), 25.0, 1e-12);  // clamped, not skipped
  EXPECT_NEAR(ekf_vio::edgeScale(centre, -centre), 25.0, 1e-12);    // behind the camera
  // Continuous through the clamp
  EXPECT_NEAR(ekf_vio::edgeScale(centre, ray(0.2001)), 25.0, 0.03);
}

TEST(MovedInverseRange, MatchesTheTransformedPoint) {
  const Sophus::SE3d T = someMotion();
  for (const double range : {0.4, 1.0, 7.0}) {
    const Eigen::Vector3d b = Eigen::Vector3d(0.3, -0.2, 0.9);  // not unit on purpose
    const Eigen::Vector3d P1 = T * (range * b.normalized());
    EXPECT_NEAR(ekf_vio::movedInverseRange(T, b, 1.0 / range), 1.0 / P1.norm(), 1e-12) << range;
  }
}

// MotionPriorSource: which pose of the filter the prior starts from
namespace {

constexpr double kSpin = 0.7;  // rad/s about world z
Eigen::Vector3d velocity() {
  return {0.8, -0.3, 0.1};
}

// The true state of the spinning, moving body at time t (identity pose at t = 0)
ImuState truth(double t) {
  ImuState x;
  x.T_wb = Sophus::SE3d(Sophus::SO3d::rotZ(kSpin * t), velocity() * t);
  x.v = velocity();
  return x;
}

ekf_vio::MotionPriorSource spinningSource() {
  ekf_vio::MotionPriorSource src(kG);
  for (int k = 0; k <= 200; ++k) {
    src.addImu({.timestamp = k / 200.0,
                .gyro = Eigen::Vector3d(0.0, 0.0, kSpin),
                .accel = Eigen::Vector3d(0.0, 0.0, kG)});
  }
  return src;
}

Sophus::SE3d cameraFromImu() {
  return {Sophus::SO3d::exp(Eigen::Vector3d(1.5, 0.1, -0.2)), Eigen::Vector3d(0.05, -0.01, 0.02)};
}

void expectMotion(const std::optional<ekf_vio::MotionPriorSource::Prior>& prior, double te0,
                  double te1) {
  ASSERT_TRUE(prior.has_value());
  if (!prior) return;
  const Sophus::SE3d expected =
      ekf_vio::cameraMotion(truth(te0).T_wb, truth(te1).T_wb, cameraFromImu());
  EXPECT_LT((prior->T_c1_c0.inverse() * expected).log().norm(), 1e-9);
  EXPECT_NEAR(prior->dt, te1 - te0, 1e-12);
}

}  // namespace

TEST(MotionPriorSource, NoPriorBeforeTheFirstTrackedFrame) {
  auto src = spinningSource();
  src.onFilterTime(0.2);
  EXPECT_FALSE(src.prior(0.3, truth(0.2), 0.0, cameraFromImu()).has_value());
}

// The filter updated with the previous frame (and may have predicted past it): the prior starts
// at its posterior pose there.
TEST(MotionPriorSource, StartsAtTheUpdatedPoseOfThePreviousFrame) {
  auto src = spinningSource();
  src.onUpdate(0.30, 0.30, truth(0.30).T_wb);
  src.onTracked(0.30);
  expectMotion(src.prior(0.35, truth(0.30), 0.0, cameraFromImu()), 0.30, 0.35);
  src.onFilterTime(0.32);  // predicted on towards the next frame's exposure
  expectMotion(src.prior(0.35, truth(0.32), 0.0, cameraFromImu()), 0.30, 0.35);
}

// The filter has not reached the previous frame yet: its state is predicted to that exposure,
// then on to the new one; a time offset shifts both exposures.
TEST(MotionPriorSource, PredictsALaggingFilterToThePreviousFrame) {
  auto src = spinningSource();
  src.onUpdate(0.25, 0.25, truth(0.25).T_wb);
  src.onFilterTime(0.27);
  src.onTracked(0.30);
  expectMotion(src.prior(0.35, truth(0.27), 0.0, cameraFromImu()), 0.30, 0.35);
  expectMotion(src.prior(0.35, truth(0.27), 0.002, cameraFromImu()), 0.302, 0.352);
}

// The filter passed the previous frame without updating with it (dropped as late): it has no
// pose at that frame, so there is no prior.
TEST(MotionPriorSource, NoPriorWhenThePreviousFrameWasDropped) {
  auto src = spinningSource();
  src.onUpdate(0.25, 0.25, truth(0.25).T_wb);
  src.onTracked(0.30);
  src.onFilterTime(0.32);
  EXPECT_FALSE(src.prior(0.35, truth(0.32), 0.0, cameraFromImu()).has_value());
}

namespace {

// Turns about the vertical with 10 rad/s² and accelerates with 5 m/s², from 1 rad/s and 1 m/s
constexpr double kAlpha = 10.0;
ImuState accelerating(double t) {
  ImuState x;
  x.T_wb = Sophus::SE3d(Sophus::SO3d::rotZ(t + (0.5 * kAlpha * t * t)),
                        Eigen::Vector3d(t + (2.5 * t * t), 0.0, 0.0));
  x.v = Eigen::Vector3d(1.0 + (5.0 * t), 0.0, 0.0);
  return x;
}
ekf_vio::ImuData acceleratingReading(double t) {
  return {.timestamp = t,
          .gyro = Eigen::Vector3d(0.0, 0.0, 1.0 + (kAlpha * t)),
          .accel = accelerating(t).T_wb.so3().inverse() * Eigen::Vector3d(5.0, 0.0, kG)};
}

}  // namespace

// The rows of an image get the true pose under acceleration, before and after the middle row,
// whether the state given is that of the middle row or of another time.  Constant rate and velocity
// would be wrong by 1.2 mrad and 0.6 mm here.
TEST(ImuMeanPredictor, RowMotionFollowsTheReadings) {
  constexpr double kHalf = 0.0155;
  constexpr double kMiddle = 0.1013;  // between two readings
  ImuMeanPredictor pred(kG);
  for (int k = 0; k <= 60; ++k)
    pred.addImu(acceleratingReading(k / 200.0));
  for (const double t_x : {kMiddle, kMiddle - 0.02, kMiddle + 0.03}) {
    const auto rows = pred.rowMotion(accelerating(t_x), t_x, kMiddle, kHalf);
    if (!rows) FAIL() << t_x;
    for (int i = -10; i <= 10; ++i) {
      const double tau = 0.1 * i * kHalf;
      const Sophus::SE3d expected =
          accelerating(kMiddle).T_wb.inverse() * accelerating(kMiddle + tau).T_wb;
      const Sophus::SE3d error = expected.inverse() * rows->at(tau);
      EXPECT_LT(error.so3().log().norm(), 5e-5) << tau;
      EXPECT_LT(error.translation().norm(), 3e-5) << tau;
    }
  }
}

TEST(ImuMeanPredictor, RowMotionNeedsTheReadings) {
  ImuMeanPredictor pred(kG);
  EXPECT_FALSE(pred.rowMotion(accelerating(0.0), 0.0, 0.0, 0.01).has_value());
  for (int k = 0; k <= 20; ++k)
    pred.addImu(acceleratingReading(k / 200.0));
  EXPECT_FALSE(pred.rowMotion(accelerating(0.0), 0.0, 0.0, 0.01).has_value());   // before the first
  EXPECT_TRUE(pred.rowMotion(accelerating(0.1), 0.1, 0.1, 0.01).has_value());    // held for 10 ms
  EXPECT_FALSE(pred.rowMotion(accelerating(0.1), 0.1, 0.15, 0.01).has_value());  // too far ahead
}

// The prior carries the motion within both exposures, in the camera frame
TEST(MotionPriorSource, GivesTheRowMotionOfBothFrames) {
  constexpr double kHalf = 0.015;
  auto src = spinningSource();
  src.onUpdate(0.30, 0.30, truth(0.30).T_wb);
  src.onTracked(0.30);
  src.onFilterTime(0.32);
  const auto without = src.prior(0.35, truth(0.32), 0.0, cameraFromImu());
  EXPECT_TRUE(without && without->rows0.empty());
  const auto prior = src.prior(0.35, truth(0.32), 0.0, cameraFromImu(), kHalf);
  if (!prior) FAIL();
  for (const double tau : {-kHalf, -0.004, 0.0, 0.007, kHalf}) {
    for (const auto& [rows, t] : {std::pair{&prior->rows0, 0.30}, {&prior->rows1, 0.35}}) {
      // Pose of the camera at t + τ in that at t
      const Sophus::SE3d expected =
          ekf_vio::cameraMotion(truth(t + tau).T_wb, truth(t).T_wb, cameraFromImu());
      EXPECT_LT((rows->at(tau).inverse() * expected).log().norm(), 1e-5) << t << " " << tau;
    }
  }
}
