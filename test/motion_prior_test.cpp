// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/motion_prior.hpp"

#include <cmath>
#include <gtest/gtest.h>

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
