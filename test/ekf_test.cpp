// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/ekf.hpp"

#include "ekf_vio/ekf_rk4.hpp"
#include "ekf_vio/math_utils.hpp"
#include "ekf_vio/types.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <random>

namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
ekf_vio::StereoCamera makeCamera() {
  ekf_vio::StereoCamera cam;
  cam.fx = 436.0;
  cam.fy = 436.0;
  cam.cx = 320.0;
  cam.cy = 240.0;
  cam.baseline = 0.11;
  // Non-trivial cam-imu extrinsic: 90° rotation about Z
  cam.T_cam_imu =
      Sophus::SE3d(Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()).toRotationMatrix(),
                   Eigen::Vector3d(0.05, -0.02, 0.01));
  return cam;
}

ekf_vio::EKF::NoiseParams defaultNoise() {
  ekf_vio::EKF::NoiseParams n;
  n.sigma_gyro = 1.7e-4;
  n.sigma_accel = 2.0e-3;
  n.sigma_gyro_bias = 1.9e-5;
  n.sigma_accel_bias = 3.0e-5;
  n.sigma_pixel = 1.5;
  n.landmark_max_age = 5;
  return n;
}

ekf_vio::EKFRk4::NoiseParams defaultNoiseRk4() {
  ekf_vio::EKFRk4::NoiseParams n;
  n.sigma_gyro = 1.7e-4;
  n.sigma_accel = 2.0e-3;
  n.sigma_gyro_bias = 1.9e-5;
  n.sigma_accel_bias = 3.0e-5;
  n.sigma_pixel = 1.5;
  n.landmark_max_age = 5;
  return n;
}

ekf_vio::Feature makeFeatureAt(const ekf_vio::StereoCamera& cam, int id,
                               const Eigen::Vector3d& p_c) {
  const double inv_z = 1.0 / p_c.z();
  ekf_vio::Feature f;
  f.id = id;
  f.u_l = (cam.fx * p_c.x() * inv_z) + cam.cx;
  f.v_l = (cam.fy * p_c.y() * inv_z) + cam.cy;
  f.u_r = (cam.fx * (p_c.x() - cam.baseline) * inv_z) + cam.cx;
  f.v_r = f.v_l;
  f.p_c = p_c;
  return f;
}

// Build synthetic features (random landmarks in front of the camera)
std::vector<ekf_vio::Feature> makeSyntheticFeatures(const ekf_vio::StereoCamera& cam, int count,
                                                    int base_id = 0, unsigned seed = 42) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dz(2.0, 6.0);
  std::uniform_real_distribution<double> dx(-1.5, 1.5);
  std::uniform_real_distribution<double> dy(-1.0, 1.0);

  std::vector<ekf_vio::Feature> features;
  for (int i = 0; i < count; ++i) {
    // Random point in camera frame
    const Eigen::Vector3d p_c(dx(rng), dy(rng), dz(rng));
    const double inv_z = 1.0 / p_c.z();
    const double u_l = (cam.fx * p_c.x() * inv_z) + cam.cx;
    const double v_l = (cam.fy * p_c.y() * inv_z) + cam.cy;
    const double u_r = (cam.fx * (p_c.x() - cam.baseline) * inv_z) + cam.cx;
    const double v_r = v_l;

    if (u_l < 0 || u_l > 640 || v_l < 0 || v_l > 480) continue;
    if ((u_l - u_r) < 1.0) continue;

    ekf_vio::Feature f;
    f.id = base_id + i;
    f.u_l = u_l;
    f.v_l = v_l;
    f.u_r = u_r;
    f.v_r = v_r;
    f.p_c = p_c;
    features.push_back(f);
  }
  return features;
}

}  // namespace

// ==========================================================================
// Test: stationary IMU — accelerometer reads gravity, position stays put
// ==========================================================================
TEST(EKFTest, StationaryIMUKeepsPosition) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());

  // Start at origin, identity orientation, zero velocity
  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().b_g = Eigen::Vector3d::Zero();
  ekf.state().b_a = Eigen::Vector3d::Zero();

  // Stationary: accel measures -g in body frame (body Z = world Z for identity q)
  ekf_vio::ImuData imu;
  imu.gyro = Eigen::Vector3d::Zero();
  imu.accel = Eigen::Vector3d(0.0, 0.0, 9.81);  // opposing gravity

  const double dt = 0.005;          // 200 Hz
  for (int i = 0; i < 2000; ++i) {  // 10 seconds
    imu.timestamp = i * dt;
    ekf.predict(imu, dt);
  }

  // Position and velocity should remain near zero
  EXPECT_NEAR(ekf.state().T_wb.translation().norm(), 0.0, 0.01);
  EXPECT_NEAR(ekf.state().v.norm(), 0.0, 0.01);
}

// ==========================================================================
// Test: free-fall — zero accel → constant velocity + gravity acceleration
// ==========================================================================
TEST(EKFTest, FreeFallUnderGravity) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());

  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d(1.0, 0.0, 0.0);  // 1 m/s along X
  ekf.state().b_g = Eigen::Vector3d::Zero();
  ekf.state().b_a = Eigen::Vector3d::Zero();

  // Free fall: accel reads zero (only gravity acts)
  ekf_vio::ImuData imu;
  imu.gyro = Eigen::Vector3d::Zero();
  imu.accel = Eigen::Vector3d::Zero();

  const double dt = 0.005;
  const double T = 1.0;  // 1 second
  for (int i = 0; i < static_cast<int>(T / dt); ++i) {
    imu.timestamp = i * dt;
    ekf.predict(imu, dt);
  }

  // After 1s: p_x = v0*t = 1.0, p_z = -0.5*g*t^2 = -4.905
  // v_x = 1.0, v_z = -g*t = -9.81
  EXPECT_NEAR(ekf.state().T_wb.translation().x(), 1.0, 0.02);
  EXPECT_NEAR(ekf.state().T_wb.translation().y(), 0.0, 0.02);
  EXPECT_NEAR(ekf.state().T_wb.translation().z(), -0.5 * 9.81, 0.05);
  EXPECT_NEAR(ekf.state().v.x(), 1.0, 0.02);
  EXPECT_NEAR(ekf.state().v.z(), -9.81, 0.05);
}

// ==========================================================================
// Test: constant angular velocity → correct rotation
// ==========================================================================
TEST(EKFTest, ConstantAngularVelocity) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());

  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().b_g = Eigen::Vector3d::Zero();
  ekf.state().b_a = Eigen::Vector3d::Zero();

  // Rotate at 10 deg/s about Z for 1 second
  const double omega_z = 10.0 * M_PI / 180.0;  // rad/s
  ekf_vio::ImuData imu;
  imu.gyro = Eigen::Vector3d(0.0, 0.0, omega_z);
  imu.accel = Eigen::Vector3d(0.0, 0.0, 9.81);  // stationary

  const double dt = 0.005;
  const double T = 1.0;
  for (int i = 0; i < static_cast<int>(T / dt); ++i) {
    imu.timestamp = i * dt;
    ekf.predict(imu, dt);
  }

  // Expected: 10° yaw
  const double expected_yaw = omega_z * T;
  const Eigen::Matrix3d R_expected =
      Eigen::AngleAxisd(expected_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const Eigen::Matrix3d R_actual = ekf.state().T_wb.rotationMatrix();
  const Eigen::Matrix3d dR = R_expected.transpose() * R_actual;
  const double angle_err = std::acos(std::clamp((dR.trace() - 1.0) * 0.5, -1.0, 1.0));
  EXPECT_NEAR(angle_err * 180.0 / M_PI, 0.0, 0.1);  // < 0.1°
}

// ==========================================================================
// Test: covariance grows during prediction
// ==========================================================================
TEST(EKFTest, CovarianceGrowsDuringPrediction) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());

  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-4;

  const double trace_before = ekf.state().P.trace();

  ekf_vio::ImuData imu;
  imu.gyro = Eigen::Vector3d::Zero();
  imu.accel = Eigen::Vector3d(0.0, 0.0, 9.81);

  const double dt = 0.005;
  for (int i = 0; i < 100; ++i) {
    imu.timestamp = i * dt;
    ekf.predict(imu, dt);
  }

  const double trace_after = ekf.state().P.trace();
  EXPECT_GT(trace_after, trace_before);
}

// ==========================================================================
// Test: camToWorld / worldToCam round-trip consistency
// ==========================================================================
TEST(EKFTest, CamWorldRoundTrip) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());

  // Set non-trivial state
  ekf.state().T_wb =
      Sophus::SE3d(Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitY()).toRotationMatrix(),
                   Eigen::Vector3d(1.0, 2.0, 3.0));

  // A point in camera frame
  const Eigen::Vector3d p_c(0.5, -0.3, 4.0);

  // cam → world → cam should give back the same point
  // We need access to camToWorld and worldToCam, which are private.
  // Instead, test indirectly via feature update: initialise landmark,
  // then predict its camera-frame position.
  // For this, we test that a feature placed at a world point projects
  // to the expected pixel location.

  // Actually, let's use the public API: create a feature, update (initialises landmark),
  // then update again (should have near-zero residual since nothing moved)

  auto features = makeSyntheticFeatures(cam, 50);
  ASSERT_GT(features.size(), 20u);

  const double trace_before = ekf.state().P.trace();
  ekf.update(features);  // initialises landmarks (no measurement update on first sight)

  // Second call: now features are tracked → measurement update
  ekf.update(features);

  // State shouldn't change much (residuals should be near zero)
  EXPECT_NEAR(ekf.state().T_wb.translation().x(), 1.0, 0.05);
  EXPECT_NEAR(ekf.state().T_wb.translation().y(), 2.0, 0.05);
  EXPECT_NEAR(ekf.state().T_wb.translation().z(), 3.0, 0.05);

  // Covariance should shrink after update
  const double trace_after = ekf.state().P.trace();
  EXPECT_LT(trace_after, trace_before);
}

// ==========================================================================
// Test: visual update with consistent synthetic features shrinks covariance
// ==========================================================================
TEST(EKFTest, VisualUpdateShrinksCovarianceWithConsistentFeatures) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());

  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();

  // Inflate covariance
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-2;

  auto features = makeSyntheticFeatures(cam, 80);
  ASSERT_GT(features.size(), 30u);

  ekf.update(features);  // initialise landmarks
  const double trace_init = ekf.state().P.trace();

  ekf.update(features);  // measurement update
  const double trace_updated = ekf.state().P.trace();

  EXPECT_LT(trace_updated, trace_init);
}

// ==========================================================================
// Test: updateFromPose corrects a position error
// ==========================================================================
TEST(EKFTest, PoseUpdateCorrectsPositionError) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());

  // True pose
  const Sophus::SE3d T_true(Eigen::Matrix3d::Identity(), Eigen::Vector3d(1.0, 2.0, 3.0));

  // EKF starts with a 0.5m position error
  ekf.state().T_wb = Sophus::SE3d(Eigen::Matrix3d::Identity(),
                                  T_true.translation() + Eigen::Vector3d(0.5, -0.3, 0.2));
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-1;

  // Give it a perfect pose measurement
  ekf.updateFromPose(T_true, 0.01, 0.01);

  // Position should move towards the true value
  EXPECT_NEAR(ekf.state().T_wb.translation().x(), T_true.translation().x(), 0.1);
  EXPECT_NEAR(ekf.state().T_wb.translation().y(), T_true.translation().y(), 0.1);
  EXPECT_NEAR(ekf.state().T_wb.translation().z(), T_true.translation().z(), 0.1);
}

// ==========================================================================
// Test: updateFromPose corrects an orientation error
// ==========================================================================
TEST(EKFTest, PoseUpdateCorrectsOrientationError) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());

  const Sophus::SE3d T_true;

  // 5° yaw error
  ekf.state().T_wb = Sophus::SE3d(
      Eigen::AngleAxisd(5.0 * M_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix(),
      Eigen::Vector3d::Zero());
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-1;

  ekf.updateFromPose(T_true, 0.01, 0.01);

  // Orientation error should reduce
  const Eigen::Matrix3d dR =
      T_true.rotationMatrix().transpose() * ekf.state().T_wb.rotationMatrix();
  const double angle_err = std::acos(std::clamp((dR.trace() - 1.0) * 0.5, -1.0, 1.0));
  EXPECT_NEAR(angle_err * 180.0 / M_PI, 0.0, 1.0);  // < 1°
}

// ==========================================================================
// Test: measurement Jacobian numerical check (finite differences)
// ==========================================================================
TEST(EKFTest, MeasurementJacobianNumericalCheck) {
  using namespace ekf_vio;
  using namespace ekf_vio::math;

  const auto cam = makeCamera();
  const Eigen::Matrix3d R_ci = cam.T_cam_imu.rotationMatrix();
  const Eigen::Vector3d t_ci = cam.T_cam_imu.translation();

  // State
  const Eigen::Vector3d p(1.0, 0.5, 0.3);
  const Eigen::Quaterniond q(Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitY()));
  const Eigen::Matrix3d R_wb = q.toRotationMatrix();
  const Eigen::Matrix3d R_cw = R_ci * R_wb.transpose();

  // A world landmark
  const Eigen::Vector3d p_w(3.0, 1.0, 2.0);

  // Camera-frame point
  const Eigen::Vector3d p_imu = R_wb.transpose() * (p_w - p);
  const Eigen::Vector3d p_c = R_ci * p_imu + t_ci;
  ASSERT_GT(p_c.z(), 0.1);

  // Analytic Jacobian for left projection w.r.t. position
  const double z_c = p_c.z();
  const double z_c2 = z_c * z_c;
  Eigen::Matrix<double, 2, 3> J_l;
  J_l << cam.fx / z_c, 0.0, -cam.fx * p_c.x() / z_c2, 0.0, cam.fy / z_c, -cam.fy * p_c.y() / z_c2;
  const Eigen::Matrix3d dp_c_dp = -R_cw;
  const Eigen::Matrix<double, 2, 3> H_p_analytic = J_l * dp_c_dp;

  // Numerical Jacobian: perturb position
  const double eps = 1e-6;
  Eigen::Matrix<double, 2, 3> H_p_numeric;
  for (int i = 0; i < 3; ++i) {
    Eigen::Vector3d p_plus = p;
    p_plus(i) += eps;
    const Eigen::Vector3d p_imu_plus = R_wb.transpose() * (p_w - p_plus);
    const Eigen::Vector3d p_c_plus = R_ci * p_imu_plus + t_ci;
    const double u_plus = (cam.fx * p_c_plus.x() / p_c_plus.z()) + cam.cx;
    const double v_plus = (cam.fy * p_c_plus.y() / p_c_plus.z()) + cam.cy;

    Eigen::Vector3d p_minus = p;
    p_minus(i) -= eps;
    const Eigen::Vector3d p_imu_minus = R_wb.transpose() * (p_w - p_minus);
    const Eigen::Vector3d p_c_minus = R_ci * p_imu_minus + t_ci;
    const double u_minus = (cam.fx * p_c_minus.x() / p_c_minus.z()) + cam.cx;
    const double v_minus = (cam.fy * p_c_minus.y() / p_c_minus.z()) + cam.cy;

    H_p_numeric(0, i) = (u_plus - u_minus) / (2.0 * eps);
    H_p_numeric(1, i) = (v_plus - v_minus) / (2.0 * eps);
  }

  EXPECT_NEAR((H_p_analytic - H_p_numeric).norm(), 0.0, 1e-4);

  // Analytic Jacobian for left projection w.r.t. orientation
  const Eigen::Matrix3d dp_c_dtheta = R_ci * skew(p_imu);
  const Eigen::Matrix<double, 2, 3> H_theta_analytic = J_l * dp_c_dtheta;

  // Numerical: perturb orientation (body-frame)
  Eigen::Matrix<double, 2, 3> H_theta_numeric;
  for (int i = 0; i < 3; ++i) {
    Eigen::Vector3d dtheta = Eigen::Vector3d::Zero();
    dtheta(i) = eps;

    // R_plus = R_wb * exp([dtheta]x)
    const Eigen::Matrix3d R_plus = R_wb * expSO3(dtheta);
    const Eigen::Vector3d p_imu_plus = R_plus.transpose() * (p_w - p);
    const Eigen::Vector3d p_c_plus = R_ci * p_imu_plus + t_ci;
    const double u_plus = (cam.fx * p_c_plus.x() / p_c_plus.z()) + cam.cx;
    const double v_plus = (cam.fy * p_c_plus.y() / p_c_plus.z()) + cam.cy;

    const Eigen::Matrix3d R_minus = R_wb * expSO3(-dtheta);
    const Eigen::Vector3d p_imu_minus = R_minus.transpose() * (p_w - p);
    const Eigen::Vector3d p_c_minus = R_ci * p_imu_minus + t_ci;
    const double u_minus = (cam.fx * p_c_minus.x() / p_c_minus.z()) + cam.cx;
    const double v_minus = (cam.fy * p_c_minus.y() / p_c_minus.z()) + cam.cy;

    H_theta_numeric(0, i) = (u_plus - u_minus) / (2.0 * eps);
    H_theta_numeric(1, i) = (v_plus - v_minus) / (2.0 * eps);
  }

  EXPECT_NEAR((H_theta_analytic - H_theta_numeric).norm(), 0.0, 1e-3);
}

// ==========================================================================
// Test: math_utils — expSO3 / logSO3 round-trip
// ==========================================================================
TEST(EKFTest, ExpLogSO3RoundTrip) {
  using namespace ekf_vio::math;

  // Several rotation vectors
  const std::vector<Eigen::Vector3d> omegas = {
      {0.0, 0.0, 0.0}, {0.1, 0.0, 0.0}, {0.0, -0.2, 0.0}, {0.1, 0.2, -0.3}, {1.0, 0.5, -0.7},
  };

  for (const auto& w : omegas) {
    const Eigen::Matrix3d R = expSO3(w);
    const Eigen::Vector3d w_back = logSO3(R);
    EXPECT_NEAR((w - w_back).norm(), 0.0, 1e-10) << "Failed for omega = " << w.transpose();
  }
}

// ==========================================================================
// Test: math_utils — boxplus applies body-frame rotation
// ==========================================================================
TEST(EKFTest, BoxplusAppliesBodyFrameRotation) {
  using namespace ekf_vio::math;

  const Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  const Eigen::Vector3d dtheta(0.0, 0.0, 0.1);  // small Z rotation

  const Eigen::Quaterniond q_new = boxplus(q, dtheta);
  const Eigen::Matrix3d R_expected = Eigen::Matrix3d::Identity() * expSO3(dtheta);
  const Eigen::Matrix3d dR = R_expected.transpose() * q_new.toRotationMatrix();
  const double angle = std::acos(std::clamp((dR.trace() - 1.0) * 0.5, -1.0, 1.0));
  EXPECT_NEAR(angle, 0.0, 1e-10);
}

// ==========================================================================
// Test: empty features don't crash update()
// ==========================================================================
TEST(EKFTest, EmptyFeaturesNoCrash) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());
  ekf.update({});  // should not crash
  SUCCEED();
}

// ==========================================================================
// Test: EKFRk4 falls back to ZOH when prev IMU does not bracket this step
//
// Production path (euroc_runner): predict() is skipped for dt<=0 or dt>0.5
// while last_imu_time still advances.  Without invalidating the buffered
// sample, the next successful step midpoint-interpolates a stale high-rate
// reading over a tiny dt and corrupts velocity/pose.
// ==========================================================================
TEST(EKFRk4Test, StalePrevImuAfterGapFallsBackToZOH) {
  const auto cam = makeCamera();
  ekf_vio::EKFRk4::NoiseParams noise;
  noise.sigma_gyro = 1.7e-4;
  noise.sigma_accel = 2.0e-3;
  noise.sigma_gyro_bias = 1.9e-5;
  noise.sigma_accel_bias = 3.0e-5;
  noise.sigma_pixel = 1.5;

  ekf_vio::EKFRk4 ekf(cam, noise);
  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().b_g = Eigen::Vector3d::Zero();
  ekf.state().b_a = Eigen::Vector3d::Zero();

  // Establish prev_imu_ with a huge specific-force reading (not gravity).
  ekf_vio::ImuData imu_spike;
  imu_spike.timestamp = 0.0;
  imu_spike.gyro = Eigen::Vector3d::Zero();
  imu_spike.accel = Eigen::Vector3d(100.0, 0.0, 9.81);
  ekf.predict(imu_spike, 0.005);

  // Reset kinematic state so the post-gap step is the only contributor.
  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();

  // Simulate the runner skipping a long gap (dt>0.5) then resuming with a
  // quiet IMU over a normal 5 ms step.  Timestamp span (1.0s) disagrees with
  // dt (0.005s) — stale buffer must be ignored.
  ekf_vio::ImuData imu_quiet;
  imu_quiet.timestamp = 1.0;
  imu_quiet.gyro = Eigen::Vector3d::Zero();
  imu_quiet.accel = Eigen::Vector3d(0.0, 0.0, 9.81);
  ekf.predict(imu_quiet, 0.005);

  // With ZOH fallback: a=(0,0,9.81) cancels gravity → |v| ≈ 0.
  // With the bug: a_mid ≈ (50, 0, 9.81) → |v_x| ≈ 50*0.005 = 0.25 m/s.
  EXPECT_NEAR(ekf.state().v.x(), 0.0, 1e-6);
  EXPECT_NEAR(ekf.state().v.norm(), 0.0, 1e-4);
}

// ==========================================================================
// Test: EKFRk4 orientation uses midpoint gyro under linear ω(t)
//
// Production path (euroc_runner → EKFRk4::predict): consecutive IMU samples
// bracket each step; ω_start comes from the buffered previous reading and
// ω_end from the current one.  Under linear interpolation, ∫ω dt = ω_mid·dt.
// Using Exp(ω_end·dt) for the state rotation ignores ω_start and doubles the
// yaw increment on a pure gyro ramp (ω: 0 → 2 rad/s over dt).
// ==========================================================================
TEST(EKFRk4Test, OrientationUsesMidpointGyroOnRamp) {
  const auto cam = makeCamera();
  ekf_vio::EKFRk4::NoiseParams noise;
  noise.sigma_gyro = 1.7e-4;
  noise.sigma_accel = 2.0e-3;
  noise.sigma_gyro_bias = 1.9e-5;
  noise.sigma_accel_bias = 3.0e-5;
  noise.sigma_pixel = 1.5;

  ekf_vio::EKFRk4 ekf(cam, noise);
  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().b_g = Eigen::Vector3d::Zero();
  ekf.state().b_a = Eigen::Vector3d::Zero();

  // Establish prev_imu_ with zero gyro.
  ekf_vio::ImuData imu_start;
  imu_start.timestamp = 0.0;
  imu_start.gyro = Eigen::Vector3d::Zero();
  imu_start.accel = Eigen::Vector3d(0.0, 0.0, 9.81);
  ekf.predict(imu_start, 0.005);

  // Reset pose so only the next step contributes to orientation.
  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();

  constexpr double dt = 0.005;
  constexpr double omega_z_end = 2.0;  // rad/s
  ekf_vio::ImuData imu_end;
  imu_end.timestamp = dt;
  imu_end.gyro = Eigen::Vector3d(0.0, 0.0, omega_z_end);
  imu_end.accel = Eigen::Vector3d(0.0, 0.0, 9.81);
  ekf.predict(imu_end, dt);

  // ω_mid = 1.0 → expected yaw = 0.005 rad.  Bug (ω_end) → 0.01 rad.
  const double expected_yaw = 0.5 * omega_z_end * dt;
  const Eigen::Matrix3d R = ekf.state().T_wb.rotationMatrix();
  const double yaw = std::atan2(R(1, 0), R(0, 0));
  EXPECT_NEAR(yaw, expected_yaw, 1e-9);
}

// ==========================================================================
// Test: sequential update recomputes innovations (no frozen-residual overshoot)
//
// With many consistent features and a pure position prior error, freezing the
// prior innovations and applying them sequentially with shrinking P overshoots
// the true pose (often by several×).  Recomputing r and H each step must pull
// the state toward truth without large overshoot past the origin.
// ==========================================================================
TEST(EKFTest, SequentialUpdateDoesNotOvershootWithManyFeatures) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());
  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-2;

  auto features = makeSyntheticFeatures(cam, 120);
  ASSERT_GT(features.size(), 60u);

  ekf.update(features);  // initialise landmarks at identity

  constexpr double kErrorM = 0.10;
  ekf.state().T_wb.translation() = Eigen::Vector3d(kErrorM, 0.0, 0.0);
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-2;

  ekf.update(features);  // correct toward identity

  const double x = ekf.state().T_wb.translation().x();
  EXPECT_NEAR(x, 0.0, 0.04) << "should correct most of the " << kErrorM << "m error";
  EXPECT_GT(x, -0.03) << "frozen-residual sequential update overshoots past truth";
}

TEST(EKFRk4Test, SequentialUpdateDoesNotOvershootWithManyFeatures) {
  const auto cam = makeCamera();
  ekf_vio::EKFRk4 ekf(cam, defaultNoiseRk4());
  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-2;

  auto features = makeSyntheticFeatures(cam, 120);
  ASSERT_GT(features.size(), 60u);

  ekf.update(features);

  constexpr double kErrorM = 0.10;
  ekf.state().T_wb.translation() = Eigen::Vector3d(kErrorM, 0.0, 0.0);
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-2;

  ekf.update(features);

  const double x = ekf.state().T_wb.translation().x();
  EXPECT_NEAR(x, 0.0, 0.04);
  EXPECT_GT(x, -0.03);
}

// ==========================================================================
// Test: gated-out measurements must not overwrite landmark world positions.
//
// Trigger: one inlier keeps the update path alive while a second known track
// fails the pixel gate and carries a poisoned triangulation. Without the fix,
// the rejected feature still refreshes p_w and corrupts the map.
// ==========================================================================
TEST(EKFTest, RejectedMeasurementDoesNotCorruptLandmark) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());
  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-2;

  const Eigen::Vector3d p_a(0.0, 0.0, 4.0);
  const Eigen::Vector3d p_b(0.5, 0.0, 4.0);
  const auto feat_a = makeFeatureAt(cam, 1, p_a);
  const auto feat_b = makeFeatureAt(cam, 2, p_b);

  ekf.update({feat_a, feat_b});  // initialise landmarks
  Eigen::Vector3d p_w_b_before;
  ASSERT_TRUE(ekf.landmarkWorld(2, p_w_b_before));

  // Frame 2: keep A as an inlier so posterior refinement runs, but reject B
  // via a huge pixel residual while supplying a poisoned triangulation.
  auto feat_b_bad = feat_b;
  feat_b_bad.u_l += 80.0;
  feat_b_bad.u_r += 80.0;
  feat_b_bad.p_c = Eigen::Vector3d(2.0, 0.0, 4.0);

  ekf.update({feat_a, feat_b_bad});

  Eigen::Vector3d p_w_b_after;
  ASSERT_TRUE(ekf.landmarkWorld(2, p_w_b_after));
  EXPECT_NEAR((p_w_b_after - p_w_b_before).norm(), 0.0, 1e-12);
}

// Same regression for the production EKFRk4 path used by euroc_runner.
TEST(EKFRk4Test, RejectedMeasurementDoesNotCorruptLandmark) {
  const auto cam = makeCamera();
  ekf_vio::EKFRk4 ekf(cam, defaultNoiseRk4());
  ekf.state().T_wb = Sophus::SE3d();
  ekf.state().v = Eigen::Vector3d::Zero();
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-2;

  const Eigen::Vector3d p_a(0.0, 0.0, 4.0);
  const Eigen::Vector3d p_b(0.5, 0.0, 4.0);
  const auto feat_a = makeFeatureAt(cam, 1, p_a);
  const auto feat_b = makeFeatureAt(cam, 2, p_b);

  ekf.update({feat_a, feat_b});
  Eigen::Vector3d p_w_b_before;
  ASSERT_TRUE(ekf.landmarkWorld(2, p_w_b_before));

  auto feat_b_bad = feat_b;
  feat_b_bad.u_l += 80.0;
  feat_b_bad.u_r += 80.0;
  feat_b_bad.p_c = Eigen::Vector3d(2.0, 0.0, 4.0);

  ekf.update({feat_a, feat_b_bad});

  Eigen::Vector3d p_w_b_after;
  ASSERT_TRUE(ekf.landmarkWorld(2, p_w_b_after));
  EXPECT_NEAR((p_w_b_after - p_w_b_before).norm(), 0.0, 1e-12);
}

// ==========================================================================
// Test: landmark pruning still runs when every observation is a new ID.
// Without the early-return prune, failed temporal tracking grows the map
// without bound (hundreds of inserts/frame, no culling).
// ==========================================================================
TEST(EKFTest, PrunesLandmarksWhenAllFeaturesAreNew) {
  const auto cam = makeCamera();
  auto noise = defaultNoise();
  noise.landmark_max_age = 2;
  ekf_vio::EKF ekf(cam, noise);
  ekf.state().T_wb = Sophus::SE3d();

  // Seed a batch of landmarks
  auto seed = makeSyntheticFeatures(cam, 40, /*base_id=*/0, /*seed=*/7);
  ASSERT_GT(seed.size(), 10u);
  ekf.update(seed);
  const auto seeded = ekf.landmarkCount();
  ASSERT_GT(seeded, 10u);

  // Repeated all-new-ID frames: inserts keep happening, but aged seeds must
  // be pruned even though M==0 causes an early return from the update body.
  for (int frame = 0; frame < 6; ++frame) {
    auto fresh =
        makeSyntheticFeatures(cam, 40, /*base_id=*/1000 + frame * 100, /*seed=*/100u + frame);
    ekf.update(fresh);
  }

  // Seeded landmarks (age > max_age) must be gone.  Only frames with age
  // 0..max_age survive, so the map holds at most (max_age + 1) × 40 landmarks.
  EXPECT_LE(ekf.landmarkCount(), 3u * 40u);
  Eigen::Vector3d unused;
  EXPECT_FALSE(ekf.landmarkWorld(seed.front().id, unused));
}

// ==========================================================================
// Test: P stays symmetric and positive semi-definite
// ==========================================================================
TEST(EKFTest, CovarianceStaysSymmetric) {
  const auto cam = makeCamera();
  ekf_vio::EKF ekf(cam, defaultNoise());
  ekf.state().P = Eigen::Matrix<double, 15, 15>::Identity() * 1e-3;

  ekf_vio::ImuData imu;
  imu.gyro = Eigen::Vector3d(0.01, -0.02, 0.03);
  imu.accel = Eigen::Vector3d(0.1, -0.2, 9.81);

  for (int i = 0; i < 200; ++i) {
    imu.timestamp = i * 0.005;
    ekf.predict(imu, 0.005);
  }

  const auto& P = ekf.state().P;
  // Symmetry
  EXPECT_NEAR((P - P.transpose()).norm(), 0.0, 1e-12);
  // All eigenvalues >= 0
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 15, 15>> eig(P);
  EXPECT_GE(eig.eigenvalues().minCoeff(), -1e-12);
}
