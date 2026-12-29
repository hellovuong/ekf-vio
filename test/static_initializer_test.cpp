// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/static_initializer.hpp"

#include "ekf_vio/imu_propagator.hpp"
#include "ekf_vio/math_utils.hpp"

#include <Eigen/Eigenvalues>

#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using ekf_vio::Feature;
using ekf_vio::GRAVITY;
using ekf_vio::ImuData;
using ekf_vio::StaticInitializer;
using Status = StaticInitializer::Status;

constexpr double kImuRate = 200.0;
constexpr double kFrameRate = 20.0;

// A device at rest (or moving, through the hooks) seen by the initializer
struct Scene {
  Sophus::SO3d R_wb;                              // true attitude
  Eigen::Vector3d b_g = Eigen::Vector3d::Zero();  // true biases
  Eigen::Vector3d b_a = Eigen::Vector3d::Zero();
  double sigma_g = 1.6968e-4;  // white noise densities
  double sigma_a = 2.0e-3;
  double vibration = 0.0;                                // m/s², amplitude of a 73 Hz + 31 Hz shake
  Eigen::Vector3d accel_ramp = Eigen::Vector3d::Zero();  // m/s² per s, added to the accel reading
  Eigen::Vector2d pixel_rate = Eigen::Vector2d::Zero();  // px/s, drift of every feature
  double pixel_noise = 0.1;                              // px
  int features = 60;
  double depth = 0.0;  // m, stereo depth of every feature (0: none)
  double gravity = GRAVITY;

  [[nodiscard]] ImuData imu(double t, std::mt19937& rng) const {
    std::normal_distribution<double> n(0.0, 1.0);
    const double sd = std::sqrt(kImuRate);
    ImuData m;
    m.timestamp = t;
    const Eigen::Vector3d shake =
        vibration * Eigen::Vector3d(std::sin(2 * M_PI * 73.0 * t),
                                    std::sin((2 * M_PI * 31.0 * t) + 1.0),
                                    std::sin((2 * M_PI * 73.0 * t) + 2.0));
    m.accel = R_wb.inverse() * Eigen::Vector3d(0, 0, gravity) + b_a + shake + accel_ramp * t +
              sigma_a * sd * Eigen::Vector3d(n(rng), n(rng), n(rng));
    m.gyro = b_g + sigma_g * sd * Eigen::Vector3d(n(rng), n(rng), n(rng));
    return m;
  }
  [[nodiscard]] std::vector<Feature> frame(double t, std::mt19937& rng) const {
    std::normal_distribution<double> n(0.0, pixel_noise);
    std::vector<Feature> out;
    for (int i = 0; i < features; ++i) {
      Feature f{};
      f.p_c = Eigen::Vector3d(0.0, 0.0, depth);
      f.id = i;
      f.u_l = 50.0 + (7.0 * i) + (pixel_rate.x() * t) + n(rng);
      f.v_l = 40.0 + (5.0 * i) + (pixel_rate.y() * t) + n(rng);
      out.push_back(f);
    }
    return out;
  }
};

// Feed `duration` seconds; returns the first accepted result and the last status
std::optional<StaticInitializer::Result> run(StaticInitializer& init, const Scene& scene,
                                             std::mt19937& rng, double duration = 1.2) {
  const int per_frame = static_cast<int>(kImuRate / kFrameRate);
  const int n = static_cast<int>(duration * kImuRate);
  for (int k = 0; k <= n; ++k) {
    const double t = k / kImuRate;
    init.addImu(scene.imu(t, rng));
    if (k % per_frame == 0) {
      if (auto r = init.addFrame(t, scene.frame(t, rng))) return r;
    }
  }
  return std::nullopt;
}

Sophus::SO3d randomAttitude(std::mt19937& rng, double max_tilt) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  return Sophus::SO3d::exp(Eigen::Vector3d(0, 0, M_PI * u(rng))) *
         Sophus::SO3d::exp(Eigen::Vector3d(max_tilt * u(rng), max_tilt * u(rng), 0.0));
}

// Tilt error in the estimate's body frame: R_trueᵀe_z = ẑ + [ẑ]× δθ  ⇒  δθ⊥ = −[ẑ]× (ẑ_true − ẑ)
Eigen::Vector3d tiltError(const Sophus::SO3d& R_est, const Sophus::SO3d& R_true) {
  const Eigen::Vector3d z = R_est.inverse() * Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d zt = R_true.inverse() * Eigen::Vector3d::UnitZ();
  return -ekf_vio::math::skew(z) * (zt - z);
}

TEST(StaticInitializerTest, RecoversTiltAndGyroBiasWithoutNoise) {
  StaticInitializer init(StaticInitializer::Params{});
  Scene s;
  s.R_wb = Sophus::SO3d::exp(Eigen::Vector3d(0.3, -0.2, 1.0));
  s.b_g = Eigen::Vector3d(0.05, -0.08, 0.02);
  s.sigma_a = s.sigma_g = s.pixel_noise = 0.0;
  std::mt19937 rng(1);
  const auto r = run(init, s, rng);
  if (!r.has_value()) {
    FAIL() << "not accepted";
    return;
  }
  EXPECT_EQ(init.status(), Status::kAccepted);
  EXPECT_NEAR(r->stamp, 1.0, 1e-9);
  EXPECT_LT(tiltError(r->x0.T_wb.so3(), s.R_wb).norm(), 1e-9);
  EXPECT_LT((r->x0.b_g - s.b_g).norm(), 1e-12);
  EXPECT_EQ(r->x0.v, Eigen::Vector3d::Zero());
  EXPECT_EQ(r->x0.T_wb.translation(), Eigen::Vector3d::Zero());
  // Yaw is fixed by the smallest rotation: the rotation axis is horizontal
  EXPECT_NEAR(r->x0.T_wb.so3().log().z(), 0.0, 1e-12);
}

// The tilt error caused by an accel bias is  Z δb_a / g  (sign and size of P_θ,ba)
TEST(StaticInitializerTest, AccelBiasMovesTiltAsTheCrossCovarianceSays) {
  StaticInitializer init(StaticInitializer::Params{});
  const Sophus::SO3d R = Sophus::SO3d::exp(Eigen::Vector3d(0.4, 0.1, -0.7));
  const Eigen::Vector3d b_a(0.03, -0.02, 0.05);
  const Eigen::Vector3d a_mean = R.inverse() * Eigen::Vector3d(0, 0, GRAVITY) + b_a;
  const auto r =
      init.solve(a_mean, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero(), Eigen::Matrix3d::Zero());
  const Eigen::Vector3d z = r.x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d predicted = ekf_vio::math::skew(z) * b_a / GRAVITY;  // δb_a = b_a − 0
  const Eigen::Vector3d actual = tiltError(r.x0.T_wb.so3(), R);
  EXPECT_LT((actual - predicted).norm(), 2e-5);  // second order: (0.06/9.81)² ≈ 4e-5
  // The same relation in P0:  P_θ,ba = Z P_ba / g
  const double s2 = 0.1 * 0.1;
  EXPECT_LT((r.P0.block<3, 3>(6, 12) - ekf_vio::math::skew(z) * s2 / GRAVITY).norm(), 1e-12);
  EXPECT_NEAR(r.tilt_sigma, 0.1 / GRAVITY, 1e-3);
}

// With accel intrinsics in the prior, ẑ is built from (I + D_a)(ā − b_a0) and the coupling is
// Z (I + D_a) δb_a / g
TEST(StaticInitializerTest, AccelIntrinsicsEnterTheCrossCovariance) {
  ekf_vio::ImuState prior;
  prior.d_a << 0.02, -0.01, -0.015, 0.008, 0.012, 0.01;
  const StaticInitializer init(StaticInitializer::Params{}, prior);
  const Eigen::Matrix3d Ta =
      Eigen::Matrix3d::Identity() + ekf_vio::ImuPropagator::accelMatrix(prior.d_a);
  const Sophus::SO3d R = Sophus::SO3d::exp(Eigen::Vector3d(-0.3, 0.5, 0.2));
  const Eigen::Vector3d b_a(0.02, 0.04, -0.03);
  // a = Ta (a_meas − b_a) = g Rᵀe_z
  const Eigen::Vector3d a_mean =
      Ta.inverse() * (R.inverse() * Eigen::Vector3d(0, 0, GRAVITY)) + b_a;
  const auto r =
      init.solve(a_mean, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero(), Eigen::Matrix3d::Zero());
  const Eigen::Vector3d z = r.x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
  const Eigen::Matrix3d J = ekf_vio::math::skew(z) * Ta / GRAVITY;
  EXPECT_LT((tiltError(r.x0.T_wb.so3(), R) - J * b_a).norm(), 2e-5);
  EXPECT_LT((r.P0.block<3, 3>(6, 12) - J * 0.01).norm(), 1e-12);
}

TEST(StaticInitializerTest, CovarianceIsSymmetricPositiveDefinite) {
  StaticInitializer::Params p;
  const StaticInitializer init(p);
  const auto r = init.solve(Eigen::Vector3d(1.0, -2.0, 9.5), Eigen::Vector3d::Zero(),
                            Eigen::Matrix3d::Identity() * 1e-6, Eigen::Matrix3d::Identity() * 1e-8);
  EXPECT_LT((r.P0 - r.P0.transpose()).norm(), 1e-15);
  const Eigen::SelfAdjointEigenSolver<ekf_vio::ImuMat> es(r.P0);
  EXPECT_GT(es.eigenvalues().minCoeff(), 0.0);

  // The yaw variance is the variance about ẑ only: it adds nothing to the tilt
  const Eigen::Vector3d z = r.x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
  const Eigen::Matrix3d P_tt = r.P0.block<3, 3>(6, 6);
  EXPECT_NEAR(z.dot(P_tt * z), p.yaw_var, 1e-15);
  p.yaw_var = 0.0;
  const auto r0 = StaticInitializer(p).solve(
      Eigen::Vector3d(1.0, -2.0, 9.5), Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity() * 1e-6,
      Eigen::Matrix3d::Identity() * 1e-8);
  const Eigen::Vector3d u = z.unitOrthogonal();
  EXPECT_NEAR(u.dot(P_tt * u), u.dot(r0.P0.block<3, 3>(6, 6) * u), 1e-15);
}

TEST(StaticInitializerTest, NeedsTwoSubWindows) {
  StaticInitializer::Params p;
  p.sub_windows = 1;  // the variance of the means would divide by zero
  EXPECT_THROW(StaticInitializer{p}, std::invalid_argument);
  p.sub_windows = 2;
  EXPECT_NO_THROW(StaticInitializer{p});
}

// Monte Carlo: the errors of (tilt, b_g, b_a) are distributed as P0 says
TEST(StaticInitializerTest, ErrorsAreConsistentWithCovariance) {
  const StaticInitializer::Params p;  // the production covariance
  std::mt19937 rng(42);
  std::normal_distribution<double> n(0.0, 1.0);
  const int trials = 1000;
  double nees_sum = 0.0;
  int inside_3sigma = 0;
  double tilt_sq = 0.0;
  for (int i = 0; i < trials; ++i) {
    Scene s;
    s.R_wb = randomAttitude(rng, 0.5);
    s.b_a = p.accel_bias_sigma * Eigen::Vector3d(n(rng), n(rng), n(rng));
    s.b_g = 0.05 * Eigen::Vector3d(n(rng), n(rng), n(rng));
    StaticInitializer init(p);
    const auto r = run(init, s, rng);
    if (!r.has_value()) {
      FAIL() << "trial " << i << " status " << static_cast<int>(init.status());
      return;
    }

    // Error vector [tilt (2, in the plane normal to ẑ), δb_g (3), δb_a (3)]
    const Eigen::Vector3d z = r->x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
    Eigen::Matrix<double, 3, 2> B;
    B.col(0) = z.unitOrthogonal();
    B.col(1) = z.cross(B.col(0));
    Eigen::Matrix<double, 9, 8> S = Eigen::Matrix<double, 9, 8>::Zero();  // rows θ, b_g, b_a
    S.block<3, 2>(0, 0) = B;
    S.block<6, 6>(3, 2).setIdentity();
    Eigen::Matrix<double, 9, 1> e9;
    e9 << tiltError(r->x0.T_wb.so3(), s.R_wb), s.b_g - r->x0.b_g, s.b_a - r->x0.b_a;
    const Eigen::Matrix<double, 8, 1> e = S.transpose() * e9;
    const Eigen::Matrix<double, 8, 8> P = S.transpose() * r->P0.block<9, 9>(6, 6) * S;
    nees_sum += e.dot(P.ldlt().solve(e));
    const Eigen::Vector2d tilt = e.head<2>();
    tilt_sq += tilt.squaredNorm();
    if (std::abs(tilt.x()) < 3.0 * std::sqrt(P(0, 0)) &&
        std::abs(tilt.y()) < 3.0 * std::sqrt(P(1, 1)))
      ++inside_3sigma;
  }
  const double nees = nees_sum / trials;
  const double tilt_rms_deg = std::sqrt(tilt_sq / (2.0 * trials)) * 180.0 / M_PI;
  RecordProperty("nees", std::to_string(nees));
  std::cout << "mean NEES (8 dof) " << nees << ", tilt RMS per axis " << tilt_rms_deg << " deg, "
            << inside_3sigma << "/" << trials << " inside 3 sigma\n";
  // 8 degrees of freedom, expected mean 7.02:
  //  - b_a (3): the prior, exact                                              3
  //  - tilt given b_a (2): C_a = max(s², σ²/T) with s² ~ σ² χ²₉/9 (10 sub-windows);
  //    E[σ² / max(s², σ²)] = 0.888                                            2 × 0.888
  //  - b_g (3): the same, and P0 adds the Earth rate, absent here:
  //    (7.29e-5)² / (1.70e-4)² = 18 %                                         3 × 0.888 / 1.18
  // The standard deviation of the mean over 1000 trials is √(2·8/1000) = 0.13.
  EXPECT_GT(nees, 6.6);
  EXPECT_LT(nees, 7.5);
  EXPECT_GE(inside_3sigma, trials * 99 / 100);                    // at least 99 % within 3 sigma
  EXPECT_NEAR(tilt_rms_deg, 0.1 / GRAVITY * 180.0 / M_PI, 0.05);  // 0.58 deg: the bias prior
}

// Rotor vibration (EuRoC at rest: accel sample σ up to 1.1 m/s²) must not prevent the start
TEST(StaticInitializerTest, AcceptsAVibratingPlatformAtRest) {
  const StaticInitializer::Params p;
  std::mt19937 rng(7);
  int accepted = 0;
  int inside = 0;
  const int trials = 200;
  for (int i = 0; i < trials; ++i) {
    Scene s;
    s.R_wb = randomAttitude(rng, 0.3);
    s.vibration = 1.5;  // sample σ ≈ 1.06 m/s² per axis
    StaticInitializer init(p);
    const auto r = run(init, s, rng, 2.0);
    if (!r) continue;
    ++accepted;
    if (tiltError(r->x0.T_wb.so3(), s.R_wb).norm() < 3.0 * std::numbers::sqrt2 * r->tilt_sigma)
      ++inside;
  }
  EXPECT_EQ(accepted, trials);
  EXPECT_GE(inside, trials * 99 / 100);
}

// The image test passes a sideways velocity up to Z m / (f T): that is the least velocity σ
TEST(StaticInitializerTest, VelocitySigmaFollowsTheDepthOfTheScene) {
  StaticInitializer::Params p;
  p.focal_px = 458.0;
  std::mt19937 rng(11);
  for (const auto& [depth, expected] :
       {std::pair{3.0, 0.02}, std::pair{30.0, 30.0 / 458.0}, std::pair{0.0, 0.02}}) {
    Scene s;
    s.depth = depth;
    StaticInitializer init(p);
    const auto r = run(init, s, rng);
    if (!r.has_value()) {
      FAIL() << "not accepted at depth " << depth;
      return;
    }
    EXPECT_NEAR(std::sqrt(r->P0(3, 3)), expected, 1e-9);
    EXPECT_NEAR(init.measured().velocity_sigma, expected, 1e-9);
    EXPECT_DOUBLE_EQ(init.measured().median_depth, depth);
  }
  // The scene at 30 m moving sideways at 0.05 m/s shifts by 458 · 0.05 / 30 = 0.76 px in 1 s:
  // the test passes it, and 0.05 m/s is inside the σ of 0.066 m/s (not inside 0.02 m/s)
  Scene moving;
  moving.depth = 30.0;
  moving.pixel_rate = Eigen::Vector2d(458.0 * 0.05 / 30.0, 0.0);
  StaticInitializer init(p);
  const auto r = run(init, moving, rng);
  if (!r.has_value()) {
    FAIL() << "a motion below the image threshold was refused";
    return;
  }
  EXPECT_GT(std::sqrt(r->P0(3, 3)), 0.05);
}

TEST(StaticInitializerTest, RejectsConstantVelocitySeenByTheCamera) {
  StaticInitializer init(StaticInitializer::Params{});
  Scene s;                                   // IMU at rest: constant velocity is invisible to it
  s.pixel_rate = Eigen::Vector2d(2.0, 0.0);  // 2 px over the window
  std::mt19937 rng(3);
  EXPECT_FALSE(run(init, s, rng, 2.0).has_value());
  EXPECT_EQ(init.status(), Status::kImageMotion);
}

TEST(StaticInitializerTest, RejectsChangingAcceleration) {
  StaticInitializer init(StaticInitializer::Params{});
  Scene s;
  s.accel_ramp = Eigen::Vector3d(1.0, 0.0, 0.0);  // 1 m/s² per second, image still
  std::mt19937 rng(4);
  EXPECT_FALSE(run(init, s, rng, 1.2).has_value());
  EXPECT_EQ(init.status(), Status::kImuMotion);
}

TEST(StaticInitializerTest, RejectsWrongGravityNorm) {
  StaticInitializer init(StaticInitializer::Params{});
  Scene s;
  s.gravity = GRAVITY + 1.0;  // e.g. constant acceleration, or a wrong accelerometer unit
  std::mt19937 rng(5);
  EXPECT_FALSE(run(init, s, rng, 2.0).has_value());
  EXPECT_EQ(init.status(), Status::kGravityNorm);
}

TEST(StaticInitializerTest, NeedsEnoughFeaturesAndAFullWindow) {
  StaticInitializer init(StaticInitializer::Params{});
  Scene s;
  s.features = 6;
  std::mt19937 rng(6);
  EXPECT_FALSE(run(init, s, rng, 2.0).has_value());
  EXPECT_EQ(init.status(), Status::kFewFeatures);

  StaticInitializer early(StaticInitializer::Params{});
  const Scene ok;
  EXPECT_FALSE(run(early, ok, rng, 0.9).has_value());  // shorter than the window
  EXPECT_EQ(early.status(), Status::kWaiting);
}

}  // namespace

// A device in the hands: it turns, and its velocity wanders with σ_v around zero.  The gravity axis
// must be right within the covariance (tilt NEES, 2 degrees of freedom), and the bias stays at the
// prior although the mean rate is not zero.
TEST(HeldInitializerTest, TiltIsConsistentForADeviceThatTurns) {
  const ekf_vio::HeldInitializer::Params params;
  std::mt19937 rng(3U);
  std::normal_distribution<double> n(0.0, 1.0);
  const auto random = [&](double sigma) {
    return Eigen::Vector3d(sigma * n(rng), sigma * n(rng), sigma * n(rng));
  };
  constexpr int runs = 200;
  constexpr double span = 0.75;
  double nees = 0.0;
  int accepted = 0;
  for (int run = 0; run < runs; ++run) {
    ekf_vio::HeldInitializer init(params);
    Sophus::SO3d R = Sophus::SO3d::exp(random(0.8));
    const Eigen::Vector3d w = random(0.3);
    const Eigen::Vector3d b_a = random(params.common.accel_bias_sigma);
    const Eigen::Vector3d a_w = random(params.velocity_sigma) / span;  // Δv/T
    const int count = static_cast<int>(span * kImuRate);
    for (int i = 0; i <= count; ++i) {
      if (i > 0) R = R * Sophus::SO3d::exp(w / kImuRate);
      ImuData m;
      m.timestamp = i / kImuRate;
      m.accel = R.inverse() * (a_w + Eigen::Vector3d(0, 0, GRAVITY)) + b_a;
      m.gyro = w;
      init.addImu(m);
    }
    const auto result = init.solve();
    if (!result) continue;  // beyond the 3σ gate
    ++accepted;
    EXPECT_TRUE(result->x0.b_g.isZero());
    EXPECT_DOUBLE_EQ(result->stamp, count / kImuRate);
    // Tilt error in the body frame, δθ = ẑ × z_true to first order; ẑ is the free yaw direction
    const Eigen::Vector3d z_true = R.inverse() * Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d z = result->x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d e = z_true.cross(z);
    Eigen::Matrix3d P = result->P0.block<3, 3>(6, 6);
    P += z * z.transpose();  // makes the yaw direction, where e is zero, invertible
    nees += e.dot(P.ldlt().solve(e));
  }
  EXPECT_GE(accepted, runs - 4);
  // 99 % band of χ²(400)/200
  EXPECT_GT(nees / accepted, 1.65);
  EXPECT_LT(nees / accepted, 2.38);
  RecordProperty("anees_tilt", std::to_string(nees / accepted));
}

TEST(HeldInitializerTest, WaitsForReadingsOfTheSizeOfGravity) {
  ekf_vio::HeldInitializer init({});
  const auto feed = [&](double from, double to, double norm) {
    for (int i = 0; i < static_cast<int>((to - from) * kImuRate); ++i) {
      ImuData m;
      m.timestamp = from + (i / kImuRate);
      m.accel = Eigen::Vector3d(0, 0, norm);
      m.gyro.setZero();
      init.addImu(m);
    }
  };
  feed(0.0, 0.2, GRAVITY);
  EXPECT_FALSE(init.solve().has_value());  // too short
  feed(0.2, 2.0, GRAVITY + 1.0);
  EXPECT_FALSE(init.solve().has_value());  // accelerates
  feed(2.0, 4.0, GRAVITY);
  EXPECT_TRUE(init.solve().has_value());
}
