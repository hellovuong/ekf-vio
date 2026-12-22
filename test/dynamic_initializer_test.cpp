// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/dynamic_initializer.hpp"

#include "ekf_vio/math_utils.hpp"

#include "handheld_motion.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <random>
#include <vector>

namespace {

using ekf_vio::DynamicInitializer;
using ekf_vio::GRAVITY;
using ekf_vio::ImuPreintegration;
using ekf_vio::ImuPreintegrator;
using ekf_vio::ImuPropagator;
using ekf_vio::ImuState;
using ekf_vio::test::HandheldMotion;
using Status = DynamicInitializer::Status;

constexpr double kImuRate = 200.0;
constexpr double kKeyframeRate = 20.0;

struct Window {
  std::vector<DynamicInitializer::Keyframe> keyframes;
  std::vector<ImuPreintegration> pre;
};

struct Noise {
  double sigma_theta = 2.0e-3;  // rad, per keyframe pose
  double sigma_p = 3.0e-3;      // m
  bool imu = true;
};

// Keyframe poses relative to the first, with vision noise, and the IMU between them
// preintegrated at zero biases (the prior mean)
Window makeWindow(const HandheldMotion& m, double t0, double duration, const Noise& noise,
                  std::mt19937& rng) {
  const ImuPropagator::NoiseParams imu_noise;
  std::normal_distribution<double> n(0.0, 1.0);
  const auto vec = [&]() { return Eigen::Vector3d(n(rng), n(rng), n(rng)); };
  const int per_kf = static_cast<int>(kImuRate / kKeyframeRate);
  const int n_kf = static_cast<int>(std::lround(duration * kKeyframeRate)) + 1;
  const Sophus::SE3d T_w_b0 = m.pose(t0);
  Window w;
  ImuPreintegrator pre(imu_noise, ImuState{});
  const auto reading = [&](int k) {
    const double t = t0 + (k / kImuRate);
    return noise.imu ? m.imu(t, imu_noise.sigma_gyro, imu_noise.sigma_accel, kImuRate, rng)
                     : m.imu(t);
  };
  // The last reading of one interval is the first of the next: the same noisy sample
  ekf_vio::ImuData last = reading(0);
  for (int i = 0; i < n_kf; ++i) {
    const double t = t0 + (i / kKeyframeRate);
    Sophus::SE3d T = T_w_b0.inverse() * m.pose(t);
    if (i > 0) {
      T.so3() = T.so3() * Sophus::SO3d::exp(noise.sigma_theta * vec());
      T.translation() += noise.sigma_p * vec();
    }
    w.keyframes.push_back({.stamp = t, .T_b0_b = T});
    if (i + 1 < n_kf) {
      pre.start(last);
      for (int k = 1; k <= per_kf; ++k) {
        last = reading((i * per_kf) + k);
        pre.add(last);
      }
      w.pre.push_back(pre.result());
    }
  }
  return w;
}

// Errors of a result against the motion, in quantities that do not depend on the yaw of
// the world frame (which the window cannot observe):
//   tilt:  δθ⊥ in the body frame, from the direction of world z seen in the body
//   v_b:   velocity in the body frame;  v_b,true − v̂_b = R̂ᵀ δv + [v̂_b]× δθ
struct Errors {
  Eigen::Vector3d tilt, v_body, b_g, b_a;
  double nees_tilt, nees_v, nees_bg, nees_ba;
};

Errors errors(const DynamicInitializer::Result& r, const HandheldMotion& m) {
  const Sophus::SO3d R_true = m.rotation(r.stamp);
  const Sophus::SO3d& R = r.x0.T_wb.so3();
  const Eigen::Vector3d z = R.inverse() * Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d zt = R_true.inverse() * Eigen::Vector3d::UnitZ();
  Errors e;
  e.tilt = -ekf_vio::math::skew(z) * (zt - z);
  const Eigen::Vector3d vb = R.inverse() * r.x0.v;
  e.v_body = (R_true.inverse() * m.velocity(r.stamp)) - vb;
  e.b_g = m.b_g - r.x0.b_g;
  e.b_a = m.b_a - r.x0.b_a;

  // Tilt: two coordinates in the plane normal to ẑ
  Eigen::Matrix<double, 3, 2> B;
  B.col(0) = z.unitOrthogonal();
  B.col(1) = z.cross(B.col(0));
  const Eigen::Matrix3d P_tt = r.P0.block<3, 3>(6, 6);
  const Eigen::Vector2d t2 = B.transpose() * e.tilt;
  e.nees_tilt = t2.dot((B.transpose() * P_tt * B).ldlt().solve(t2));
  // Body velocity: A [δv; δθ]
  Eigen::Matrix<double, 3, 6> A;
  A << R.matrix().transpose(), ekf_vio::math::skew(vb);
  const Eigen::Matrix<double, 6, 6> P_vt = r.P0.block<6, 6>(3, 3);
  e.nees_v = e.v_body.dot((A * P_vt * A.transpose()).ldlt().solve(e.v_body));
  e.nees_bg = e.b_g.dot(r.P0.block<3, 3>(9, 9).ldlt().solve(e.b_g));
  e.nees_ba = e.b_a.dot(r.P0.block<3, 3>(12, 12).ldlt().solve(e.b_a));
  return e;
}

HandheldMotion fixedMotion() {
  HandheldMotion m;
  m.R0 = Sophus::SO3d::exp(Eigen::Vector3d(0.5, -0.3, 2.0));
  m.b_g = Eigen::Vector3d(0.03, -0.02, 0.04);
  m.b_a = Eigen::Vector3d(0.06, -0.09, 0.04);
  return m;
}

double deg(double rad) {
  return rad * 180.0 / std::numbers::pi;
}

// ---------------------------------------------------------------------------
// Without noise, and told so (tiny vision noise, a wide accel bias prior), the solver must
// return the motion's own values: this checks the residuals, Jacobians and frames.
TEST(DynamicInitializerTest, ExactWithoutNoise) {
  const HandheldMotion m = fixedMotion();
  std::mt19937 rng(1);
  const Window w = makeWindow(m, 0.3, 2.0, {.sigma_theta = 0.0, .sigma_p = 0.0, .imu = false}, rng);
  DynamicInitializer::Params params;
  params.sigma_theta = 1e-6;
  params.sigma_p = 1e-6;
  params.accel_bias_sigma = 10.0;
  const DynamicInitializer init(params);
  const auto r = init.solve(w.keyframes, w.pre);
  ASSERT_EQ(r.status, Status::kAccepted);
  EXPECT_NEAR(r.stamp, 2.3, 1e-12);
  // Step 1 alone finds the gyro bias.  Step 2 runs at the prior accel bias (0), so its
  // gravity is off by about |b_a| = 0.11 m/s²; the refinement removes that.
  EXPECT_LT((r.b_g_step1 - m.b_g).norm(), 1e-5);
  EXPECT_NEAR(r.gravity_norm, GRAVITY, 0.15);
  const Errors e = errors(r, m);
  EXPECT_LT(deg(e.tilt.norm()), 0.01);
  EXPECT_LT(e.v_body.norm(), 5e-4);
  EXPECT_LT(e.b_g.norm(), 2e-5);
  EXPECT_LT(e.b_a.norm(), 2e-3);
  // World frame: z up, origin at the last keyframe, yaw from the smallest rotation of b0
  EXPECT_EQ(r.x0.T_wb.translation(), Eigen::Vector3d::Zero());
  EXPECT_NEAR(r.R_w_b0.log().z(), 0.0, 1e-12);
  const Eigen::Vector3d g_true_b0 = m.rotation(0.3).inverse() * Eigen::Vector3d(0, 0, -GRAVITY);
  EXPECT_LT(((r.R_w_b0 * g_true_b0) - Eigen::Vector3d(0, 0, -GRAVITY)).norm(), 2e-3);
  // P0 is symmetric positive definite
  EXPECT_LT((r.P0 - r.P0.transpose()).norm(), 1e-15);
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<ekf_vio::ImuMat>(r.P0).eigenvalues().minCoeff(), 0.0);
}

struct Stats {
  int accepted = 0;
  double rms_tilt_deg = 0, median_tilt_deg = 0, p95_tilt_deg = 0, rms_v = 0, rms_bg = 0, rms_ba = 0;
  double nees_tilt = 0, nees_v = 0, nees_bg = 0, nees_ba = 0;  // per degree of freedom
  double pred_tilt_deg = 0, pred_v = 0;
  double chi2 = 0;  // mean weighted squared residual per degree of freedom
};

// `runs` random motions with biases drawn from the priors
Stats monteCarlo(const DynamicInitializer::Params& params, double duration, double pos_scale,
                 double rot_scale, int runs, unsigned seed) {
  const DynamicInitializer init(params);
  std::mt19937 rng(seed);
  std::normal_distribution<double> n(0.0, 1.0);
  Stats s;
  std::vector<double> tilt;
  for (int k = 0; k < runs; ++k) {
    HandheldMotion m;
    m.randomize(rng);
    m.pos_scale = pos_scale;
    m.rot_scale = rot_scale;
    m.b_g = 0.02 * Eigen::Vector3d(n(rng), n(rng), n(rng));
    m.b_a = params.accel_bias_sigma * Eigen::Vector3d(n(rng), n(rng), n(rng));
    const Window w = makeWindow(m, 0.0, duration, Noise{}, rng);
    const auto r = init.solve(w.keyframes, w.pre);
    if (r.status != Status::kAccepted) continue;
    ++s.accepted;
    const Errors e = errors(r, m);
    s.nees_tilt += e.nees_tilt / 2;
    s.nees_v += e.nees_v / 3;
    s.nees_bg += e.nees_bg / 3;
    s.nees_ba += e.nees_ba / 3;
    s.rms_tilt_deg += e.tilt.squaredNorm();
    s.rms_v += e.v_body.squaredNorm();
    s.rms_bg += e.b_g.squaredNorm();
    s.rms_ba += e.b_a.squaredNorm();
    s.pred_tilt_deg += deg(r.tilt_sigma);
    s.pred_v += r.velocity_sigma;
    s.chi2 += r.chi2_per_dof;
    tilt.push_back(deg(e.tilt.norm()));
  }
  if (s.accepted == 0) return s;
  const double N = s.accepted;
  std::ranges::sort(tilt);
  s.median_tilt_deg = tilt[tilt.size() / 2];
  s.p95_tilt_deg = tilt[tilt.size() * 95 / 100];
  s.rms_tilt_deg = deg(std::sqrt(s.rms_tilt_deg / N));
  s.rms_v = std::sqrt(s.rms_v / N);
  s.rms_bg = std::sqrt(s.rms_bg / N);
  s.rms_ba = std::sqrt(s.rms_ba / N);
  for (double* v :
       {&s.nees_tilt, &s.nees_v, &s.nees_bg, &s.nees_ba, &s.pred_tilt_deg, &s.pred_v, &s.chi2})
    *v /= N;
  return s;
}

void print(const char* label, const Stats& s, int runs) {
  std::printf(
      "%-22s acc %3d/%d | tilt deg rms %.3f med %.3f p95 %.3f (pred %.3f) | v %.4f (pred %.4f) | "
      "b_g %.5f b_a %.4f | NEES/dof tilt %.2f v %.2f bg %.2f ba %.2f | chi2/dof %.3f\n",
      label, s.accepted, runs, s.rms_tilt_deg, s.median_tilt_deg, s.p95_tilt_deg, s.pred_tilt_deg,
      s.rms_v, s.pred_v, s.rms_bg, s.rms_ba, s.nees_tilt, s.nees_v, s.nees_bg, s.nees_ba, s.chi2);
}

// Accuracy and consistency at the default window: 2 s of handheld motion
TEST(DynamicInitializerTest, MonteCarloAccuracyAndConsistency) {
  const int runs = 400;
  const Stats s = monteCarlo(DynamicInitializer::Params{}, 2.0, 1.0, 1.0, runs, 42);
  print("2 s, handheld", s, runs);
  ASSERT_GT(s.accepted, runs * 95 / 100);
  // Measured: tilt 0.51° RMS, 0.89° at 95 %; body velocity 0.008 m/s; gyro bias 5e-4 rad/s.
  // The tilt is still tied to the accel bias (prior 0.1 m/s² ⇒ 0.58° per axis at rest):
  // 2 s of ±7° rotation separates the two only in part.
  EXPECT_LT(s.rms_tilt_deg, 0.65);
  EXPECT_LT(s.p95_tilt_deg, 1.0);
  EXPECT_LT(s.rms_v, 0.012);
  EXPECT_LT(s.rms_bg, 1e-3);
  // The fit itself: mean χ² per degree of freedom (σ of one window 0.09, of the mean 0.005)
  EXPECT_NEAR(s.chi2, 1.0, 0.03);
  // Consistency: mean NEES per degree of freedom.  With 400 runs its σ is √(2/(400 d)) ≤ 0.05.
  for (const double v : {s.nees_tilt, s.nees_v, s.nees_bg, s.nees_ba}) {
    EXPECT_GT(v, 0.8);
    EXPECT_LT(v, 1.2);
  }
}

// More motion or a longer window separates accel bias and gravity; the covariance follows
TEST(DynamicInitializerTest, LongerWindowAndMoreRotationImproveTilt) {
  const int runs = 100;
  const DynamicInitializer::Params params;
  const Stats s1 = monteCarlo(params, 1.0, 1.0, 1.0, runs, 1);
  const Stats s2 = monteCarlo(params, 2.0, 1.0, 1.0, runs, 2);
  const Stats s4 = monteCarlo(params, 4.0, 1.0, 1.0, runs, 3);
  const Stats r3 = monteCarlo(params, 2.0, 1.0, 3.0, runs, 4);
  print("1 s", s1, runs);
  print("2 s", s2, runs);
  print("4 s", s4, runs);
  print("2 s, 3x rotation", r3, runs);
  EXPECT_LT(s2.rms_tilt_deg, s1.rms_tilt_deg);
  EXPECT_LT(s4.rms_tilt_deg, s2.rms_tilt_deg);
  EXPECT_LT(r3.rms_tilt_deg, s2.rms_tilt_deg);
  for (const Stats* s : {&s1, &s2, &s4, &r3}) {
    EXPECT_GT(s->accepted, runs * 9 / 10);
    for (const double v : {s->nees_tilt, s->nees_v, s->nees_bg, s->nees_ba}) {
      EXPECT_GT(v, 0.65);  // σ of the mean with 100 runs is up to 0.1
      EXPECT_LT(v, 1.35);
    }
  }
}

// Almost no motion.  With the default accel bias prior the answer is the one of a start
// from rest (tilt tied to the prior) and its covariance says so.  With a wide prior nothing
// fixes the tilt and the window is refused.
TEST(DynamicInitializerTest, SlowMotion) {
  const int runs = 100;
  const Stats s = monteCarlo(DynamicInitializer::Params{}, 2.0, 0.02, 0.02, runs, 5);
  print("2 s, almost at rest", s, runs);
  EXPECT_GT(s.accepted, 90);
  EXPECT_NEAR(s.pred_tilt_deg, deg(0.1 / GRAVITY), 0.05);  // σ_ba / g, as at rest
  EXPECT_GT(s.nees_tilt, 0.7);
  EXPECT_LT(s.nees_tilt, 1.3);

  DynamicInitializer::Params wide;
  wide.accel_bias_sigma = 0.5;  // σ_ba / g = 2.9° > the 1.5° limit
  HandheldMotion m;
  m.pos_scale = m.rot_scale = 0.02;
  std::mt19937 rng(6);
  const Window w = makeWindow(m, 0.0, 2.0, Noise{}, rng);
  const auto r = DynamicInitializer(wide).solve(w.keyframes, w.pre);
  EXPECT_EQ(r.status, Status::kWeakExcitation);
  EXPECT_GT(r.tilt_sigma, 0.026);
}

TEST(DynamicInitializerTest, RejectsWrongGravityMagnitudeAndShortWindows) {
  const HandheldMotion m = fixedMotion();
  std::mt19937 rng(3);
  const Window w = makeWindow(m, 0.3, 2.0, Noise{}, rng);
  // A world with 1 m/s² more gravity than the solver is told
  DynamicInitializer::Params params;
  params.gravity = GRAVITY - 1.0;
  EXPECT_EQ(DynamicInitializer(params).solve(w.keyframes, w.pre).status, Status::kGravityNorm);

  const Window brief = makeWindow(m, 0.3, 0.4, Noise{}, rng);  // 9 keyframes
  EXPECT_EQ(
      DynamicInitializer(DynamicInitializer::Params{}).solve(brief.keyframes, brief.pre).status,
      Status::kFewKeyframes);
  // Sizes that do not match
  Window bad = w;
  bad.pre.pop_back();
  EXPECT_EQ(DynamicInitializer(DynamicInitializer::Params{}).solve(bad.keyframes, bad.pre).status,
            Status::kFewKeyframes);
}

// The predicted σ do not depend on the data: only the residuals show that a pose is wrong
TEST(DynamicInitializerTest, RejectsAPoseOutlierByItsResiduals) {
  const HandheldMotion m = fixedMotion();
  std::mt19937 rng(8);
  const Window w = makeWindow(m, 0.3, 2.0, Noise{}, rng);
  const DynamicInitializer init(DynamicInitializer::Params{});
  const auto good = init.solve(w.keyframes, w.pre);
  ASSERT_EQ(good.status, Status::kAccepted);
  EXPECT_LT(good.chi2_per_dof, 1.3);

  Window bad = w;
  bad.keyframes[20].T_b0_b.translation() += Eigen::Vector3d(0.03, -0.03, 0.02);  // 4.7 cm
  const auto r = init.solve(bad.keyframes, bad.pre);
  EXPECT_EQ(r.status, Status::kPoorFit);
  EXPECT_GT(r.chi2_per_dof, 1.5);
  // The predicted σ are the same as for the good window: they cannot flag it
  EXPECT_NEAR(r.tilt_sigma, good.tilt_sigma, 0.02 * good.tilt_sigma);

  // A preintegration that spans another interval than its two keyframes
  Window shifted = w;
  shifted.pre[10] = w.pre[25];
  const auto rs = init.solve(shifted.keyframes, shifted.pre);
  // So far off that Gauss-Newton may not settle in its 8 steps: either refusal is right
  EXPECT_TRUE(rs.status == Status::kPoorFit || rs.status == Status::kNotConverged);
  EXPECT_GT(rs.chi2_per_dof, 10.0);
}

TEST(DynamicInitializerTest, RejectsEmptyAndNonFiniteInput) {
  const HandheldMotion m = fixedMotion();
  std::mt19937 rng(9);
  const Window w = makeWindow(m, 0.3, 2.0, Noise{}, rng);
  const DynamicInitializer init(DynamicInitializer::Params{});

  // start() without add(): no duration, zero covariance
  Window empty = w;
  ImuPreintegrator pre(ImuPropagator::NoiseParams{}, ImuState{});
  pre.start(m.imu(0.8));
  empty.pre[10] = pre.result();
  auto r = init.solve(empty.keyframes, empty.pre);
  EXPECT_EQ(r.status, Status::kBadInput);

  Window nan = w;
  nan.pre[3].dv.x() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(init.solve(nan.keyframes, nan.pre).status, Status::kBadInput);
  nan = w;
  nan.keyframes[5].T_b0_b.translation().y() = std::numeric_limits<double>::infinity();
  EXPECT_EQ(init.solve(nan.keyframes, nan.pre).status, Status::kBadInput);
}

}  // namespace
