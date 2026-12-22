// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/imu_preintegration.hpp"

#include "handheld_motion.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <random>

namespace {

using ekf_vio::GRAVITY;
using ekf_vio::ImuPreintegration;
using ekf_vio::ImuPreintegrator;
using ekf_vio::ImuPropagator;
using ekf_vio::ImuState;
using ekf_vio::test::HandheldMotion;

constexpr double kRate = 200.0;

HandheldMotion motion() {
  HandheldMotion m;
  m.R0 = Sophus::SO3d::exp(Eigen::Vector3d(0.3, -0.4, 1.1));
  m.b_g = Eigen::Vector3d(0.02, -0.03, 0.01);
  m.b_a = Eigen::Vector3d(0.05, 0.08, -0.06);
  return m;
}

// Preintegrate the readings of `m` from t0 to t1 at the linearisation biases (bg, ba)
ImuPreintegration integrate(const HandheldMotion& m, double t0, double t1,
                            const Eigen::Vector3d& bg, const Eigen::Vector3d& ba,
                            std::mt19937* rng = nullptr,
                            const ImuPropagator::NoiseParams& noise = {}) {
  ImuState bias;
  bias.b_g = bg;
  bias.b_a = ba;
  ImuPreintegrator pre(noise, bias);
  const int n = static_cast<int>(std::lround((t1 - t0) * kRate));
  const auto reading = [&](int k) {
    const double t = t0 + (k / kRate);
    return rng != nullptr ? m.imu(t, noise.sigma_gyro, noise.sigma_accel, kRate, *rng) : m.imu(t);
  };
  pre.start(reading(0));
  for (int k = 1; k <= n; ++k)
    pre.add(reading(k));
  return pre.result();
}

// (Δp, Δv, Log(ΔR_refᵀ ΔR)) as one vector
Eigen::Matrix<double, 9, 1> minus(const ImuPreintegration& a, const ImuPreintegration& ref) {
  Eigen::Matrix<double, 9, 1> d;
  d << a.dp - ref.dp, a.dv - ref.dv, (ref.dR.inverse() * a.dR).log();
  return d;
}

// ---------------------------------------------------------------------------
// The deltas reproduce the motion:  R_j = R_i ΔR,  v_j = v_i + g Δt + R_i Δv,
// p_j = p_i + v_i Δt + ½ g Δt² + R_i Δp, with g = (0, 0, −G) and the true biases.
TEST(ImuPreintegrationTest, DeltasReproduceTheMotion) {
  const HandheldMotion m = motion();
  const double t0 = 0.35;
  const double t1 = 1.35;
  const ImuPreintegration d = integrate(m, t0, t1, m.b_g, m.b_a);
  const Eigen::Vector3d g(0, 0, -GRAVITY);
  const Sophus::SO3d R_i = m.rotation(t0);
  EXPECT_NEAR(d.dt, 1.0, 1e-12);
  EXPECT_LT((R_i * d.dR).inverse().matrix().cwiseAbs().maxCoeff(), 1.0 + 1e-9);
  EXPECT_LT(((R_i * d.dR).inverse() * m.rotation(t1)).log().norm(), 2e-5);                // rad
  EXPECT_LT((m.velocity(t0) + (g * d.dt) + (R_i * d.dv) - m.velocity(t1)).norm(), 2e-4);  // m/s
  EXPECT_LT((m.position(t0) + (m.velocity(t0) * d.dt) + (0.5 * g * d.dt * d.dt) + (R_i * d.dp) -
             m.position(t1))
                .norm(),
            1e-4);  // m
}

// J against central differences of a full re-integration at shifted biases
TEST(ImuPreintegrationTest, BiasJacobianMatchesNumericalDifferences) {
  const HandheldMotion m = motion();
  const Eigen::Vector3d bg(0.01, 0.0, -0.01);
  const Eigen::Vector3d ba(0.0, 0.03, 0.02);
  for (const double span : {0.05, 0.1, 0.5}) {
    const ImuPreintegration ref = integrate(m, 0.2, 0.2 + span, bg, ba);
    Eigen::Matrix<double, 9, 6> num;
    const double h = 1e-5;
    for (int c = 0; c < 6; ++c) {
      Eigen::Matrix<double, 6, 1> e = Eigen::Matrix<double, 6, 1>::Zero();
      e[c] = h;
      const auto plus = integrate(m, 0.2, 0.2 + span, bg + e.head<3>(), ba + e.tail<3>());
      const auto neg = integrate(m, 0.2, 0.2 + span, bg - e.head<3>(), ba - e.tail<3>());
      num.col(c) = (minus(plus, ref) - minus(neg, ref)) / (2.0 * h);
    }
    // Per block, relative to the block's size
    for (Eigen::Index rb = 0; rb < 3; ++rb) {
      for (Eigen::Index cb = 0; cb < 2; ++cb) {
        const Eigen::Matrix3d a = ref.J.block<3, 3>(3 * rb, 3 * cb);
        const Eigen::Matrix3d b = num.block<3, 3>(3 * rb, 3 * cb);
        const double scale = std::max(b.norm(), 1e-12);
        if (rb == 2 && cb == 1) {
          EXPECT_LT(a.norm(), 1e-12) << "rotation does not depend on the accel bias";
          EXPECT_LT(b.norm(), 1e-9);
        } else {
          EXPECT_LT((a - b).norm() / scale, 1e-4)
              << "span " << span << " rows " << rb << " cols " << cb << "\n"
              << a << "\nvs\n"
              << b;
        }
      }
    }
  }
}

// corrected(): a bias change of a realistic size without integrating again
TEST(ImuPreintegrationTest, FirstOrderBiasCorrection) {
  const HandheldMotion m = motion();
  const ImuPreintegration lin =
      integrate(m, 0.2, 0.3, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
  const ImuPreintegration exact = integrate(m, 0.2, 0.3, m.b_g, m.b_a);
  const auto c = lin.corrected(m.b_g, m.b_a);
  // Uncorrected errors: θ ≈ |b_g| Δt = 3.7e-3 rad, v ≈ |b_a| Δt = 1.1e-2 m/s.  What is left
  // is second order: in v about ½ (|b_g| Δt)(|b_a| Δt) + ½ (|b_g| Δt)² g Δt ≈ 3e-5 m/s, 20 ×
  // below the accel noise over the interval (σ_a √Δt = 6e-4 m/s).
  EXPECT_GT((lin.dR.inverse() * exact.dR).log().norm(), 3e-3);
  EXPECT_LT((c.dR.inverse() * exact.dR).log().norm(), 1e-6);
  EXPECT_LT((c.dv - exact.dv).norm(), 5e-5);
  EXPECT_LT((c.dp - exact.dp).norm(), 2e-6);
}

// cov against the sample covariance of many noisy runs
TEST(ImuPreintegrationTest, CovarianceMatchesMonteCarlo) {
  const HandheldMotion m = motion();
  ImuPropagator::NoiseParams noise;
  noise.sigma_gyro_bias = 0.0;  // the readings of this test carry white noise only
  noise.sigma_accel_bias = 0.0;
  const ImuPreintegration clean = integrate(m, 0.2, 0.3, m.b_g, m.b_a, nullptr, noise);
  std::mt19937 rng(7);
  const int runs = 5000;
  Eigen::Matrix<double, 9, 9> S = Eigen::Matrix<double, 9, 9>::Zero();
  for (int r = 0; r < runs; ++r) {
    const Eigen::Matrix<double, 9, 1> e =
        minus(integrate(m, 0.2, 0.3, m.b_g, m.b_a, &rng, noise), clean);
    S += e * e.transpose();
  }
  S /= runs;
  // σ of a variance estimate from 5000 samples is √(2/5000) = 2 %; the trapezoid of 20
  // interpolated samples has 2.5 % less variance than continuous white noise.
  for (int i = 0; i < 9; ++i)
    EXPECT_NEAR(S(i, i) / clean.cov(i, i), 1.0, 0.10) << "diagonal " << i;
  // Whole matrix: mean NEES of the 9 deltas
  double nees = 0.0;
  std::mt19937 rng2(11);
  const Eigen::LLT<Eigen::Matrix<double, 9, 9>> llt(clean.cov);
  for (int r = 0; r < 1000; ++r) {
    const Eigen::Matrix<double, 9, 1> e =
        minus(integrate(m, 0.2, 0.3, m.b_g, m.b_a, &rng2, noise), clean);
    nees += e.dot(llt.solve(e));
  }
  EXPECT_NEAR(nees / 1000 / 9.0, 1.0, 0.15);
}

TEST(ImuPreintegrationTest, InterpolatedEndpoint) {
  const HandheldMotion m = motion();
  const auto a = m.imu(0.200);
  const auto b = m.imu(0.205);
  const auto mid = ImuPreintegrator::interpolate(a, b, 0.202);
  EXPECT_DOUBLE_EQ(mid.timestamp, 0.202);
  EXPECT_LT((mid.gyro - ((0.6 * a.gyro) + (0.4 * b.gyro))).norm(), 1e-15);
  EXPECT_LT((mid.accel - m.imu(0.202).accel).norm(), 1e-3);
}

}  // namespace
