// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/imu_propagator.hpp"

#include "ekf_vio/math_utils.hpp"
#include "ekf_vio/types.hpp"

#include "sim/vio_simulator.hpp"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <vector>

namespace {

using ekf_vio::ERR_DIM;
using ekf_vio::ImuData;
using ekf_vio::ImuMat;
using ekf_vio::ImuPropagator;
using ekf_vio::ImuState;
using ekf_vio::ImuVec;

ImuPropagator::NoiseParams defaultNoise() {
  return {.sigma_gyro = 1.7e-4,
          .sigma_accel = 2.0e-3,
          .sigma_gyro_bias = 1.9e-5,
          .sigma_accel_bias = 3.0e-5,
          .sigma_gyro_scale = 1.0e-5};
}

// x ⊞ δx with the filter's convention (R ← R Exp(δθ))
ImuState boxplus(const ImuState& x, const ImuVec& dx) {
  ImuState y = x;
  y.T_wb.translation() += dx.segment<3>(0);
  y.v += dx.segment<3>(3);
  y.T_wb.so3() = x.T_wb.so3() * Sophus::SO3d::exp(dx.segment<3>(6));
  y.b_g += dx.segment<3>(9);
  y.b_a += dx.segment<3>(12);
  y.s_g += dx.segment<3>(15);
  return y;
}

// y ⊟ x  (inverse of boxplus)
ImuVec boxminus(const ImuState& y, const ImuState& x) {
  return ekf_vio::sim::errorState(x, y);
}

}  // namespace

// ==========================================================================
// Basic mechanisation
// ==========================================================================
TEST(ImuPropagatorTest, StationaryKeepsPosition) {
  ImuPropagator prop(defaultNoise());
  ImuState x;
  ImuData imu;
  imu.gyro = Eigen::Vector3d::Zero();
  imu.accel = Eigen::Vector3d(0.0, 0.0, 9.81);
  const double dt = 0.005;
  for (int i = 0; i < 2000; ++i) {
    imu.timestamp = i * dt;
    prop.propagate(x, imu, dt);
  }
  EXPECT_NEAR(x.T_wb.translation().norm(), 0.0, 1e-9);
  EXPECT_NEAR(x.v.norm(), 0.0, 1e-9);
}

TEST(ImuPropagatorTest, FreeFallUnderGravity) {
  ImuPropagator prop(defaultNoise());
  ImuState x;
  x.v = Eigen::Vector3d(1.0, 0.0, 0.0);
  ImuData imu;
  imu.gyro = Eigen::Vector3d::Zero();
  imu.accel = Eigen::Vector3d::Zero();
  const double dt = 0.005;
  for (int i = 0; i < 200; ++i) {
    imu.timestamp = i * dt;
    prop.propagate(x, imu, dt);
  }
  EXPECT_NEAR(x.T_wb.translation().x(), 1.0, 1e-9);
  EXPECT_NEAR(x.T_wb.translation().z(), -0.5 * 9.81, 1e-9);
  EXPECT_NEAR(x.v.z(), -9.81, 1e-9);
}

TEST(ImuPropagatorTest, ConstantAngularVelocity) {
  ImuPropagator prop(defaultNoise());
  ImuState x;
  const double omega_z = 10.0 * M_PI / 180.0;
  ImuData imu;
  imu.gyro = Eigen::Vector3d(0.0, 0.0, omega_z);
  imu.accel = Eigen::Vector3d(0.0, 0.0, 9.81);
  const double dt = 0.005;
  for (int i = 0; i < 200; ++i) {
    imu.timestamp = i * dt;
    prop.propagate(x, imu, dt);
  }
  const Sophus::SO3d R_expected = Sophus::SO3d::rotZ(omega_z * 1.0);
  EXPECT_NEAR((R_expected.inverse() * x.T_wb.so3()).log().norm(), 0.0, 1e-9);
}

// After a gap the stale buffered sample must not be interpolated against.
TEST(ImuPropagatorTest, StalePrevImuAfterGapFallsBackToZOH) {
  ImuPropagator prop(defaultNoise());
  ImuState x;
  ImuData spike;
  spike.timestamp = 0.0;
  spike.gyro = Eigen::Vector3d::Zero();
  spike.accel = Eigen::Vector3d(100.0, 0.0, 9.81);
  prop.propagate(x, spike, 0.005);

  x = ImuState{};
  ImuData quiet;
  quiet.timestamp = 1.0;  // span 1.0 s ≠ dt 0.005 s → buffer is stale
  quiet.gyro = Eigen::Vector3d::Zero();
  quiet.accel = Eigen::Vector3d(0.0, 0.0, 9.81);
  prop.propagate(x, quiet, 0.005);
  EXPECT_NEAR(x.v.norm(), 0.0, 1e-9);
}

// Under linear ω(t) the rotation increment is Exp(ω_mid dt), not Exp(ω_end dt).
TEST(ImuPropagatorTest, OrientationUsesMidpointGyroOnRamp) {
  ImuPropagator prop(defaultNoise());
  ImuState x;
  constexpr double dt = 0.005;
  ImuData start;
  start.timestamp = 0.0;
  start.gyro = Eigen::Vector3d::Zero();
  start.accel = Eigen::Vector3d(0.0, 0.0, 9.81);
  prop.propagate(x, start, dt);

  x = ImuState{};
  ImuData end = start;
  end.timestamp = dt;
  end.gyro = Eigen::Vector3d(0.0, 0.0, 2.0);
  prop.propagate(x, end, dt);
  const Eigen::Matrix3d R = x.T_wb.rotationMatrix();
  EXPECT_NEAR(std::atan2(R(1, 0), R(0, 0)), 0.5 * 2.0 * dt, 1e-12);
}

// Explicit reset() also forces zero-order hold on the next step.
TEST(ImuPropagatorTest, ResetForgetsBufferedSample) {
  ImuPropagator prop(defaultNoise());
  ImuState x;
  ImuData spike;
  spike.timestamp = 0.0;
  spike.gyro = Eigen::Vector3d::Zero();
  spike.accel = Eigen::Vector3d(100.0, 0.0, 9.81);
  prop.propagate(x, spike, 0.005);
  prop.reset();

  x = ImuState{};
  ImuData quiet = spike;
  quiet.timestamp = 0.005;  // brackets dt exactly, but the buffer was reset
  quiet.accel = Eigen::Vector3d(0.0, 0.0, 9.81);
  prop.propagate(x, quiet, 0.005);
  EXPECT_NEAR(x.v.norm(), 0.0, 1e-9);
}

// ==========================================================================
// Φ is the Jacobian of the propagated error with respect to the initial
// error:  (x(t; x̂₀ ⊞ δx₀)) ⊟ x(t; x̂₀) ≈ Φ(t,0) δx₀.
// Checked column by column by central finite differences over 1 s of a
// realistic simulated IMU stream (Φ(t,0) = Φ_n ⋯ Φ_1).
// ==========================================================================
TEST(ImuPropagatorTest, TransitionMatchesFiniteDifference) {
  const ekf_vio::sim::SimConfig cfg;
  ekf_vio::sim::VioSimulator sim(cfg, ekf_vio::sim::defaultCamera(), 7U);
  const double dt = sim.imuDt();
  const int steps = 200;
  std::vector<ImuData> stream;
  stream.reserve(steps + 1);
  for (int k = 0; k <= steps; ++k)
    stream.push_back(sim.imu(k * dt));

  ImuState x0 = sim.truth(0.0);
  x0.s_g = Eigen::Vector3d(0.02, -0.03, 0.01);  // large, so a wrong factor shows

  auto run = [&](const ImuState& start, ImuMat* Phi_total) {
    ImuPropagator prop(defaultNoise());
    ImuState x = start;
    // Prime the buffer so every step interpolates (matches the production path)
    ImuState scratch = start;
    prop.propagate(scratch, stream[0], dt);
    if (Phi_total != nullptr) Phi_total->setIdentity();
    for (int k = 1; k <= steps; ++k) {
      const auto tr = prop.propagate(x, stream[static_cast<std::size_t>(k)], dt);
      if (Phi_total != nullptr) *Phi_total = tr.Phi * *Phi_total;
    }
    return x;
  };

  ImuMat Phi;
  const ImuState x_nom = run(x0, &Phi);

  ImuMat Phi_fd;
  constexpr double eps = 1e-6;
  for (int j = 0; j < ERR_DIM; ++j) {
    ImuVec d = ImuVec::Zero();
    d(j) = eps;
    const ImuState xp = run(boxplus(x0, d), nullptr);
    const ImuState xm = run(boxplus(x0, -d), nullptr);
    Phi_fd.col(j) = (boxminus(xp, x_nom) - boxminus(xm, x_nom)) / (2.0 * eps);
  }

  // Φ is the transition of the continuous linearised dynamics; the nominal
  // path is a discrete RK4/Exp scheme.  They agree to O(dt²) per unit time.
  const double err = (Phi - Phi_fd).cwiseAbs().maxCoeff();
  RecordProperty("max_abs_err", std::to_string(err));
  EXPECT_LT(err, 1e-4) << "max |Φ − Φ_fd| = " << err << "\nΦ:\n" << Phi << "\nΦ_fd:\n" << Phi_fd;
}

// ==========================================================================
// IMU intrinsics (stage 4): with a full gyro matrix and a lower-triangular
// accelerometer matrix, the 18 columns of Φ and the 12 columns of Γ match
// finite differences of the nominal path over 1 s.  Large entries, so that a
// missing (I + D) factor shows.
// ==========================================================================
TEST(ImuPropagatorTest, IntrinsicsTransitionMatchesFiniteDifference) {
  const ekf_vio::sim::SimConfig cfg;
  ekf_vio::sim::VioSimulator sim(cfg, ekf_vio::sim::defaultCamera(), 11U);
  const double dt = sim.imuDt();
  const int steps = 200;
  std::vector<ImuData> stream;
  stream.reserve(steps + 1);
  for (int k = 0; k <= steps; ++k) {
    stream.push_back(sim.imu(k * dt));
    // A cooling IMU, so the temperature columns are not zero: ΔT reaches −3 K in 1 s
    stream.back().temperature = 35.0 - (3.0 * k * dt) + (0.5 * std::sin(7.0 * k * dt));
  }

  ImuState x0 = sim.truth(0.0);
  x0.s_g = Eigen::Vector3d(0.02, -0.03, 0.01);
  x0.m_g << 0.01, -0.02, 0.015, 0.005, -0.01, 0.02;
  x0.d_a << 0.02, -0.01, -0.03, 0.015, 0.01, 0.025;
  x0.k_a << 0.02, -0.01, 0.015;

  using Gamma = ekf_vio::ImuGamma;
  auto run = [&](const ImuState& start, ImuMat* Phi_total, Gamma* Gamma_total) {
    ImuPropagator prop(defaultNoise());
    ImuState x = start;
    ImuState scratch = start;
    prop.propagate(scratch, stream[0], dt);
    if (Phi_total != nullptr) {
      Phi_total->setIdentity();
      Gamma_total->setZero();
    }
    for (int k = 1; k <= steps; ++k) {
      // b_lin, s_lin at the start values: the columns of the perturbed runs are not used
      const auto tr = prop.propagate(x, stream[static_cast<std::size_t>(k)], dt);
      if (Phi_total != nullptr) {
        *Gamma_total = (tr.Phi * *Gamma_total + tr.Gamma).eval();
        *Phi_total = (tr.Phi * *Phi_total).eval();
      }
    }
    return x;
  };

  ImuMat Phi;
  Gamma G;
  const ImuState x_nom = run(x0, &Phi, &G);

  constexpr double eps = 1e-6;
  ImuMat Phi_fd;
  for (int j = 0; j < ERR_DIM; ++j) {
    ImuVec d = ImuVec::Zero();
    d(j) = eps;
    const ImuState xp = run(boxplus(x0, d), nullptr, nullptr);
    const ImuState xm = run(boxplus(x0, -d), nullptr, nullptr);
    Phi_fd.col(j) = (boxminus(xp, x_nom) - boxminus(xm, x_nom)) / (2.0 * eps);
  }
  Gamma G_fd;
  for (int j = 0; j < ekf_vio::IMU_INTRINSICS_DIM; ++j) {
    ImuState xp = x0;
    ImuState xm = x0;
    if (j < 6) {
      xp.m_g(j) += eps;
      xm.m_g(j) -= eps;
    } else if (j < 12) {
      xp.d_a(j - 6) += eps;
      xm.d_a(j - 6) -= eps;
    } else {
      xp.k_a(j - 12) += eps;
      xm.k_a(j - 12) -= eps;
    }
    G_fd.col(j) =
        (boxminus(run(xp, nullptr, nullptr), x_nom) - boxminus(run(xm, nullptr, nullptr), x_nom)) /
        (2.0 * eps);
  }
  const double err_phi = (Phi - Phi_fd).cwiseAbs().maxCoeff();
  const double err_gamma = (G - G_fd).cwiseAbs().maxCoeff();
  RecordProperty("max_abs_err_phi", std::to_string(err_phi));
  RecordProperty("max_abs_err_gamma", std::to_string(err_gamma));
  EXPECT_LT(err_phi, 1e-4) << "Φ:\n" << Phi << "\nΦ_fd:\n" << Phi_fd;
  EXPECT_LT(err_gamma, 1e-4) << "Γ:\n" << G << "\nΓ_fd:\n" << G_fd;
  // The columns are not trivially zero
  EXPECT_GT(G.cwiseAbs().maxCoeff(), 1e-2);
}

// Gravity magnitude from the parameters: free fall at 9.8077
TEST(ImuPropagatorTest, GravityMagnitudeFromParameters) {
  ImuPropagator::NoiseParams n = defaultNoise();
  n.gravity = 9.8077;
  ImuPropagator prop(n);
  ImuState x;
  ImuData imu{.timestamp = 0.0, .gyro = Eigen::Vector3d::Zero(), .accel = Eigen::Vector3d::Zero()};
  for (int k = 1; k <= 200; ++k) {
    imu.timestamp = k * 0.005;
    prop.propagate(x, imu, 0.005);
  }
  EXPECT_NEAR(x.v.z(), -9.8077, 1e-9);
  EXPECT_NEAR(x.T_wb.translation().z(), -0.5 * 9.8077, 1e-9);
}

// ==========================================================================
// Q_d is a valid covariance: symmetric and positive semi-definite, and for a
// tiny step Q_d ≈ GQGᵀ dt.
// ==========================================================================
TEST(ImuPropagatorTest, ProcessNoiseIsSymmetricPsdAndFirstOrderCorrect) {
  ImuPropagator prop(defaultNoise());
  ImuState x;
  x.T_wb.so3() = Sophus::SO3d::exp(Eigen::Vector3d(0.3, -0.2, 1.0));
  ImuData imu;
  imu.timestamp = 0.0;
  imu.gyro = Eigen::Vector3d(0.1, 0.4, -0.3);
  imu.accel = Eigen::Vector3d(0.5, -0.2, 9.7);
  constexpr double dt = 1e-4;
  const auto tr = prop.propagate(x, imu, dt);
  EXPECT_LT((tr.Q_d - tr.Q_d.transpose()).cwiseAbs().maxCoeff(), 1e-20);
  const Eigen::SelfAdjointEigenSolver<ImuMat> es(tr.Q_d);
  EXPECT_GE(es.eigenvalues().minCoeff(), -1e-20);
  const ImuMat first_order = prop.gqgt() * dt;
  EXPECT_LT((tr.Q_d - first_order).cwiseAbs().maxCoeff(), 1e-3 * first_order.cwiseAbs().maxCoeff());
  // Too small for the check above: the random walk of the gyro scale
  for (int i = 15; i < ERR_DIM; ++i)
    EXPECT_NEAR(tr.Q_d(i, i), 1.0e-5 * 1.0e-5 * dt, 1e-3 * 1.0e-10 * dt);
}

// ==========================================================================
// IMU-only consistency: with no updates, the propagated covariance must
// describe the actual error.  50 Monte Carlo runs × 2 s on the simulator;
// the initial error is drawn from P₀.  ANEES of the full 18-dim error at the
// end must lie in the two-sided 99% band of χ²(50·18)/50 = [15.9, 20.3].
// ==========================================================================
TEST(ImuPropagatorTest, ImuOnlyPropagationIsConsistent) {
  constexpr int runs = 50;
  constexpr double duration = 2.0;
  ImuMat P0 = ImuMat::Zero();
  P0.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 1e-4;
  P0.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-4;
  P0.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * 1e-5;
  P0.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * 1e-6;
  P0.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * 1e-4;
  P0.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * 2.5e-5;
  const Eigen::LLT<ImuMat> L0(P0);

  double nees_sum = 0.0;
  for (int r = 0; r < runs; ++r) {
    const ekf_vio::sim::SimConfig cfg;
    ekf_vio::sim::VioSimulator sim(cfg, ekf_vio::sim::defaultCamera(),
                                   1000U + static_cast<unsigned>(r));
    std::mt19937 rng(77U + static_cast<unsigned>(r));
    std::normal_distribution<double> n(0.0, 1.0);
    ImuVec z;
    for (int i = 0; i < ERR_DIM; ++i)
      z(i) = n(rng);

    // Estimate = truth ⊟ e₀ with e₀ ~ N(0, P₀), i.e. truth = est ⊞ e₀
    const ImuState truth0 = sim.truth(0.0);
    const ImuState est0 = boxplus(truth0, -(L0.matrixL() * z));

    ImuPropagator prop(defaultNoise());
    ImuState x = est0;
    ImuMat P = P0;
    const double dt = sim.imuDt();
    const int steps = static_cast<int>(duration / dt);
    (void)sim.imu(0.0);  // sample at t=0 advances the biases like the others
    for (int k = 1; k <= steps; ++k) {
      const auto tr = prop.propagate(x, sim.imu(k * dt), dt);
      P = tr.Phi * P * tr.Phi.transpose() + tr.Q_d;
    }
    const ImuState truth = sim.truth(steps * dt);
    nees_sum += ekf_vio::sim::nees(ekf_vio::sim::errorState(x, truth), P, 0, ERR_DIM);
  }
  const double anees = nees_sum / runs;
  RecordProperty("anees", std::to_string(anees));
  EXPECT_GT(anees, 15.9);
  EXPECT_LT(anees, 20.3);
}

// ==========================================================================
// First-estimates Φ
// ==========================================================================
namespace {

// Columns spanning global translation and yaw about gravity at state x
Eigen::Matrix<double, ERR_DIM, 4> unobservable(const ImuState& x) {
  const Eigen::Vector3d g = Eigen::Vector3d::UnitZ();
  Eigen::Matrix<double, ERR_DIM, 4> N = Eigen::Matrix<double, ERR_DIM, 4>::Zero();
  N.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
  N.block<3, 1>(0, 3) = g.cross(x.T_wb.translation());
  N.block<3, 1>(3, 3) = g.cross(x.v);
  N.block<3, 1>(6, 3) = x.T_wb.rotationMatrix().transpose() * g;
  return N;
}

struct Step {
  ImuState x0, x1;
  ImuMat Phi;
  double dt = 0.005;
};

Step movingStep() {
  Step s;
  s.x0.T_wb = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.2, -0.1, 0.8)),
                           Eigen::Vector3d(1.0, -2.0, 1.5));
  s.x0.v = Eigen::Vector3d(0.6, -0.4, 0.2);
  ImuData imu;
  imu.timestamp = s.dt;
  imu.gyro = Eigen::Vector3d(0.3, -0.5, 0.9);
  imu.accel = Eigen::Vector3d(0.8, -0.6, 9.5);
  s.x1 = s.x0;
  ImuPropagator prop(defaultNoise());
  s.Phi = prop.propagate(s.x1, imu, s.dt).Phi;
  return s;
}

}  // namespace

TEST(ImuPropagatorTest, FirstEstimatesPhiEqualsIntegratedPhiAtTheStartState) {
  const Step s = movingStep();
  ImuMat Phi = s.Phi;
  ImuPropagator::applyFirstEstimates(Phi, s.x0, s.x1, s.dt);
  EXPECT_LT((Phi - s.Phi).cwiseAbs().maxCoeff(), 1e-8);
}

TEST(ImuPropagatorTest, FirstEstimatesPhiMapsUnobservableDirections) {
  const Step s = movingStep();
  // The estimate before the last update differs from the state the step started at
  ImuVec d = ImuVec::Zero();
  d.head<9>() << 0.03, -0.02, 0.01, 0.02, 0.04, -0.01, 0.01, -0.02, 0.03;
  const ImuState x0_first = boxplus(s.x0, d);
  ImuMat Phi = s.Phi;
  ImuPropagator::applyFirstEstimates(Phi, x0_first, s.x1, s.dt);
  EXPECT_LT((Phi * unobservable(x0_first) - unobservable(s.x1)).cwiseAbs().maxCoeff(), 1e-12);
  // The integrated Φ does not have this property
  EXPECT_GT((s.Phi * unobservable(x0_first) - unobservable(s.x1)).cwiseAbs().maxCoeff(), 1e-3);
}

// At a constant rate, gyro bias and scale cannot be told apart: the direction
// δb_g = diag((ω_meas − b) / (1 + s)) δs_g has no effect on the motion.  It depends
// on the estimates, so it is only kept over an update if the bias and scale
// columns of Φ stay at one linearisation point.
TEST(ImuPropagatorTest, FixedBiasAndScalePointKeepsTheirUnobservableDirection) {
  ImuData imu;
  imu.gyro = Eigen::Vector3d(0.3, -0.5, 0.9);
  imu.accel = Eigen::Vector3d(0.8, -0.6, 9.5);
  const Eigen::Vector3d b0(0.01, -0.02, 0.005);
  const Eigen::Vector3d s0(0.002, 0.001, -0.003);
  Eigen::Matrix<double, ERR_DIM, 3> N = Eigen::Matrix<double, ERR_DIM, 3>::Zero();
  N.block<3, 3>(9, 0) =
      (imu.gyro - b0).cwiseQuotient(Eigen::Vector3d::Ones() + s0).asDiagonal().toDenseMatrix();
  N.block<3, 3>(15, 0) = Eigen::Matrix3d::Identity();

  const auto drift = [&](bool fixed_point) {
    ImuPropagator prop(defaultNoise());
    ImuState x = movingStep().x0;
    x.b_g = b0;
    x.s_g = s0;
    constexpr double dt = 0.005;
    ImuMat Phi = ImuMat::Identity();
    for (int k = 1; k <= 200; ++k) {
      if (k == 101) {  // an update moves both estimates
        x.b_g += Eigen::Vector3d(0.004, 0.003, -0.005);
        x.s_g += Eigen::Vector3d(-0.001, 0.002, 0.002);
      }
      imu.timestamp = k * dt;
      const ImuPropagator::Transition tr = fixed_point
                                               ? prop.propagate(x, imu, dt, {.b_g = b0, .s_g = s0})
                                               : prop.propagate(x, imu, dt);
      Phi = tr.Phi * Phi;
    }
    return (Phi * N - N).cwiseAbs().maxCoeff();
  };
  EXPECT_LT(drift(true), 1e-12);
  EXPECT_GT(drift(false), 1e-3);
}

// The same for the intrinsics: at constant readings, a gyro misalignment error with the bias
// error (I + D_g) δb_g = O(ω_meas − b_g) δm_g, and an accelerometer error with
// (I + D_a) δb_a = L(a_meas − b_a − ΔT k_a) δd_a, and at a constant temperature change ΔT a
// temperature slope error with δb_a = −ΔT δk_a, leave the corrected readings unchanged.  With
// the bias and intrinsics columns of Φ and Γ at one point, [[Φ, Γ], [0, I]] keeps these 15
// directions over an update that moves biases and intrinsics; at the current estimates it
// does not.
TEST(ImuPropagatorTest, FixedPointKeepsTheIntrinsicsUnobservableDirections) {
  ImuData imu;
  imu.gyro = Eigen::Vector3d(0.3, -0.5, 0.9);
  imu.accel = Eigen::Vector3d(0.8, -0.6, 9.5);
  ImuPropagator::LinPoint lin;
  lin.b_g = Eigen::Vector3d(0.01, -0.02, 0.005);
  lin.s_g = Eigen::Vector3d(0.002, 0.001, -0.003);
  lin.m_g << 0.001, -0.002, 0.0015, 0.0005, -0.001, 0.002;
  lin.b_a = Eigen::Vector3d(0.05, -0.03, 0.02);
  lin.d_a << 0.003, -0.001, 0.002, 0.0005, 0.001, -0.002;
  lin.k_a << 0.02, -0.01, 0.015;
  constexpr double kDeltaT = -2.5;  // the first reading sets the reference, 2.5 K warmer
  imu.temperature = 31.0;
  constexpr int kAug = ERR_DIM + ekf_vio::IMU_INTRINSICS_DIM;
  Eigen::Matrix<double, kAug, ekf_vio::IMU_INTRINSICS_DIM> N =
      Eigen::Matrix<double, kAug, ekf_vio::IMU_INTRINSICS_DIM>::Zero();
  const Eigen::Matrix3d Tg =
      Eigen::Matrix3d::Identity() + ImuPropagator::gyroMatrix(lin.s_g, lin.m_g);
  const Eigen::Matrix3d Ta = Eigen::Matrix3d::Identity() + ImuPropagator::accelMatrix(lin.d_a);
  N.block<3, 6>(9, 0) = Tg.inverse() * ImuPropagator::offDiagJacobian(imu.gyro - lin.b_g);
  N.block<3, 6>(12, 6) =
      Ta.inverse() * ImuPropagator::lowerJacobian(imu.accel - lin.b_a - (kDeltaT * lin.k_a));
  N.block<3, 3>(12, 12) = -kDeltaT * Eigen::Matrix3d::Identity();
  N.bottomRows<ekf_vio::IMU_INTRINSICS_DIM>().setIdentity();

  const auto drift = [&](bool fixed_point) {
    ImuPropagator prop(defaultNoise());
    ImuState x = movingStep().x0;
    x.b_g = lin.b_g;
    x.s_g = lin.s_g;
    x.m_g = lin.m_g;
    x.b_a = lin.b_a;
    x.d_a = lin.d_a;
    x.k_a = lin.k_a;
    // Set the temperature reference, then forget the reading: every step sees ΔT = kDeltaT
    ImuData first = imu;
    first.timestamp = 0.0;
    first.temperature = imu.temperature - kDeltaT;
    ImuState scratch = x;
    prop.propagate(scratch, first, 0.005);
    prop.reset();
    constexpr double dt = 0.005;
    Eigen::Matrix<double, kAug, kAug> A = Eigen::Matrix<double, kAug, kAug>::Identity();
    for (int k = 1; k <= 200; ++k) {
      if (k == 101) {  // an update moves biases and intrinsics
        x.b_g += Eigen::Vector3d(0.004, 0.003, -0.005);
        x.m_g += Eigen::Matrix<double, 6, 1>::Constant(0.002);
        x.b_a += Eigen::Vector3d(-0.02, 0.01, 0.03);
        x.d_a += Eigen::Matrix<double, 6, 1>::Constant(-0.003);
        x.k_a += Eigen::Vector3d(0.01, 0.005, -0.008);
      }
      imu.timestamp = k * dt;
      const ImuPropagator::Transition tr =
          fixed_point ? prop.propagate(x, imu, dt, lin) : prop.propagate(x, imu, dt);
      Eigen::Matrix<double, kAug, kAug> step = Eigen::Matrix<double, kAug, kAug>::Identity();
      step.topLeftCorner<ERR_DIM, ERR_DIM>() = tr.Phi;
      step.topRightCorner<ERR_DIM, ekf_vio::IMU_INTRINSICS_DIM>() = tr.Gamma;
      A = step * A;
    }
    return (A * N - N).cwiseAbs().maxCoeff();
  };
  EXPECT_LT(drift(true), 1e-12);
  EXPECT_GT(drift(false), 1e-5);
}

// propagateMean is the nominal-state part of propagate: same state after many uneven steps,
// with biases, IMU intrinsics and the temperature slope set.
TEST(ImuPropagatorMean, MatchesTheFullPropagation) {
  std::mt19937 rng(5);
  std::normal_distribution<double> n(0.0, 1.0);
  const auto vec = [&](double s) { return Eigen::Vector3d(s * n(rng), s * n(rng), s * n(rng)); };
  ekf_vio::ImuState x;
  x.v = vec(1.0);
  x.b_g = vec(0.01);
  x.b_a = vec(0.05);
  x.s_g = vec(0.002);
  x.m_g = Eigen::Matrix<double, 6, 1>::Constant(-0.001);
  x.d_a = Eigen::Matrix<double, 6, 1>::Constant(0.001);
  x.k_a = Eigen::Vector3d(0.02, -0.01, 0.015);
  ekf_vio::ImuState y = x;
  ekf_vio::ImuPropagator full(ekf_vio::ImuPropagator::NoiseParams{});
  ekf_vio::ImuPropagator mean(ekf_vio::ImuPropagator::NoiseParams{});
  double t = 0.0;
  for (int k = 0; k < 40; ++k) {
    const double dt = 0.004 + (0.002 * (k % 3));
    t += dt;
    const ekf_vio::ImuData m{.timestamp = t,
                             .gyro = vec(1.0),
                             .accel = Eigen::Vector3d(0.0, 0.0, 9.81) + vec(2.0),
                             .temperature = 35.0 - (0.1 * k)};
    full.propagate(x, m, dt);
    mean.propagateMean(y, m, dt);
  }
  EXPECT_LT((x.T_wb.translation() - y.T_wb.translation()).norm(), 1e-12);
  EXPECT_LT((x.v - y.v).norm(), 1e-12);
  EXPECT_LT((x.T_wb.so3().inverse() * y.T_wb.so3()).log().norm(), 1e-12);
}
