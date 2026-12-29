// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/auxiliary_imu.hpp"

#include "ekf_vio/schmidt_msckf.hpp"

#include "sim/vio_simulator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ekf_vio::AuxiliaryImuBuffer;
using ekf_vio::AuxiliaryImuParams;
using ekf_vio::AuxiliaryImuState;
using ekf_vio::AuxiliaryInterval;
using ekf_vio::ImuData;
using ekf_vio::ImuMat;
using ekf_vio::ImuVec;
using L = ekf_vio::AuxiliaryLayout;
using Filter = ekf_vio::SchmidtMsckf;
namespace sim = ekf_vio::sim;

Eigen::Vector3d gravity() {
  return {0.0, 0.0, -ekf_vio::GRAVITY};
}

// Extrinsics like those of the second IMU of the Hilti 2021 rig, with a larger rotation
Sophus::SE3d mounting() {
  return {Sophus::SO3d::exp(Eigen::Vector3d(0.4, -1.1, 0.7)),
          Eigen::Vector3d(-0.028, -0.06, -0.032)};
}

struct TrueImu {
  Sophus::SE3d T_base_aux = mounting();
  double time_offset = 0.0;  // stamp + time_offset = true time
  Eigen::Vector3d b_g = Eigen::Vector3d::Zero();
  Eigen::Vector3d b_a = Eigen::Vector3d::Zero();
  Eigen::Vector3d s_g = Eigen::Vector3d::Zero();

  // Noise-free reading with this stamp
  [[nodiscard]] ImuData read(const sim::VioSimulator& s, double stamp) const {
    constexpr double h = 1e-3;
    const double t = stamp + time_offset;
    const Eigen::Vector3d l = T_base_aux.translation();
    const Sophus::SO3d Rx = T_base_aux.so3();
    // R̈ l by central differences of the analytic rotation
    const Eigen::Vector3d a_lever =
        (s.rotation(t + h) * l - 2.0 * (s.rotation(t) * l) + s.rotation(t - h) * l) / (h * h);
    const Eigen::Vector3d omega = Rx.inverse() * s.omegaBody(t);
    return {
        .timestamp = stamp,
        .gyro = omega.cwiseQuotient(Eigen::Vector3d::Ones() + s_g) + b_g,
        .accel = (s.rotation(t) * Rx).inverse() * (s.acceleration(t) + a_lever - gravity()) + b_a};
  }
};

AuxiliaryInterval intervalOf(const sim::VioSimulator& s, const TrueImu& truth,
                             const AuxiliaryImuState& state, double t0, double t1) {
  AuxiliaryImuBuffer buffer({});
  for (int k = -5; k < 60; ++k)
    buffer.add(truth.read(s, t0 + (k * 0.0025)));
  const auto out = buffer.between(t0, t1, state);
  EXPECT_TRUE(out.has_value());
  return out.value_or(AuxiliaryInterval{});
}

ekf_vio::AuxiliaryEnd endAt(const sim::VioSimulator& s, double t) {
  const ekf_vio::ImuState x = s.truth(t);
  return {.value = x, .first = x, .omega = s.omegaBody(t), .omega_past = s.omegaBody(t)};
}

sim::VioSimulator simulator() {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kRich;
  return {cfg, sim::defaultCamera(), 1U};
}

}  // namespace

// Exact readings of an IMU with bias, scale, lever arm and time offset agree with the motion of the
// base IMU when all of them are known.
TEST(AuxiliaryImuTest, ResidualIsZeroAtTheTruth) {
  const sim::VioSimulator s = simulator();
  TrueImu truth;
  truth.time_offset = 0.004;
  truth.b_g = Eigen::Vector3d(0.01, -0.02, 0.005);
  truth.b_a = Eigen::Vector3d(0.1, 0.05, -0.2);
  truth.s_g = Eigen::Vector3d(0.004, -0.003, 0.002);
  const AuxiliaryImuState state{.b_g = truth.b_g,
                                .b_a = truth.b_a,
                                .s_g = truth.s_g,
                                .T_base_aux = truth.T_base_aux,
                                .time_offset = truth.time_offset};
  const auto res = ekf_vio::auxiliaryResidual(endAt(s, 2.0), endAt(s, 2.05), state,
                                              intervalOf(s, truth, state, 2.0, 2.05), gravity());
  EXPECT_LT(res.r.head<3>().norm(), 1e-6);      // m
  EXPECT_LT(res.r.segment<3>(3).norm(), 3e-5);  // m/s
  EXPECT_LT(res.r.tail<3>().norm(), 1e-6);      // rad
}

// Every Jacobian column against central differences of the innovation
TEST(AuxiliaryImuTest, JacobiansMatchFiniteDifferences) {
  const sim::VioSimulator s = simulator();
  const TrueImu truth;
  const AuxiliaryImuState state{.T_base_aux = truth.T_base_aux};
  const ekf_vio::AuxiliaryEnd i = endAt(s, 2.0);
  const ekf_vio::AuxiliaryEnd j = endAt(s, 2.05);
  const auto innovation = [&](const Eigen::VectorXd& d) -> Eigen::VectorXd {
    ekf_vio::AuxiliaryEnd a = i;
    ekf_vio::AuxiliaryEnd b = j;
    AuxiliaryImuState x = state;
    const auto move = [](ekf_vio::ImuState& e, const Eigen::VectorXd& u) {
      e.T_wb.translation() += u.segment<3>(0);
      e.v += u.segment<3>(3);
      e.T_wb.so3() = e.T_wb.so3() * Sophus::SO3d::exp(u.segment<3>(6));
    };
    move(a.value, d.segment<9>(0));
    move(b.value, d.segment<9>(9));
    a.omega += d.segment<3>(18);
    b.omega += d.segment<3>(21);
    const auto e = d.tail<L::kDim>();
    x.b_g += e.segment<3>(L::kGyroBias);
    x.b_a += e.segment<3>(L::kAccelBias);
    x.s_g += e.segment<3>(L::kGyroScale);
    x.T_base_aux.so3() = x.T_base_aux.so3() * Sophus::SO3d::exp(e.segment<3>(L::kTheta));
    x.T_base_aux.translation() += e.segment<3>(L::kP);
    x.time_offset += e(L::kTimeOffset);
    return ekf_vio::auxiliaryResidual(a, b, x, intervalOf(s, truth, x, 2.0, 2.05), gravity()).r;
  };
  const auto res =
      ekf_vio::auxiliaryResidual(i, j, state, intervalOf(s, truth, state, 2.0, 2.05), gravity());
  Eigen::MatrixXd H(9, 24 + L::kDim);
  H << res.H_i, res.H_j, res.H_wi, res.H_wj, res.H_aux;
  constexpr double h = 1e-5;
  for (Eigen::Index c = 0; c < H.cols(); ++c) {
    const Eigen::VectorXd e = h * Eigen::VectorXd::Unit(H.cols(), c);
    // r = measured − predicted falls as the state moves towards the truth: r(x̂ + e) = r − H e
    const Eigen::VectorXd numeric = -(innovation(e) - innovation(-e)) / (2.0 * h);
    EXPECT_LT((numeric - H.col(c)).cwiseAbs().maxCoeff(), 2e-3) << "column " << c;
  }
}

TEST(AuxiliaryImuTest, BufferNeedsReadingsOverTheWholeInterval) {
  const sim::VioSimulator s = simulator();
  const TrueImu truth;
  const AuxiliaryImuState state{.T_base_aux = truth.T_base_aux};
  AuxiliaryImuBuffer buffer({});
  for (int k = 0; k <= 40; ++k)
    buffer.add(truth.read(s, 1.0 + (k * 0.0025)));
  EXPECT_TRUE(buffer.between(1.02, 1.07, state).has_value());
  EXPECT_FALSE(buffer.between(0.99, 1.04, state).has_value());
  EXPECT_FALSE(buffer.between(1.07, 1.12, state).has_value());
  buffer.add(truth.read(s, 1.3));  // after a gap
  EXPECT_FALSE(buffer.between(1.08, 1.2, state).has_value());
  buffer.dropBefore(1.08, state);
  EXPECT_FALSE(buffer.between(1.0, 1.05, state).has_value());
  EXPECT_TRUE(buffer.between(1.05, 1.09, state).has_value());
}

namespace {

struct RunResult {
  double pos_sq = 0.0;  // sums over the frames
  double ori_sq = 0.0;
  double nees_pos = 0.0;
  double nees_ori = 0.0;
  int frames = 0;
  int updates = 0;            // recorded auxiliary updates
  double worst_contract = 0;  // largest violation of H N = 0 and A N = N'
  Filter filter;
};

struct RunOptions {
  int imus = 2;
  double duration = 30.0;
  bool check_contract = false;
  double fail_from = 1e9;    // s: from here the first auxiliary IMU ...
  bool fail_silent = false;  // ... gives no readings, or else wrong ones
  bool calibration_error = false;
  // Every frame has features only outside this interval
  std::pair<double, double> blind = {1e9, 1e9};
};

// The simulator's filter run with auxiliary IMUs of the same noise as the base IMU
RunResult run(unsigned seed, const RunOptions& o) {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kRich;
  sim::VioSimulator s(cfg, sim::defaultCamera(), seed);
  std::mt19937 rng(9000U + seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  const auto noise = [&](double sigma) {
    return Eigen::Vector3d(sigma * nd(rng), sigma * nd(rng), sigma * nd(rng));
  };

  Filter::Params params;
  params.sigma_pixel = cfg.sigma_pixel;
  params.imu = {.sigma_gyro = cfg.sigma_gyro,
                .sigma_accel = cfg.sigma_accel,
                .sigma_gyro_bias = cfg.sigma_gyro_bias,
                .sigma_accel_bias = cfg.sigma_accel_bias};
  std::vector<TrueImu> truth;
  std::vector<AuxiliaryImuBuffer> buffers;
  for (int k = 0; k < o.imus; ++k) {
    AuxiliaryImuParams a;
    a.noise = params.imu;
    a.T_base_aux = {mounting().so3() * Sophus::SO3d::rotZ(k), (1.0 + k) * mounting().translation()};
    TrueImu t{.T_base_aux = a.T_base_aux, .b_g = noise(2e-3), .b_a = noise(2e-2)};
    if (o.calibration_error) {
      t.T_base_aux.so3() = t.T_base_aux.so3() * Sophus::SO3d::exp(noise(a.sigma_theta));
      t.T_base_aux.translation() += noise(a.sigma_p);
      t.time_offset = a.sigma_time_offset * nd(rng);
      t.s_g = noise(a.sigma_gyro_scale);
    }
    params.auxiliary_imus.push_back(a);
    truth.push_back(t);
    buffers.emplace_back(a.noise);
  }

  RunResult out{.filter = Filter(ekf_vio::StereoRig(s.camera()), params)};
  Filter& filter = out.filter;
  if (o.check_contract) {
    filter.setLinearizationRecorder([&out](const Filter::LinearizationStep& step) {
      if (step.block != Filter::StateBlock::kAuxiliary) return;
      const Eigen::MatrixXd N0 = Filter::unobservableDirections(step.before);
      if (step.kind == Filter::LinearizationStep::Kind::kUpdate) {
        ++out.updates;
        out.worst_contract = std::max(out.worst_contract, (step.M * N0).norm() / step.M.norm());
      } else {
        const Eigen::MatrixXd N1 = Filter::unobservableDirections(step.after);
        out.worst_contract = std::max(out.worst_contract, (step.M * N0 - N1).norm());
      }
    });
  }
  const ImuMat P0 = ImuMat::Identity() * 1e-6;
  const ImuVec e0 = 1e-3 * ImuVec::NullaryExpr([&] { return nd(rng); });
  ekf_vio::ImuState x0 = s.truth(0.0);
  x0.T_wb.translation() -= e0.segment<3>(0);
  x0.v -= e0.segment<3>(3);
  x0.T_wb.so3() = x0.T_wb.so3() * Sophus::SO3d::exp(-e0.segment<3>(6));
  x0.b_g -= e0.segment<3>(9);
  x0.b_a -= e0.segment<3>(12);
  x0.s_g -= e0.segment<3>(15);
  filter.initialize(x0, P0);

  constexpr double kAuxDt = 0.0025;  // 400 Hz
  constexpr int kAhead = 8;          // the readings run ahead of the filter
  const auto read = [&](int m) {
    for (std::size_t k = 0; k < truth.size(); ++k) {
      const double stamp = m * kAuxDt;
      ImuData d = truth[k].read(s, stamp);
      d.gyro += noise(cfg.sigma_gyro / std::sqrt(kAuxDt));
      d.accel += noise(cfg.sigma_accel / std::sqrt(kAuxDt));
      if (k == 0 && stamp > o.fail_from) {
        if (o.fail_silent) continue;
        d.gyro += Eigen::Vector3d(0.3, 0.0, 0.0);
        d.accel += Eigen::Vector3d(0.0, 5.0, 0.0);
      }
      buffers[k].add(d);
      truth[k].b_g += noise(cfg.sigma_gyro_bias * std::sqrt(kAuxDt));
      truth[k].b_a += noise(cfg.sigma_accel_bias * std::sqrt(kAuxDt));
    }
  };
  for (int m = -kAhead; m < kAhead; ++m)
    read(m);
  const double dt = s.imuDt();
  double t_last = 0.0;
  (void)s.imu(0.0);
  for (int step = 1; step <= static_cast<int>(o.duration / dt); ++step) {
    const double t = step * dt;
    filter.predict(s.imu(t), dt);
    read((2 * step) + kAhead - 2);
    read((2 * step) + kAhead - 1);
    if (step % 10 != 0) continue;
    std::vector<std::optional<AuxiliaryInterval>> intervals;
    for (std::size_t k = 0; k < buffers.size(); ++k) {
      const AuxiliaryImuState& a = filter.auxiliaryState(static_cast<int>(k));
      intervals.push_back(buffers[k].between(t_last, t, a));
      buffers[k].dropBefore(t, a);
    }
    filter.updateAuxiliary(intervals);
    t_last = t;
    const bool blind = t > o.blind.first && t < o.blind.second;
    filter.update(blind ? std::vector<ekf_vio::Feature>{} : s.stereoFeatures(t));
    const ImuVec e = sim::errorState(filter.state(), s.truth(t));
    out.pos_sq += e.segment<3>(0).squaredNorm();
    out.ori_sq += e.segment<3>(6).squaredNorm();
    out.nees_pos += sim::nees(e, filter.imuCovariance(), 0, 3);
    out.nees_ori += sim::nees(e, filter.imuCovariance(), 6, 3);
    ++out.frames;
  }
  if (o.calibration_error) {
    for (std::size_t k = 0; k < truth.size(); ++k) {
      const AuxiliaryImuState& a = filter.auxiliaryState(static_cast<int>(k));
      const Eigen::MatrixXd P = filter.auxiliaryCovariance(static_cast<int>(k));
      Eigen::Matrix<double, L::kDim, 1> e;
      e.segment<3>(L::kGyroBias) = truth[k].b_g - a.b_g;
      e.segment<3>(L::kAccelBias) = truth[k].b_a - a.b_a;
      e.segment<3>(L::kGyroScale) = truth[k].s_g - a.s_g;
      e.segment<3>(L::kTheta) = (a.T_base_aux.so3().inverse() * truth[k].T_base_aux.so3()).log();
      e.segment<3>(L::kP) = truth[k].T_base_aux.translation() - a.T_base_aux.translation();
      e(L::kTimeOffset) = truth[k].time_offset - a.time_offset;
      for (int c = 0; c < L::kDim; ++c)
        EXPECT_LT(std::abs(e(c)), 4.0 * std::sqrt(P(c, c))) << "IMU " << k << " state " << c;
      const AuxiliaryImuParams prior;
      EXPECT_LT(std::sqrt(P(L::kTheta, L::kTheta)), 0.2 * prior.sigma_theta);
      EXPECT_LT(std::sqrt(P(L::kTimeOffset, L::kTimeOffset)), 0.2 * prior.sigma_time_offset);
    }
  }
  filter.setLinearizationRecorder({});
  return out;
}

}  // namespace

// H N = 0 for the measurement, and a new interval carries N over
TEST(AuxiliaryImuFilterTest, KeepsTheFirstEstimateContract) {
  const RunResult r = run(1U, {.duration = 10.0, .check_contract = true});
  EXPECT_GT(r.updates, 300);
  EXPECT_LT(r.worst_contract, 1e-9);
  RecordProperty("worst", std::to_string(r.worst_contract * 1e12) + "e-12");
}

// Two auxiliary IMUs with unknown extrinsics, scale and time offset: the filter stays consistent
// and recovers them.
TEST(AuxiliaryImuFilterTest, IsConsistentAndCalibrates) {
  constexpr unsigned runs = 4;
  double pos = 0.0;
  double ori = 0.0;
  double nis = 0.0;
  int frames = 0;
  int accepted = 0;
  int rejected = 0;
  for (unsigned seed = 0; seed < runs; ++seed) {
    const RunResult r = run(100U + seed, {.calibration_error = true});
    pos += r.nees_pos;
    ori += r.nees_ori;
    frames += r.frames;
    for (int k = 0; k < 2; ++k) {
      accepted += r.filter.auxiliaryStats(k).accepted;
      rejected += r.filter.auxiliaryStats(k).rejected;
      nis += r.filter.auxiliaryStats(k).nis_sum;
    }
  }
  RecordProperty("anees_pos", std::to_string(pos / frames));
  RecordProperty("anees_ori", std::to_string(ori / frames));
  RecordProperty("nis_per_dof", std::to_string(nis / (9.0 * accepted)));
  RecordProperty("rejected", std::to_string(rejected));
  // 95 % band of χ²(4·3)/4
  EXPECT_GT(pos / frames, 1.10);
  EXPECT_LT(pos / frames, 5.84);
  EXPECT_GT(ori / frames, 1.10);
  EXPECT_LT(ori / frames, 5.84);
  EXPECT_GT(nis / (9.0 * accepted), 0.7);
  EXPECT_LT(nis / (9.0 * accepted), 1.1);
  EXPECT_LT(rejected, 0.1 * accepted);
}

// Without images for 5 s the position rests on the IMUs alone: more of them drift less.
TEST(AuxiliaryImuFilterTest, LowerTheErrorWhileTheCamerasAreBlind) {
  std::array<double, 2> pos{};
  std::array<double, 2> ori{};
  for (unsigned seed = 0; seed < 6; ++seed) {
    for (const std::size_t with : {0U, 1U}) {
      const RunResult r =
          run(200U + seed, {.imus = with == 0 ? 0 : 2, .duration = 20.0, .blind = {14.9, 21.0}});
      pos[with] += r.pos_sq;
      ori[with] += r.ori_sq;
    }
  }
  RecordProperty("rmse_ratio_pos", std::to_string(std::sqrt(pos[1] / pos[0])));
  RecordProperty("rmse_ratio_ori", std::to_string(std::sqrt(ori[1] / ori[0])));
  EXPECT_LT(pos[1], pos[0]);
}

// An IMU that fails during the run, with wrong readings or none, does no harm
TEST(AuxiliaryImuFilterTest, AFailedImuDoesNoHarm) {
  const RunResult good = run(300U, {});
  for (const bool silent : {false, true}) {
    const RunResult r = run(300U, {.fail_from = 10.0, .fail_silent = silent});
    const auto& stats = r.filter.auxiliaryStats(0);
    EXPECT_GT(silent ? stats.missing : stats.rejected, 380);
    EXPECT_LT(std::sqrt(r.pos_sq), 1.5 * std::sqrt(good.pos_sq));
    EXPECT_LT(r.nees_pos / r.frames, 12.8);  // 0.995 quantile of χ²(3) for one run
  }
}

TEST(AuxiliaryImuFilterTest, NeedsOneIntervalPerImu) {
  Filter filter(ekf_vio::StereoRig(sim::defaultCamera()), {});
  filter.initialize({}, ImuMat::Identity() * 1e-6);
  EXPECT_NO_THROW(filter.updateAuxiliary({}));
  const std::vector<std::optional<AuxiliaryInterval>> one(1);
  EXPECT_THROW(filter.updateAuxiliary(one), std::invalid_argument);
}
