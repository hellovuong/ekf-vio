// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

// Online calibration of the stereo rig and the camera-IMU time offset.

#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/sequencer.hpp"

#include "sim/vio_simulator.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <string>
#include <utility>
#include <vector>

namespace {

using ekf_vio::ImuMat;
using ekf_vio::SchmidtMsckf;
using ekf_vio::StereoRig;
namespace msckf = ekf_vio::msckf;
namespace sim = ekf_vio::sim;
using Mode = SchmidtMsckf::CalibMode;

StereoRig nominalRig() {
  const auto cam = sim::defaultCamera();
  return StereoRig::rectified(cam.fx, cam.fy, cam.cx, cam.cy, cam.baseline, cam.T_cam_imu, 752,
                              480);
}

SchmidtMsckf::Params estimateAll() {
  SchmidtMsckf::Params p;
  p.max_landmarks = 0;
  p.calibration.imu_extrinsics = Mode::kEstimate;
  p.calibration.stereo_extrinsics = Mode::kEstimate;
  p.calibration.time_offset = Mode::kEstimate;
  p.calibration.intrinsics = Mode::kEstimate;
  return p;
}

// Runs the filter on the simulator through the Sequencer (exposure time = stamp + t̂_d), with
// the true rig `truth` and true time offset `td`; the filter starts from `nominal`.
struct CalibRun {
  sim::VioSimulator simu;
  SchmidtMsckf filter;
  StereoRig truth;
  double td;

  CalibRun(const sim::SimConfig& cfg, const StereoRig& nominal, StereoRig truth_rig, double td_true,
           const SchmidtMsckf::Params& params, unsigned seed)
      : simu(cfg, sim::defaultCamera(), seed),
        filter(nominal, params),
        truth(std::move(truth_rig)),
        td(td_true) {
    filter.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-8);
  }

  void run(double duration) {
    const double dt = simu.imuDt();
    ekf_vio::Sequencer<std::vector<ekf_vio::Feature>> seq(
        {.time_offset = [&] { return filter.timeOffset(); },
         .predict = [&](const ekf_vio::ImuData& m, double h) { filter.predict(m, h); },
         .update = [&](std::vector<ekf_vio::Feature>&& f, double) { filter.update(f); }});
    const ekf_vio::ImuData m0 = simu.imu(0.0);
    seq.start(0.0, m0);
    const int steps = static_cast<int>(duration / dt);
    for (int k = 1; k <= steps; ++k) {
      const double t = k * dt;
      seq.pushImu(simu.imu(t));
      if (k % 10 == 0 && k > 20) seq.pushFrame(t, simu.rigFeatures(t, truth, td));
    }
    seq.finish();
  }

  // Calibration error (estimate − truth) in the filter's error-state convention, and σ
  [[nodiscard]] Eigen::VectorXd error() const {
    const StereoRig& est = filter.rig();
    Eigen::VectorXd e(msckf::kCalibDim);
    e.segment<3>(msckf::kCalibThetaCI) = (truth.T_c0_i.so3().inverse() * est.T_c0_i.so3()).log();
    e.segment<3>(msckf::kCalibPCI) = est.T_c0_i.translation() - truth.T_c0_i.translation();
    e.segment<3>(msckf::kCalibThetaS) = (truth.T_c1_c0.so3().inverse() * est.T_c1_c0.so3()).log();
    e.segment<3>(msckf::kCalibPS) = est.T_c1_c0.translation() - truth.T_c1_c0.translation();
    e(msckf::kCalibTd) = filter.timeOffset() - td;
    e.segment<8>(msckf::kCalibXi0) = est.cam0.intrinsics() - truth.cam0.intrinsics();
    e.segment<8>(msckf::kCalibXi1) = est.cam1.intrinsics() - truth.cam1.intrinsics();
    return e;
  }
  [[nodiscard]] Eigen::VectorXd sigma() const {
    return filter.calibrationCovariance().diagonal().cwiseSqrt();
  }
};

}  // namespace

// All calibration blocks fixed: no calibration states, the layout and the estimate of the
// filter without calibration.
TEST(CalibrationTest, FixedModeIsTheFilterWithoutCalibration) {
  const sim::SimConfig cfg;
  SchmidtMsckf::Params p;
  p.max_landmarks = 0;
  CalibRun a(cfg, nominalRig(), nominalRig(), 0.0, p, 5U);
  a.run(3.0);
  EXPECT_EQ(a.filter.calibrationDim(), 0);
  EXPECT_EQ(a.filter.covariance().rows(), ekf_vio::ERR_DIM + (6 * a.filter.numClones()));
}

// Estimating a block that has no error leaves the estimate close to the truth and only
// shrinks the variances (zero process noise: a variance never grows).
TEST(CalibrationTest, ExactCalibrationStaysAndVariancesOnlyShrink) {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kRich;
  CalibRun a(cfg, nominalRig(), nominalRig(), 0.0, estimateAll(), 6U);
  const Eigen::VectorXd sd0 = a.sigma();
  a.run(10.0);
  const Eigen::VectorXd e = a.error();
  const Eigen::VectorXd sd = a.sigma();
  for (int i = 0; i < msckf::kCalibDim; ++i) {
    EXPECT_LE(sd(i), sd0(i) * (1.0 + 1e-9)) << i;
    if (sd(i) > 0.0) {
      EXPECT_LT(std::abs(e(i)), 4.0 * sd(i)) << i;
    } else {
      EXPECT_EQ(e(i), 0.0) << i;  // fixed (distortion): never moves
    }
  }
}

// Recovery of injected errors under all-axis motion: lever arm 5 mm along the optical axis,
// camera-IMU rotation 0.2°, time offset 3 ms, focal length 0.3 %, left-right rotation
// 1.25e-3 rad about the baseline.  Each must end within 3σ of the truth with σ below a third of
// its prior.
TEST(CalibrationTest, RecoversInjectedCalibrationErrors) {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kRich;
  cfg.duration = 40.0;
  const StereoRig nominal = nominalRig();
  StereoRig truth = nominal;
  truth.T_c0_i.translation() += Eigen::Vector3d(0.0, 0.0, 0.005);
  truth.T_c0_i.so3() =
      truth.T_c0_i.so3() * Sophus::SO3d::exp(Eigen::Vector3d(0.002, -0.0025, 0.0015));
  truth.T_c1_c0.so3() = truth.T_c1_c0.so3() * Sophus::SO3d::exp(Eigen::Vector3d(1.25e-3, 0, 0));
  ekf_vio::CameraModel::Intrinsics xi = nominal.cam0.intrinsics();
  xi(0) *= 1.003;
  xi(1) *= 1.003;
  truth.cam0.setIntrinsics(xi);
  xi = nominal.cam1.intrinsics();
  xi(0) *= 1.003;
  xi(1) *= 1.003;
  truth.cam1.setIntrinsics(xi);
  constexpr double kTd = 0.003;

  const SchmidtMsckf::Params params = estimateAll();
  CalibRun a(cfg, nominal, truth, kTd, params, 7U);
  const Eigen::VectorXd sd0 = a.sigma();
  const Eigen::VectorXd e0 = a.error();
  a.run(cfg.duration);
  const Eigen::VectorXd e = a.error();
  const Eigen::VectorXd sd = a.sigma();

  // The injected quantities
  const std::vector<std::pair<int, const char*>> checked = {
      {msckf::kCalibPCI + 2, "p_CI z"},
      {msckf::kCalibThetaCI + 0, "theta_CI x"},
      {msckf::kCalibThetaCI + 1, "theta_CI y"},
      {msckf::kCalibThetaCI + 2, "theta_CI z"},
      {msckf::kCalibTd, "t_d"},
      {msckf::kCalibXi0 + 0, "fx0"},
      {msckf::kCalibXi0 + 1, "fy0"},
      {msckf::kCalibThetaS + 0, "theta_S x"}};
  for (const auto& [i, name] : checked) {
    RecordProperty(std::string(name) + "_err0", std::to_string(e0(i)));
    RecordProperty(std::string(name) + "_err", std::to_string(e(i)));
    RecordProperty(std::string(name) + "_sigma", std::to_string(sd(i)));
    EXPECT_LT(std::abs(e(i)), 3.0 * sd(i)) << name << " err " << e(i) << " sigma " << sd(i);
    // The lever arm along the optical axis is the weakest direction: a rotation ω moves the
    // camera by ω × l, and for l along the optical axis that motion is mostly along the viewing
    // rays (depth change), which projects to sub-pixel parallax.  Its σ falls slowly with the run
    // length (1.78, 1.43, 1.12 mm after 40, 80, 160 s, the error staying within 1σ), so this
    // test asks for σ below 2/3 of its prior; every other injected quantity for a third.
    const double shrink = (i == msckf::kCalibPCI + 2) ? 1.5 : 3.0;
    EXPECT_LT(sd(i), sd0(i) / shrink) << name;
  }
  // Every estimated state is within 3σ
  for (int i = 0; i < msckf::kCalibDim; ++i) {
    if (sd(i) > 0.0) {
      EXPECT_LT(std::abs(e(i)), 3.0 * sd(i)) << i;
    }
  }
}

// No false information: with every rotation about one axis (world z = body z) the camera-IMU
// translation along that axis is not observable, so its variance must keep (almost) its prior.
TEST(CalibrationTest, YawOnlyMotionLeavesLeverArmAlongTheAxisUnobserved) {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kYawOnly;
  const StereoRig nominal = nominalRig();
  CalibRun a(cfg, nominal, nominal, 0.0, estimateAll(), 8U);
  // p_CI is in the camera frame; the body z axis there is R_CI e_z
  const Eigen::Vector3d d = nominal.T_c0_i.so3() * Eigen::Vector3d::UnitZ();
  const auto var_along = [&] {
    const Eigen::Matrix3d P =
        a.filter.calibrationCovariance().block<3, 3>(msckf::kCalibPCI, msckf::kCalibPCI);
    return d.dot(P * d);
  };
  const double v0 = var_along();
  a.run(30.0);
  const double v1 = var_along();
  RecordProperty("ratio", std::to_string(v1 / v0));
  EXPECT_GT(v1, 0.9 * v0);
  // The lateral lever arm is observable from the yaw rotation
  const Eigen::Vector3d x = nominal.T_c0_i.so3() * Eigen::Vector3d::UnitX();
  const Eigen::Matrix3d P =
      a.filter.calibrationCovariance().block<3, 3>(msckf::kCalibPCI, msckf::kCalibPCI);
  EXPECT_LT(x.dot(P * x), 0.5 * v0);
}

// No false information: at constant linear velocity and no rotation the time offset is not
// observable: the camera poses at stamp + t_d + δ are the poses at stamp + t_d shifted by v δ,
// a common translation, which an MSCKF without landmarks in the state cannot see.  (With a
// yaw rate ω the shift would also rotate the body-frame direction of travel by ω δ, which
// makes t_d observable unless v ∥ ω ∥ gravity; so the simulator's constant-velocity motion
// has no rotation.)  The variance must keep (almost) its prior.
TEST(CalibrationTest, ConstantVelocityLeavesTimeOffsetUnobserved) {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kConstantVelocity;
  const StereoRig nominal = nominalRig();
  const SchmidtMsckf::Params p = estimateAll();
  CalibRun a(cfg, nominal, nominal, 0.0, p, 9U);
  const double v0 = a.filter.calibrationCovariance()(msckf::kCalibTd, msckf::kCalibTd);
  a.run(20.0);
  const double v1 = a.filter.calibrationCovariance()(msckf::kCalibTd, msckf::kCalibTd);
  RecordProperty("ratio", std::to_string(v1 / v0));
  EXPECT_GT(v1, 0.9 * v0);
}

// Consider mode: the block's uncertainty is used, its mean never changes.
TEST(CalibrationTest, ConsiderModeNeverMovesTheMean) {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kRich;
  const StereoRig nominal = nominalRig();
  StereoRig truth = nominal;
  truth.T_c0_i.translation() += Eigen::Vector3d(0.0, 0.0, 0.005);
  SchmidtMsckf::Params p = estimateAll();
  p.calibration.imu_extrinsics = Mode::kConsider;
  CalibRun a(cfg, nominal, truth, 0.0, p, 10U);
  a.run(5.0);
  EXPECT_TRUE(a.filter.rig().T_c0_i.translation().isApprox(nominal.T_c0_i.translation(), 0.0));
  EXPECT_TRUE(a.filter.rig().T_c0_i.so3().unit_quaternion().isApprox(
      nominal.T_c0_i.so3().unit_quaternion(), 0.0));
  // The estimated blocks did move
  EXPECT_NE(a.filter.timeOffset(), 0.0);
}

// IMU intrinsics: injected off-diagonal gyro entries of 3e-3 and accelerometer
// entries of 5e-3 are recovered under all-axis motion, within 3σ, with σ below half the prior.
TEST(CalibrationTest, RecoversInjectedImuIntrinsics) {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kRich;
  cfg.duration = 60.0;
  cfg.gyro_misalign << 3e-3, -3e-3, 3e-3, 3e-3, -3e-3, 3e-3;
  cfg.accel_matrix << 5e-3, -5e-3, 5e-3, 5e-3, -5e-3, -5e-3;
  SchmidtMsckf::Params p;
  p.max_landmarks = 0;
  p.calibration.imu_intrinsics = Mode::kEstimate;
  // The filter starts from the truth's pose but with zero intrinsics
  CalibRun a(cfg, nominalRig(), nominalRig(), 0.0, p, 12U);
  {
    ekf_vio::ImuState x0 = a.simu.truth(0.0);
    x0.m_g.setZero();
    x0.d_a.setZero();
    a.filter.initialize(x0, ImuMat::Identity() * 1e-8);
  }
  EXPECT_EQ(a.filter.imuIntrinsicsDim(), ekf_vio::IMU_INTRINSICS_DIM);
  EXPECT_EQ(a.filter.calibrationDim(), 0);
  const Eigen::VectorXd sd0 = a.filter.imuIntrinsicsCovariance().diagonal().cwiseSqrt();
  a.run(cfg.duration);
  constexpr int kMatrixDim = 12;  // m_g, d_a; the temperature slope k_a follows
  Eigen::VectorXd truth(kMatrixDim);
  truth << cfg.gyro_misalign, cfg.accel_matrix;
  Eigen::VectorXd est(kMatrixDim);
  est << a.filter.state().m_g, a.filter.state().d_a;
  const Eigen::VectorXd sd = a.filter.imuIntrinsicsCovariance().diagonal().cwiseSqrt();
  // Without a temperature the slope has zero Jacobian columns: no information, no change
  for (int i = kMatrixDim; i < ekf_vio::IMU_INTRINSICS_DIM; ++i) {
    EXPECT_EQ(sd(i), sd0(i)) << i;
    EXPECT_EQ(a.filter.state().k_a(i - kMatrixDim), 0.0) << i;
  }
  for (int i = 0; i < kMatrixDim; ++i) {
    RecordProperty("err" + std::to_string(i), std::to_string(est(i) - truth(i)));
    RecordProperty("sigma" + std::to_string(i), std::to_string(sd(i)));
    EXPECT_LT(std::abs(est(i) - truth(i)), 3.0 * sd(i)) << i << " est " << est(i);
    EXPECT_LT(sd(i), sd0(i) / 2.0) << i;
  }
}

// An accelerometer whose bias follows its temperature.  The IMU cools by 4 K over the
// run (TUM-VI magistrale 4 cools 4.4 K), with slopes of 0.02, −0.03 and 0.05 m/s²/K (TUM-VI
// measured +0.020 in x; 0.05 is 1.7σ of the prior).  The filter starts from k_a = 0 and must
// recover it within 3σ, with σ below half the prior.  The bias random walk runs as usual, so
// the slope competes with it.
TEST(CalibrationTest, RecoversAccelTemperatureSlope) {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kRich;
  cfg.duration = 60.0;
  cfg.temperature_start = 34.0;
  cfg.temperature_rate = -4.0 / 60.0;
  cfg.accel_temp_slope << 0.02, -0.03, 0.05;
  SchmidtMsckf::Params p;
  p.max_landmarks = 0;
  p.calibration.imu_intrinsics = Mode::kEstimate;
  CalibRun a(cfg, nominalRig(), nominalRig(), 0.0, p, 21U);
  {
    ekf_vio::ImuState x0 = a.simu.truth(0.0);
    x0.k_a.setZero();
    a.filter.initialize(x0, ImuMat::Identity() * 1e-8);
  }
  const Eigen::VectorXd sd0 = a.filter.imuIntrinsicsCovariance().diagonal().cwiseSqrt();
  a.run(cfg.duration);
  const Eigen::Vector3d est = a.filter.state().k_a;
  const Eigen::VectorXd sd = a.filter.imuIntrinsicsCovariance().diagonal().cwiseSqrt();
  for (int i = 0; i < 3; ++i) {
    const double s = sd(12 + i);
    RecordProperty("err" + std::to_string(i), std::to_string(est(i) - cfg.accel_temp_slope(i)));
    RecordProperty("sigma" + std::to_string(i), std::to_string(s));
    EXPECT_LT(std::abs(est(i) - cfg.accel_temp_slope(i)), 3.0 * s) << i << " est " << est(i);
    EXPECT_LT(s, sd0(12 + i) / 2.0) << i;
  }
}

// No false information: with no rotation, the off-diagonal gyro entries see a zero rate and
// cannot be observed (O(u_g) = 0 up to the bias); their variance must keep its prior.
TEST(CalibrationTest, NoRotationLeavesGyroMisalignmentUnobserved) {
  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kConstantVelocity;
  SchmidtMsckf::Params p;
  p.max_landmarks = 0;
  p.calibration.imu_intrinsics = Mode::kEstimate;
  CalibRun a(cfg, nominalRig(), nominalRig(), 0.0, p, 13U);
  const Eigen::VectorXd v0 = a.filter.imuIntrinsicsCovariance().diagonal();
  a.run(20.0);
  const Eigen::VectorXd v1 = a.filter.imuIntrinsicsCovariance().diagonal();
  for (int i = 0; i < 6; ++i) {
    RecordProperty("ratio" + std::to_string(i), std::to_string(v1(i) / v0(i)));
    EXPECT_GT(v1(i), 0.9 * v0(i)) << i;
  }
}

// A wrong extrinsic rotation of the second camera moves the states of that camera, and the first
// camera's stay at their prior mean within their uncertainty.
TEST(CalibrationTest, RecoversTheExtrinsicsOfTheSecondUnit) {
  const ekf_vio::CameraRig all = sim::multiCameraRig(false);
  const ekf_vio::CameraRig nominal({all.unit(0), all.unit(2)});
  ekf_vio::CameraRig truth = nominal;
  const Eigen::Vector3d injected(3.0e-3, -2.5e-3, 3.5e-3);
  truth.units[1].T_c0_i.so3() = truth.units[1].T_c0_i.so3() * Sophus::SO3d::exp(injected);

  sim::SimConfig cfg;
  cfg.motion = sim::Motion::kRich;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 12U);
  SchmidtMsckf::Params params;
  params.max_landmarks = 0;
  params.calibration.imu_extrinsics = Mode::kEstimate;
  SchmidtMsckf filter(nominal, params);
  filter.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-8);
  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  for (int k = 1; k <= 3000; ++k) {
    filter.predict(simu.imu(k * dt), dt);
    if (k % 10 == 0) filter.update(simu.rigFeatures(k * dt, truth, 0.0));
  }
  const auto& layout = filter.calibrationLayout();
  ASSERT_EQ(filter.calibrationDim(), 29);
  const Eigen::VectorXd offset = filter.calibrationOffset();
  const Eigen::VectorXd sigma = filter.calibrationCovariance().diagonal().cwiseSqrt();
  for (int i = 0; i < 3; ++i) {
    const int first = layout.units[0].theta_ci + i;
    const int second = layout.units[1].theta_ci + i;
    EXPECT_LT(std::abs(offset(first)), 3.0 * sigma(first)) << i;
    EXPECT_LT(std::abs(offset(second) - injected(i)), 3.0 * sigma(second)) << i;
    EXPECT_LT(sigma(second), params.calibration.sigma_theta_ci / 5.0) << i;
  }
}
