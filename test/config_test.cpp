// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/config.hpp"

#include "ekf_vio/logging.hpp"

#include <spdlog/sinks/ostream_sink.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

const char* const kConfigDir = EKF_VIO_CONFIG_DIR;

// Loads a config and returns what the loader logged
std::string logOfLoading(const std::string& path) {
  std::ostringstream out;
  const auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(out);
  const auto logger = ekf_vio::get_logger();
  logger->sinks().push_back(sink);
  (void)ekf_vio::loadConfig(path);
  logger->flush();
  logger->sinks().pop_back();
  return out.str();
}

}  // namespace

TEST(ConfigTest, ShippedConfigsLoadWithoutWarning) {
  // TUM-VI room uses 10 keyframes: the only window that kept the yaw of magistrale 2 in bounds
  for (const auto& [name, keyframes] : {std::pair<std::string, int>{"euroc.yaml", 5},
                                        {"tumvi_room.yaml", 10},
                                        {"hilti_2026.yaml", 10}}) {
    const std::string path = (std::filesystem::path(kConfigDir) / name).string();
    EXPECT_EQ(logOfLoading(path), "") << name;
    const ekf_vio::SchmidtMsckf::Params est = ekf_vio::loadConfig(path).estimator;
    EXPECT_EQ(est.max_keyframes, keyframes) << name;
    EXPECT_DOUBLE_EQ(est.keyframe_min_overlap, 0.7) << name;
    EXPECT_DOUBLE_EQ(est.keyframe_min_parallax, 10.0) << name;
    EXPECT_DOUBLE_EQ(est.keyframe_max_interval, 1.0) << name;
    EXPECT_EQ(est.min_update_tracks, 5) << name;
    EXPECT_DOUBLE_EQ(est.shift_gate_min_range, name == "euroc.yaml" ? 0.0 : 5.0) << name;
    EXPECT_DOUBLE_EQ(ekf_vio::loadConfig(path).tracker.min_flow_zncc, 0.5) << name;
  }
  // Each data set has its own camera model
  using Model = ekf_vio::CameraModel::Type;
  const auto euroc =
      ekf_vio::loadConfig((std::filesystem::path(kConfigDir) / "euroc.yaml").string());
  EXPECT_EQ(euroc.camera.cameras.at(0).intrinsics.model, Model::kRadtan);
  EXPECT_EQ(euroc.camera.cameras.at(1).intrinsics.model, Model::kRadtan);
  const auto tumvi =
      ekf_vio::loadConfig((std::filesystem::path(kConfigDir) / "tumvi_room.yaml").string());
  EXPECT_EQ(tumvi.camera.cameras.at(0).intrinsics.model, Model::kEquidistant);
  EXPECT_EQ(tumvi.camera.cameras.at(1).intrinsics.model, Model::kEquidistant);
}

// Two single rolling-shutter cameras, whose lens calibration is estimated (math doc 13.4)
TEST(ConfigTest, Hilti2026) {
  const auto cfg =
      ekf_vio::loadConfig((std::filesystem::path(kConfigDir) / "hilti_2026.yaml").string());
  EXPECT_EQ(cfg.initialization.mode, ekf_vio::InitializationConfig::Mode::kHeld);
  EXPECT_EQ(cfg.camera.cameras.size(), 2U);
  for (const auto& [number, camera] : cfg.camera.cameras) {
    EXPECT_EQ(camera.intrinsics.model, ekf_vio::CameraModel::Type::kEquidistant) << number;
    EXPECT_GT(camera.readout, 0.0) << number;
  }
  using Mode = ekf_vio::SchmidtMsckf::CalibMode;
  EXPECT_EQ(cfg.estimator.calibration.intrinsics, Mode::kEstimate);
  EXPECT_EQ(cfg.estimator.calibration.distortion, Mode::kEstimate);
  EXPECT_EQ(cfg.estimator.map.max_points, 0);
  EXPECT_DOUBLE_EQ(cfg.estimator.map.sigma_pixel, 6.0);
  EXPECT_DOUBLE_EQ(cfg.map_search.max_theta, 1.7);
}

// One front end for all cameras: the tracker block of every shipped config is the same
TEST(ConfigTest, TrackerBlockIsShared) {
  const std::filesystem::path dir(kConfigDir);
  const YAML::Node euroc = YAML::LoadFile((dir / "euroc.yaml").string());
  const YAML::Node room = YAML::LoadFile((dir / "tumvi_room.yaml").string());
  EXPECT_EQ(YAML::Dump(euroc["tracker"]), YAML::Dump(room["tracker"]));
}

// The shipped configs start from ground truth; `initialization.mode: static` selects the rest
// window and an unknown mode is an error.
TEST(ConfigTest, InitializationMode) {
  using Mode = ekf_vio::InitializationConfig::Mode;
  const std::string euroc = std::string(kConfigDir) + "/euroc.yaml";
  EXPECT_EQ(ekf_vio::loadConfig(euroc).initialization.mode, Mode::kGroundTruth);
  // The shipped TUM-VI config has the block and keeps the ground-truth start
  EXPECT_EQ(ekf_vio::loadConfig(std::string(kConfigDir) + "/tumvi_room.yaml").initialization.mode,
            Mode::kGroundTruth);

  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "ekf_vio_config_test_init.yaml";
  YAML::Node root = YAML::LoadFile(euroc);
  root["initialization"]["mode"] = "static";
  root["initialization"]["static"]["window"] = 1.5;
  root["initialization"]["static"]["accel_bias_sigma"] = 0.2;
  std::ofstream(path) << root;
  const ekf_vio::Config cfg = ekf_vio::loadConfig(path.string());
  EXPECT_EQ(cfg.initialization.mode, Mode::kStatic);
  const auto& p = cfg.initialization.at_rest;
  EXPECT_DOUBLE_EQ(p.window, 1.5);
  EXPECT_DOUBLE_EQ(p.accel_bias_sigma, 0.2);
  EXPECT_DOUBLE_EQ(p.max_feature_motion, 1.0);
  EXPECT_DOUBLE_EQ(p.sigma_accel, cfg.estimator.imu.sigma_accel);
  EXPECT_DOUBLE_EQ(p.yaw_var, cfg.initial_covariance.orientation);

  root["initialization"]["mode"] = "dynamic";
  root["initialization"]["dynamic"].remove("gyro_bias_sigma");  // unset: initial_covariance
  root["initialization"]["dynamic"].remove("accel_bias_sigma");
  root["initialization"]["dynamic"]["window"] = 3.0;
  root["initialization"]["dynamic"]["pixel_sigma_scale"] = 4.0;
  std::ofstream(path) << root;
  const ekf_vio::Config dyn = ekf_vio::loadConfig(path.string());
  EXPECT_EQ(dyn.initialization.mode, Mode::kDynamic);
  const auto& d = dyn.initialization.in_motion;
  EXPECT_DOUBLE_EQ(d.window, 3.0);
  EXPECT_DOUBLE_EQ(d.pixel_sigma_scale, 4.0);
  EXPECT_EQ(d.retry_every, 4);
  EXPECT_DOUBLE_EQ(d.noise.gravity, dyn.estimator.imu.gravity);
  EXPECT_DOUBLE_EQ(d.joint.accel_bias_sigma, std::sqrt(dyn.initial_covariance.accel_bias));
  EXPECT_NEAR(d.joint.max_tilt_sigma, 1.5 * M_PI / 180.0, 1e-12);

  // Bias priors of the start in motion: its own when given, else those of initial_covariance
  EXPECT_DOUBLE_EQ(d.joint.gyro_bias_sigma, std::sqrt(dyn.initial_covariance.gyro_bias));
  root["initialization"]["mode"] = "auto";
  root["initialization"]["dynamic"]["gyro_bias_sigma"] = 0.1;
  root["initialization"]["dynamic"]["accel_bias_sigma"] = 0.2;
  std::ofstream(path) << root;
  const ekf_vio::Config both = ekf_vio::loadConfig(path.string());
  EXPECT_EQ(both.initialization.mode, Mode::kAuto);
  const auto& b = both.initialization.in_motion;
  EXPECT_DOUBLE_EQ(b.joint.gyro_bias_sigma, 0.1);
  EXPECT_DOUBLE_EQ(b.joint.accel_bias_sigma, 0.2);
  EXPECT_DOUBLE_EQ(b.solver.accel_bias_sigma, 0.2);

  root["initialization"]["mode"] = "held";
  root["initialization"]["held"]["velocity_sigma"] = 0.3;
  std::ofstream(path) << root;
  const ekf_vio::Config held = ekf_vio::loadConfig(path.string());
  EXPECT_EQ(held.initialization.mode, Mode::kHeld);
  EXPECT_DOUBLE_EQ(held.initialization.held.velocity_sigma, 0.3);
  EXPECT_DOUBLE_EQ(held.initialization.held.common.gravity, held.estimator.imu.gravity);
  EXPECT_DOUBLE_EQ(held.initialization.held.gyro_bias_sigma,
                   std::sqrt(held.initial_covariance.gyro_bias));

  root["initialization"]["mode"] = "moving";
  std::ofstream(path) << root;
  EXPECT_THROW((void)ekf_vio::loadConfig(path.string()), std::invalid_argument);
  std::filesystem::remove(path);
}

// A removed parameter or a typo: say that the value does nothing instead of silently ignoring it
TEST(ConfigTest, WarnsAboutUnknownKeys) {
  YAML::Node root = YAML::LoadFile(std::string(kConfigDir) + "/tumvi_room.yaml");
  root["estimator"]["max_clones"] = 15;
  root["tracker"]["motion_prior"]["gate_pxx"] = 2.0;
  root["trakcer"]["max_features"] = 10;
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "ekf_vio_config_test_unknown.yaml";
  std::ofstream(path) << root;

  const std::string log = logOfLoading(path.string());
  std::filesystem::remove(path);
  for (const char* key : {"estimator.max_clones", "tracker.motion_prior.gate_pxx", "trakcer"}) {
    EXPECT_NE(log.find(std::string("unknown key ") + key + " is ignored"), std::string::npos)
        << log;
  }
  EXPECT_EQ(std::ranges::count(log, '\n'), 3) << log;
}

// `camera.units` picks single cameras and stereo pairs; without it cam0 and cam1 are a pair
TEST(ConfigTest, CameraUnits) {
  YAML::Node root = YAML::LoadFile(std::string(kConfigDir) + "/tumvi_room.yaml");
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "ekf_vio_config_test_units.yaml";
  const auto load = [&](const std::string& units) {
    if (!units.empty()) root["camera"]["units"] = YAML::Load(units);
    std::ofstream(path) << root;
    return ekf_vio::loadConfig(path.string()).camera;
  };
  const auto pair = load("");
  EXPECT_EQ(pair.cameraNumbers(), (std::vector<int>{0, 1}));
  ASSERT_EQ(pair.rig().size(), 1);
  EXPECT_TRUE(pair.rig().unit(0).has_right);
  EXPECT_NEAR(pair.rig().unit(0).T_c1_c0.translation().norm(), 0.101, 1e-3);

  const auto singles = load("[[1], [0]]");
  EXPECT_EQ(singles.cameraNumbers(), (std::vector<int>{1, 0}));
  ASSERT_EQ(singles.rig().size(), 2);
  EXPECT_FALSE(singles.rig().unit(0).has_right);
  EXPECT_DOUBLE_EQ(singles.rig().unit(0).cam0.intrinsics()(0), pair.cameras.at(1).intrinsics.fx);
  // Camera 1 against the IMU is the same transform through the pair
  const Sophus::SE3d through_left = pair.rig().unit(0).T_c1_c0 * pair.rig().unit(0).T_c0_i;
  EXPECT_LT((singles.rig().unit(0).T_c0_i.inverse() * through_left).log().norm(), 1e-9);

  EXPECT_EQ(load("[[0]]").rig().size(), 1);
  for (const char* bad : {"[]", "[[]]", "[[0, 1, 0]]", "[[0], [0]]"})
    EXPECT_THROW((void)load(bad), std::invalid_argument) << bad;
  EXPECT_THROW((void)load("[[0], [7]]"), YAML::Exception);  // no block cam7

  root["camera"]["cam1"]["readout"] = 0.03;
  EXPECT_EQ(load("[[0], [1]]").rig().unit(0).readout, 0.0);
  EXPECT_EQ(load("[[0], [1]]").rig().unit(1).readout, 0.03);
  EXPECT_THROW((void)load("[[0, 1]]"), std::invalid_argument);
  std::filesystem::remove(path);
}

// `imu.auxiliary` lists further IMUs by the number of their folder
TEST(ConfigTest, AuxiliaryImus) {
  YAML::Node root = YAML::LoadFile(std::string(kConfigDir) + "/tumvi_room.yaml");
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "ekf_vio_config_test_auxiliary.yaml";
  const auto load = [&](const std::string& numbers) {
    root["imu"]["auxiliary"] = YAML::Load(numbers);
    std::ofstream(path) << root;
    return ekf_vio::loadConfig(path.string());
  };
  EXPECT_TRUE(load("[]").estimator.auxiliary_imus.empty());
  EXPECT_THROW((void)load("[2]"), YAML::Exception);  // no block imu2

  root["imu"]["imu2"] = YAML::Load(
      "{noise_gyro: 1.0e-3, time_offset: 0.002, sigma_p: 0.01, "
      "T_BS: [0, -1, 0, 0.1, 1, 0, 0, 0.2, 0, 0, 1, 0.3, 0, 0, 0, 1]}");
  const ekf_vio::Config cfg = load("[2]");
  EXPECT_EQ(cfg.auxiliary_imus, std::vector<int>{2});
  ASSERT_EQ(cfg.estimator.auxiliary_imus.size(), 1U);
  const auto& imu = cfg.estimator.auxiliary_imus[0];
  EXPECT_DOUBLE_EQ(imu.noise.sigma_gyro, 1.0e-3);
  EXPECT_DOUBLE_EQ(imu.noise.sigma_accel, cfg.estimator.imu.sigma_accel);  // the base IMU's
  EXPECT_DOUBLE_EQ(imu.time_offset, 0.002);
  EXPECT_DOUBLE_EQ(imu.sigma_p, 0.01);
  EXPECT_LT((imu.T_base_aux * Eigen::Vector3d::UnitX() - Eigen::Vector3d(0.1, 1.2, 0.3)).norm(),
            1e-12);
  EXPECT_THROW((void)load("[0]"), std::invalid_argument);
  EXPECT_THROW((void)load("[2, 2]"), std::invalid_argument);
  std::filesystem::remove(path);
}
