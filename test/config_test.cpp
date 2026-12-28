// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/config.hpp"

#include "ekf_vio/logging.hpp"

#include <spdlog/sinks/ostream_sink.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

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
  // TUM-VI room uses 10 keyframes (sensor model stage 1: the only window that kept the yaw of
  // magistrale 2 within the target)
  for (const auto& [name, keyframes] :
       {std::pair<std::string, int>{"euroc.yaml", 5}, {"tumvi_room.yaml", 10}}) {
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
    const ekf_vio::StereoTracker::Params tracker = ekf_vio::loadConfig(path).tracker;
    EXPECT_TRUE(tracker.reference.enabled) << name;
    EXPECT_TRUE(tracker.guided.align_patches) << name;
    EXPECT_TRUE(tracker.grid.by_information) << name;
    EXPECT_TRUE(tracker.prior.gate) << name;
  }
  // Each data set has its own camera model
  using Model = ekf_vio::CameraModel::Type;
  const auto euroc =
      ekf_vio::loadConfig((std::filesystem::path(kConfigDir) / "euroc.yaml").string());
  EXPECT_EQ(euroc.camera.cam0.model, Model::kRadtan);
  EXPECT_EQ(euroc.camera.cam1.model, Model::kRadtan);
  const auto tumvi =
      ekf_vio::loadConfig((std::filesystem::path(kConfigDir) / "tumvi_room.yaml").string());
  EXPECT_EQ(tumvi.camera.cam0.model, Model::kEquidistant);
  EXPECT_EQ(tumvi.camera.cam1.model, Model::kEquidistant);
}

// One front end for all cameras: the tracker block of every shipped config is the same
TEST(ConfigTest, TrackerBlockIsShared) {
  const std::filesystem::path dir(kConfigDir);
  const YAML::Node euroc = YAML::LoadFile((dir / "euroc.yaml").string());
  const YAML::Node room = YAML::LoadFile((dir / "tumvi_room.yaml").string());
  EXPECT_EQ(YAML::Dump(euroc["tracker"]), YAML::Dump(room["tracker"]));
}

// tumvi_refit.yaml is tumvi_room.yaml with another right camera: a parameter changed in one of the
// two files only is an error
TEST(ConfigTest, TumviRefitDiffersInRightCameraOnly) {
  const std::filesystem::path dir(kConfigDir);
  EXPECT_EQ(logOfLoading((dir / "tumvi_refit.yaml").string()), "");
  YAML::Node room = YAML::LoadFile((dir / "tumvi_room.yaml").string());
  YAML::Node refit = YAML::LoadFile((dir / "tumvi_refit.yaml").string());
  EXPECT_NE(YAML::Dump(room["camera"]["cam1"]), YAML::Dump(refit["camera"]["cam1"]));
  for (YAML::Node* root : {&room, &refit}) {
    (*root)["camera"].remove("cam1");
    (*root)["camera"].remove("T_BS1");
  }
  EXPECT_EQ(YAML::Dump(room), YAML::Dump(refit));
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

  root["initialization"]["mode"] = "moving";
  std::ofstream(path) << root;
  EXPECT_THROW((void)ekf_vio::loadConfig(path.string()), std::invalid_argument);
  std::filesystem::remove(path);
}

// A config written for an older version: say which values no longer do anything instead of silently
// ignoring them.
TEST(ConfigTest, WarnsAboutRemovedKeys) {
  YAML::Node root = YAML::LoadFile(std::string(kConfigDir) + "/tumvi_room.yaml");
  root["estimator"]["max_clones"] = 15;
  root["tracker"]["use_lk_stereo"] = false;
  root["tracker"]["motion_prior"]["ecc"] = true;
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "ekf_vio_config_test_removed.yaml";
  std::ofstream(path) << root;

  const std::string log = logOfLoading(path.string());
  std::filesystem::remove(path);
  EXPECT_NE(log.find("max_clones is ignored"), std::string::npos) << log;
  EXPECT_NE(log.find("max_keyframes"), std::string::npos) << log;
  EXPECT_NE(log.find("tracker.use_lk_stereo is ignored"), std::string::npos) << log;
  EXPECT_NE(log.find("tracker.motion_prior.ecc is ignored"), std::string::npos) << log;
}
