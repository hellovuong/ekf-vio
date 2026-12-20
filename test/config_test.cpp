// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/config.hpp"

#include "ekf_vio/logging.hpp"

#include <spdlog/sinks/ostream_sink.h>

#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <sstream>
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
    const ekf_vio::EstimatorConfig est = ekf_vio::loadConfig(path).estimator;
    EXPECT_EQ(est.max_keyframes, keyframes) << name;
    EXPECT_DOUBLE_EQ(est.keyframe_min_overlap, 0.7) << name;
    EXPECT_DOUBLE_EQ(est.keyframe_min_parallax, 10.0) << name;
    EXPECT_DOUBLE_EQ(est.keyframe_max_interval, 1.0) << name;
  }
  // TUM-VI runs on the raw fisheye images
  const auto tumvi =
      ekf_vio::loadConfig((std::filesystem::path(kConfigDir) / "tumvi_room.yaml").string());
  EXPECT_EQ(tumvi.camera.cam0.model, "equidistant");
  EXPECT_EQ(tumvi.camera.cam1.model, "equidistant");
}

// max_clones was replaced by the keyframe window: say so instead of silently
// ignoring the value.
TEST(ConfigTest, WarnsAboutRemovedMaxClones) {
  YAML::Node root = YAML::LoadFile(std::string(kConfigDir) + "/tumvi_room.yaml");
  root["estimator"]["max_clones"] = 15;
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "ekf_vio_config_test_max_clones.yaml";
  std::ofstream(path) << root;

  const std::string log = logOfLoading(path.string());
  std::filesystem::remove(path);
  EXPECT_NE(log.find("max_clones is ignored"), std::string::npos) << log;
  EXPECT_NE(log.find("max_keyframes"), std::string::npos) << log;
}
