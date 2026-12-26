// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

/**
 * ekf_vio/config.hpp — YAML configuration of the EKF-VIO runner.
 *
 * loadConfig() parses one YAML file (config/euroc.yaml) straight into the parameter structs of
 * the classes that use them, so a parameter and its default are declared in one place.
 */
#pragma once

#include "ekf_vio/dynamic_start.hpp"
#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/static_initializer.hpp"
#include "ekf_vio/stereo_tracker.hpp"

#include <Eigen/Dense>

#include <cstdint>
#include <string>
#include <vector>

namespace ekf_vio {

struct CameraIntrinsics {
  double fx, fy, cx, cy;
  std::vector<double> distortion;  // radtan [k1, k2, p1, p2]; equidistant [k1, k2, k3, k4]
  // pinhole (rectified by the runner) or equidistant (raw fisheye, used as is)
  std::string model = "pinhole";
};

struct CameraConfig {
  int image_width;
  int image_height;
  CameraIntrinsics cam0;
  CameraIntrinsics cam1;
  Eigen::Matrix4d T_BS0;  // sensor→body (EuRoC convention)
  Eigen::Matrix4d T_BS1;
};

// Variances of the first state, per axis
struct InitialCovarianceConfig {
  double position;
  double velocity;
  double orientation;
  double gyro_bias;
  double accel_bias;
  double gyro_scale;
};

// How the filter gets its first state.  Optional block `initialization:`; ground truth if absent.
struct InitializationConfig {
  enum class Mode : std::uint8_t {
    kGroundTruth,  // state from the dataset's ground truth, P0 from initial_covariance
    kStatic,       // state and P0 from a window at rest (StaticInitializer)
    kDynamic,      // state and P0 from a window in motion (DynamicStart)
    kAuto,         // both of the above side by side; the first window either accepts
  };
  Mode mode = Mode::kGroundTruth;
  // Block `static:`.  The variances the rest window does not observe (position, yaw, gyro scale)
  // come from initial_covariance, the noise and gravity from the imu block.
  StaticInitializer::Params at_rest;
  // Block `dynamic:`, completed in the same way.  The priors of the biases are those of
  // initial_covariance unless gyro_bias_sigma and accel_bias_sigma are set: a config written for
  // a start from ground truth has variances far too tight for a real start.
  DynamicStart::Params in_motion;
};

struct Config {
  CameraConfig camera;
  SchmidtMsckf::Params estimator;  // blocks `estimator:`, `imu:` and `calibration:`
  StereoTracker::Params tracker;
  bool motion_prior = false;  // tracker.motion_prior.enabled: predict the flow with the filter
  InitialCovarianceConfig initial_covariance;
  InitializationConfig initialization;
};

// Throws YAML::Exception if a required key is missing or malformed and std::invalid_argument for a
// value outside its choices.  Keys of removed parameters are ignored with a warning.
[[nodiscard]] Config loadConfig(const std::string& path);

}  // namespace ekf_vio
