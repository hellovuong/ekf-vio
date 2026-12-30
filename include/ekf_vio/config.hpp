// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

/**
 * ekf_vio/config.hpp — YAML configuration of the EKF-VIO runner.
 *
 * loadConfig() parses one YAML file (config/euroc.yaml) straight into the parameter structs of
 * the classes that use them, so a parameter and its default are declared in one place.
 */
#pragma once

#include "ekf_vio/camera_model.hpp"
#include "ekf_vio/dynamic_start.hpp"
#include "ekf_vio/live_map.hpp"
#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/static_initializer.hpp"
#include "ekf_vio/stereo_tracker.hpp"

#include <Eigen/Dense>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ekf_vio {

struct CameraIntrinsics {
  double fx, fy, cx, cy;
  CameraModel::Type model = CameraModel::Type::kRadtan;
  std::vector<double> distortion;  // radtan [k1, k2, p1, p2]; equidistant [k1, k2, k3, k4]
};

struct CameraConfig {
  int image_width;
  int image_height;
  struct Camera {
    CameraIntrinsics intrinsics;
    Eigen::Matrix4d T_BS;  // sensor→body (EuRoC convention)
    double readout = 0.0;  // rolling shutter, StereoRig::readout
  };
  // Keys `units`, `cam<N>` and `T_BS<N>`, N the number in the image folder mav0/cam<N>.  `units`
  // lists the cameras to use: [N] is a single camera, [N, M] a stereo pair with N on the left.  All
  // images have the same size.
  std::vector<std::vector<int>> units = {{0, 1}};
  std::map<int, Camera> cameras;  // by number, those in `units`

  [[nodiscard]] CameraRig rig() const;
  // The cameras in the order of the units, left before right: the order of the images of a frame
  [[nodiscard]] std::vector<int> cameraNumbers() const;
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
    kHeld,         // state and P0 from the IMU while the device is held still (HeldInitializer)
  };
  Mode mode = Mode::kGroundTruth;
  // Block `static:`.  The variances the rest window does not observe (position, yaw, gyro scale)
  // come from initial_covariance, the noise and gravity from the imu block.
  StaticInitializer::Params at_rest;
  // Block `dynamic:`, completed in the same way.  The priors of the biases are those of
  // initial_covariance unless gyro_bias_sigma and accel_bias_sigma are set: a config written for
  // a start from ground truth has variances far too tight for a real start.
  DynamicStart::Params in_motion;
  // Block `held:`, completed in the same way
  HeldInitializer::Params held;
};

struct Config {
  CameraConfig camera;
  SchmidtMsckf::Params estimator;  // blocks `estimator:`, `imu:`, `calibration:` and `map:`
  LiveMap::Params map_search;      // the other keys of the block `map:`
  // Key `imu.auxiliary`: the auxiliary IMUs to use, each by the number N of its folder mav0/imu<N>
  // and with a block `imu.imu<N>`.  In the order of estimator.auxiliary_imus.
  std::vector<int> auxiliary_imus;
  StereoTracker::Params tracker;
  InitialCovarianceConfig initial_covariance;
  InitializationConfig initialization;
};

// Throws YAML::Exception if a required key is missing or malformed and std::invalid_argument for a
// value outside its choices.  A key that nothing reads (a typo, a removed parameter) is
// ignored with a warning.
[[nodiscard]] Config loadConfig(const std::string& path);

}  // namespace ekf_vio
