// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/config.hpp"

#include "ekf_vio/logging.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ekf_vio {

namespace {

// One block of the file.  Every key that is asked for is noted, so that the others can be reported.
class Block {
 public:
  Block(const YAML::Node& node, std::string path, std::set<std::string>& asked)
      : node_(node), path_(std::move(path)), asked_(&asked) {}

  // Sub-block; empty if it is absent
  [[nodiscard]] Block block(const std::string& key) const {
    return {node_ ? find(key) : node_, path_ + key + ".", *asked_};
  }

  // Optional key: keeps the default already in `out` if it is absent
  template <typename T>
  void read(const std::string& key, T& out) const {
    if (const YAML::Node value = node_ ? find(key) : node_) out = value.as<T>();
  }

  // Required key: throws if it is absent
  template <typename T>
  void require(const std::string& key, T& out) const {
    out = find(key).as<T>();
  }

  // Optional key with a fixed set of values
  template <typename T>
  void readChoice(const std::string& key,
                  std::initializer_list<std::pair<std::string_view, T>> choices, T& out) const {
    const YAML::Node node = node_ ? find(key) : node_;
    if (!node) return;
    const auto value = node.template as<std::string>();
    std::string expected;
    for (const auto& [name, choice] : choices) {
      if (value == name) {
        out = choice;
        return;
      }
      expected.append(expected.empty() ? "" : ", ").append(name);
    }
    throw std::invalid_argument(key + ": expected one of " + expected + ", got " + value);
  }

 private:
  [[nodiscard]] YAML::Node find(const std::string& key) const {
    asked_->insert(path_ + key);
    return node_[key];
  }

  const YAML::Node node_;  // const: a look-up must not insert the key
  std::string path_;       // "tracker.grid.", empty at the root
  std::set<std::string>* asked_;
};

void warnAboutUnknownKeys(const YAML::Node& root, const std::set<std::string>& asked,
                          const std::string& file) {
  std::vector<std::pair<std::string, YAML::Node>> blocks{{"", root}};
  while (!blocks.empty()) {
    const auto [path, block] = std::move(blocks.back());
    blocks.pop_back();
    for (const auto& entry : block) {
      const std::string key = path + entry.first.as<std::string>();
      if (!asked.contains(key)) {
        get_logger()->warn("{}: unknown key {} is ignored", file, key);
      } else if (entry.second.IsMap()) {
        blocks.emplace_back(key + ".", entry.second);
      }
    }
  }
}

CameraIntrinsics loadIntrinsics(const Block& n) {
  CameraIntrinsics c{};
  n.require("fx", c.fx);
  n.require("fy", c.fy);
  n.require("cx", c.cx);
  n.require("cy", c.cy);
  n.require("distortion", c.distortion);
  using Model = CameraModel::Type;
  n.readChoice<Model>("model", {{"radtan", Model::kRadtan}, {"equidistant", Model::kEquidistant}},
                      c.model);
  if (c.distortion.size() != 4)
    throw std::invalid_argument("camera distortion: expected 4 coefficients");
  return c;
}

Eigen::Matrix4d loadMatrix4d(const Block& n, const std::string& key) {
  std::array<double, 16> v{};
  n.require(key, v);
  return Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>(v.data());
}

// The rotation may be off orthogonal by the digits printed in the file
Sophus::SE3d toPose(const Eigen::Matrix4d& T) {
  return {Eigen::Quaterniond(T.topLeftCorner<3, 3>()).normalized(), T.topRightCorner<3, 1>()};
}

CameraConfig loadCamera(const Block& n) {
  CameraConfig c{};
  n.require("image_width", c.image_width);
  n.require("image_height", c.image_height);
  n.read("units", c.units);
  if (c.units.empty()) throw std::invalid_argument("camera.units: no camera");
  for (const auto& unit : c.units) {
    if (unit.empty() || unit.size() > 2)
      throw std::invalid_argument("camera.units: a unit has one or two cameras");
    for (const int i : unit) {
      const std::string number = std::to_string(i);
      if (c.cameras.contains(i))
        throw std::invalid_argument("camera.units: camera " + number + " is listed twice");
      const Block camera = n.block("cam" + number);
      auto& entry = c.cameras[i];
      entry = {.intrinsics = loadIntrinsics(camera), .T_BS = loadMatrix4d(n, "T_BS" + number)};
      camera.read("readout", entry.readout);
      if (entry.readout != 0.0 && unit.size() == 2)
        throw std::invalid_argument("camera.cam" + number + ".readout: not supported in a pair");
    }
  }
  return c;
}

ImuPropagator::NoiseParams loadImu(const Block& n) {
  ImuPropagator::NoiseParams p;
  n.require("noise_gyro", p.sigma_gyro);
  n.require("noise_accel", p.sigma_accel);
  n.require("gyro_walk", p.sigma_gyro_bias);
  n.require("accel_walk", p.sigma_accel_bias);
  n.require("gyro_scale_walk", p.sigma_gyro_scale);
  n.read("gravity", p.gravity);
  return p;
}

// The noise and the priors are optional.  An IMU without noise values has those of the base IMU.
AuxiliaryImuParams loadAuxiliaryImu(const Block& n, const ImuPropagator::NoiseParams& base) {
  AuxiliaryImuParams p;
  p.noise = base;
  n.read("noise_gyro", p.noise.sigma_gyro);
  n.read("noise_accel", p.noise.sigma_accel);
  n.read("gyro_walk", p.noise.sigma_gyro_bias);
  n.read("accel_walk", p.noise.sigma_accel_bias);
  n.read("gyro_scale_walk", p.noise.sigma_gyro_scale);
  p.T_base_aux = toPose(loadMatrix4d(n, "T_BS"));
  n.read("time_offset", p.time_offset);
  n.read("sigma_theta", p.sigma_theta);
  n.read("sigma_p", p.sigma_p);
  n.read("sigma_time_offset", p.sigma_time_offset);
  n.read("sigma_gyro_bias", p.sigma_gyro_bias);
  n.read("sigma_accel_bias", p.sigma_accel_bias);
  n.read("sigma_gyro_scale", p.sigma_gyro_scale);
  return p;
}

std::vector<int> loadAuxiliaryImus(const Block& n, SchmidtMsckf::Params& estimator) {
  std::vector<int> numbers;
  n.read("auxiliary", numbers);
  for (std::size_t k = 0; k < numbers.size(); ++k) {
    const std::string number = std::to_string(numbers[k]);
    if (numbers[k] == 0) throw std::invalid_argument("imu.auxiliary: imu0 is the base IMU");
    if (std::ranges::count(numbers, numbers[k]) > 1)
      throw std::invalid_argument("imu.auxiliary: IMU " + number + " is listed twice");
    estimator.auxiliary_imus.push_back(loadAuxiliaryImu(n.block("imu" + number), estimator.imu));
  }
  return numbers;
}

SchmidtMsckf::CalibrationParams loadCalibration(const Block& n) {
  using Mode = SchmidtMsckf::CalibMode;
  SchmidtMsckf::CalibrationParams c;
  const auto mode = [&](const char* key, Mode& out) {
    n.readChoice<Mode>(
        key,
        {{"fixed", Mode::kFixed}, {"consider", Mode::kConsider}, {"estimate", Mode::kEstimate}},
        out);
  };
  mode("imu_extrinsics", c.imu_extrinsics);
  mode("stereo_extrinsics", c.stereo_extrinsics);
  mode("time_offset", c.time_offset);
  mode("intrinsics", c.intrinsics);
  mode("distortion", c.distortion);
  mode("imu_intrinsics", c.imu_intrinsics);
  n.read("sigma_gyro_misalign", c.sigma_gyro_misalign);
  n.read("sigma_accel_scale", c.sigma_accel_scale);
  n.read("sigma_accel_misalign", c.sigma_accel_misalign);
  n.read("sigma_accel_temp", c.sigma_accel_temp);
  n.read("sigma_theta_ci", c.sigma_theta_ci);
  n.read("sigma_p_ci", c.sigma_p_ci);
  n.read("sigma_theta_s", c.sigma_theta_s);
  n.read("sigma_p_s", c.sigma_p_s);
  n.read("sigma_time_offset", c.sigma_time_offset);
  n.read("sigma_focal_rel", c.sigma_focal_rel);
  n.read("sigma_center", c.sigma_center);
  n.read("sigma_distortion", c.sigma_distortion);
  n.read("initial_time_offset", c.initial_time_offset);
  return c;
}

SchmidtMsckf::Params loadEstimator(const Block& root) {
  const Block n = root.block("estimator");
  SchmidtMsckf::Params p;
  p.imu = loadImu(root.block("imu"));
  p.calibration = loadCalibration(root.block("calibration"));
  n.require("sigma_pixel", p.sigma_pixel);
  n.read("max_keyframes", p.max_keyframes);
  n.read("keyframe_min_overlap", p.keyframe_min_overlap);
  n.read("keyframe_min_parallax", p.keyframe_min_parallax);
  n.read("keyframe_max_interval", p.keyframe_max_interval);
  n.read("min_track_length", p.min_track_length);
  n.read("max_landmarks", p.max_landmarks);
  n.read("gate_rms_px", p.gate_rms_px);
  n.read("shift_gate_min_range", p.shift_gate_min_range);
  n.read("shift_gate_sigmas", p.shift_gate_sigmas);
  n.read("shift_gate_noise_px", p.shift_gate_noise_px);
  n.read("min_update_tracks", p.min_update_tracks);
  const Block m = root.block("map");
  m.read("max_points", p.map.max_points);
  m.read("observed_points", p.map.observed_points);
  m.read("max_new_points", p.map.max_new_points);
  m.read("min_track_length", p.map.min_track_length);
  m.read("min_parallax", p.map.min_parallax);
  m.read("sigma_pixel", p.map.sigma_pixel);
  m.read("gate_px", p.map.gate_px);
  return p;
}

LiveMap::Params loadMapSearch(const Block& n) {
  LiveMap::Params p;
  n.read("max_theta", p.max_theta);
  n.read("min_zncc", p.min_zncc);
  n.read("search_radius", p.search_radius);
  n.read("max_misses", p.max_misses);
  n.read("max_retry_interval", p.max_retry_interval);
  return p;
}

StereoTracker::Params loadTracker(const Block& n) {
  StereoTracker::Params p;
  n.require("max_features", p.max_features);
  n.require("lk_win_size", p.lk_win_size);
  n.require("lk_max_level", p.lk_max_level);
  n.require("ransac_thresh_px", p.ransac_thresh_px);
  n.read("min_zncc", p.guided.min_zncc);
  n.read("min_flow_zncc", p.min_flow_zncc);
  n.read("stereo_retry_interval", p.stereo_retry_interval);
  n.read("max_detect_theta", p.max_detect_theta);

  const Block grid = n.block("grid");
  grid.read("cell", p.grid.cell);
  grid.read("fast_threshold", p.grid.fast_threshold);
  grid.read("max_per_cell", p.grid.max_per_cell);
  grid.read("min_distance", p.grid.min_distance);

  const Block patches = n.block("reference_patches");
  patches.read("min_zncc", p.reference.min_zncc);
  patches.read("max_shift", p.reference.max_shift);

  const Block prior = n.block("motion_prior");
  prior.read("lk_win_size", p.prior.lk_win_size);
  prior.read("lk_max_level", p.prior.lk_max_level);
  prior.read("gate_px", p.prior.gate_px);
  prior.read("gate_sigma_t", p.prior.gate_sigma_t);
  prior.read("gate_sigma_td", p.prior.gate_sigma_td);
  prior.read("min_tracked_ratio", p.prior.min_tracked_ratio);
  prior.read("min_inlier_ratio", p.prior.min_inlier_ratio);
  return p;
}

InitialCovarianceConfig loadInitialCovariance(const Block& n) {
  InitialCovarianceConfig c{};
  n.require("position", c.position);
  n.require("velocity", c.velocity);
  n.require("orientation", c.orientation);
  n.require("gyro_bias", c.gyro_bias);
  n.require("accel_bias", c.accel_bias);
  n.require("gyro_scale", c.gyro_scale);
  return c;
}

StaticInitializer::Params loadStaticStart(const Block& n, const ImuPropagator::NoiseParams& imu,
                                          const InitialCovarianceConfig& ic) {
  StaticInitializer::Params p;
  n.read("window", p.window);
  n.read("max_gyro_spread", p.max_gyro_spread);
  n.read("max_accel_spread", p.max_accel_spread);
  n.read("max_gravity_error", p.max_gravity_error);
  n.read("max_feature_motion", p.max_feature_motion);
  n.read("min_features", p.min_features);
  n.read("velocity_sigma", p.velocity_sigma);
  n.read("accel_bias_sigma", p.accel_bias_sigma);
  p.gravity = imu.gravity;
  p.sigma_gyro = imu.sigma_gyro;
  p.sigma_accel = imu.sigma_accel;
  p.position_var = ic.position;
  p.yaw_var = ic.orientation;
  p.gyro_scale_var = ic.gyro_scale;
  return p;
}

HeldInitializer::Params loadHeldStart(const Block& n, const InitialCovarianceConfig& ic,
                                      const StaticInitializer::Params& at_rest) {
  HeldInitializer::Params p;
  p.common = at_rest;
  p.common.accel_bias_sigma = std::sqrt(ic.accel_bias);
  p.gyro_bias_sigma = std::sqrt(ic.gyro_bias);
  n.read("window", p.window);
  n.read("min_window", p.min_window);
  n.read("velocity_sigma", p.velocity_sigma);
  n.read("gyro_bias_sigma", p.gyro_bias_sigma);
  n.read("accel_bias_sigma", p.common.accel_bias_sigma);
  return p;
}

DynamicStart::Params loadDynamicStart(const Block& n, const ImuPropagator::NoiseParams& imu,
                                      const InitialCovarianceConfig& ic) {
  DynamicStart::Params p;
  double max_tilt_sigma_deg = 1.5;
  double max_velocity_sigma = 0.1;  // m/s
  double gyro_bias_sigma = std::sqrt(ic.gyro_bias);
  double accel_bias_sigma = std::sqrt(ic.accel_bias);
  n.read("window", p.window);
  n.read("retry_every", p.retry_every);
  n.read("pixel_sigma_scale", p.pixel_sigma_scale);
  n.read("max_tilt_sigma_deg", max_tilt_sigma_deg);
  n.read("max_velocity_sigma", max_velocity_sigma);
  n.read("gyro_bias_sigma", gyro_bias_sigma);
  n.read("accel_bias_sigma", accel_bias_sigma);
  p.noise = imu;
  // The two solvers share the priors, the limits and what the window does not observe
  const auto fill = [&](auto& solver) {
    solver.gravity = imu.gravity;
    solver.gyro_bias_sigma = gyro_bias_sigma;
    solver.accel_bias_sigma = accel_bias_sigma;
    solver.max_tilt_sigma = max_tilt_sigma_deg * std::numbers::pi / 180.0;
    solver.max_velocity_sigma = max_velocity_sigma;
    solver.position_var = ic.position;
    solver.yaw_var = ic.orientation;
    solver.gyro_scale_var = ic.gyro_scale;
  };
  fill(p.solver);
  fill(p.joint);
  return p;
}

}  // namespace

CameraRig CameraConfig::rig() const {
  const auto model = [&](int i) {
    const CameraIntrinsics& c = cameras.at(i).intrinsics;
    CameraModel::Intrinsics xi;
    xi << c.fx, c.fy, c.cx, c.cy, c.distortion[0], c.distortion[1], c.distortion[2],
        c.distortion[3];
    return CameraModel(c.model, xi, image_width, image_height);
  };
  const auto pose = [&](int i) { return toPose(cameras.at(i).T_BS); };
  CameraRig rig;
  for (const auto& unit : units) {
    StereoRig cams = StereoRig::single(model(unit.front()), pose(unit.front()).inverse());
    cams.readout = cameras.at(unit.front()).readout;
    if (unit.size() == 2) {
      cams.has_right = true;
      cams.cam1 = model(unit.back());
      cams.T_c1_c0 = pose(unit.back()).inverse() * pose(unit.front());
    }
    rig.units.push_back(std::move(cams));
  }
  return rig;
}

std::vector<int> CameraConfig::cameraNumbers() const {
  std::vector<int> numbers;
  for (const auto& unit : units)
    numbers.insert(numbers.end(), unit.begin(), unit.end());
  return numbers;
}

Config loadConfig(const std::string& path) {
  const YAML::Node file = YAML::LoadFile(path);
  std::set<std::string> asked;
  const Block root(file, "", asked);

  Config cfg{};
  cfg.camera = loadCamera(root.block("camera"));
  cfg.estimator = loadEstimator(root);
  cfg.auxiliary_imus = loadAuxiliaryImus(root.block("imu"), cfg.estimator);
  cfg.map_search = loadMapSearch(root.block("map"));
  cfg.tracker = loadTracker(root.block("tracker"));
  cfg.initial_covariance = loadInitialCovariance(root.block("initial_covariance"));

  using Mode = InitializationConfig::Mode;
  const Block init = root.block("initialization");
  init.readChoice<Mode>("mode",
                        {{"ground_truth", Mode::kGroundTruth},
                         {"static", Mode::kStatic},
                         {"dynamic", Mode::kDynamic},
                         {"auto", Mode::kAuto},
                         {"held", Mode::kHeld}},
                        cfg.initialization.mode);
  cfg.initialization.at_rest =
      loadStaticStart(init.block("static"), cfg.estimator.imu, cfg.initial_covariance);
  cfg.initialization.held =
      loadHeldStart(init.block("held"), cfg.initial_covariance, cfg.initialization.at_rest);
  cfg.initialization.in_motion =
      loadDynamicStart(init.block("dynamic"), cfg.estimator.imu, cfg.initial_covariance);

  warnAboutUnknownKeys(file, asked, path);
  return cfg;
}

}  // namespace ekf_vio
