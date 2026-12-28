// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/config.hpp"

#include "ekf_vio/logging.hpp"

#include <yaml-cpp/yaml.h>

#include <array>
#include <cmath>
#include <initializer_list>
#include <numbers>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ekf_vio {

namespace {

// Optional key: keeps the default already in `out` if it is absent
template <typename T>
void read(const YAML::Node& block, const char* key, T& out) {
  if (block && block[key]) out = block[key].as<T>();
}

// Required key: throws if it is absent
template <typename T>
void require(const YAML::Node& block, const char* key, T& out) {
  out = block[key].as<T>();
}

// Optional key with a fixed set of values
template <typename T>
void readChoice(const YAML::Node& block, const char* key,
                std::initializer_list<std::pair<std::string_view, T>> choices, T& out) {
  if (!block || !block[key]) return;
  const auto value = block[key].as<std::string>();
  std::string expected;
  for (const auto& [name, choice] : choices) {
    if (value == name) {
      out = choice;
      return;
    }
    expected.append(expected.empty() ? "" : ", ").append(name);
  }
  throw std::invalid_argument(std::string(key) + ": expected one of " + expected + ", got " +
                              value);
}

// Parameters that no longer exist, and what replaces them: say so instead of silently ignoring a
// value
constexpr std::array kRemovedKeys = {
    std::pair{"estimator.max_clones",
              "The window is now set by max_keyframes, keyframe_min_overlap, "
              "keyframe_min_parallax and keyframe_max_interval."},
    std::pair{"imu.frequency", "The sample times come from the data."},
    std::pair{"tracker.fast_threshold", "Detection uses grid.fast_threshold."},
    std::pair{"tracker.use_lk_stereo", "Stereo pairs are matched along the epipolar curve."},
    std::pair{"tracker.epipolar_thresh_px", "Stereo pairs are matched along the epipolar curve."},
    std::pair{"tracker.min_disparity", "A match beyond 30 m has no range."},
    std::pair{"tracker.max_disparity", "The matcher has its own nearest range."},
    std::pair{"tracker.stereo_search_radius", "Stereo pairs are matched along the epipolar curve."},
    std::pair{"tracker.stereo_ecc", "Matches are refined by Lucas-Kanade."},
    std::pair{"tracker.stereo_direct_seed", "Direct refinement is always on."},
    std::pair{"tracker.grid.enabled", "Grid detection is always on."},
    std::pair{"tracker.grid.shi_tomasi", "Corners are always ranked by eigenvalue."},
    std::pair{"tracker.motion_prior.gate_plane", "The gate is always edge-weighted."},
    std::pair{"tracker.motion_prior.ecc", "Tracking uses Lucas-Kanade."},
    std::pair{"tracker.motion_prior.ecc_min_score", "Tracking uses Lucas-Kanade."},
};

// Whether the file has the key `path`, given as "block.sub-block.key"
bool contains(const YAML::Node& root, std::string_view path) {
  YAML::Node node = root;
  for (const auto part : path | std::views::split('.')) {
    if (!node.IsMap()) return false;
    const YAML::Node child = std::as_const(node)[std::string(std::string_view(part))];
    if (!child) return false;
    node.reset(child);
  }
  return true;
}

void warnAboutRemovedKeys(const YAML::Node& root, const std::string& file) {
  for (const auto& [key, instead] : kRemovedKeys) {
    if (contains(root, key)) get_logger()->warn("{}: {} is ignored. {}", file, key, instead);
  }
}

CameraIntrinsics loadIntrinsics(const YAML::Node& n) {
  CameraIntrinsics c{};
  require(n, "fx", c.fx);
  require(n, "fy", c.fy);
  require(n, "cx", c.cx);
  require(n, "cy", c.cy);
  require(n, "distortion", c.distortion);
  using Model = CameraModel::Type;
  readChoice<Model>(n, "model", {{"radtan", Model::kRadtan}, {"equidistant", Model::kEquidistant}},
                    c.model);
  if (c.distortion.size() != 4)
    throw std::invalid_argument("camera distortion: expected 4 coefficients");
  return c;
}

Eigen::Matrix4d loadMatrix4d(const YAML::Node& n) {
  const auto v = n.as<std::array<double, 16>>();
  return Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>(v.data());
}

CameraConfig loadCamera(const YAML::Node& n) {
  CameraConfig c{};
  require(n, "image_width", c.image_width);
  require(n, "image_height", c.image_height);
  c.cam0 = loadIntrinsics(n["cam0"]);
  c.cam1 = loadIntrinsics(n["cam1"]);
  c.T_BS0 = loadMatrix4d(n["T_BS0"]);
  c.T_BS1 = loadMatrix4d(n["T_BS1"]);
  return c;
}

ImuPropagator::NoiseParams loadImu(const YAML::Node& n) {
  ImuPropagator::NoiseParams p;
  require(n, "noise_gyro", p.sigma_gyro);
  require(n, "noise_accel", p.sigma_accel);
  require(n, "gyro_walk", p.sigma_gyro_bias);
  require(n, "accel_walk", p.sigma_accel_bias);
  require(n, "gyro_scale_walk", p.sigma_gyro_scale);
  read(n, "gravity", p.gravity);
  return p;
}

SchmidtMsckf::CalibrationParams loadCalibration(const YAML::Node& n) {
  using Mode = SchmidtMsckf::CalibMode;
  SchmidtMsckf::CalibrationParams c;
  const auto mode = [&](const char* key, Mode& out) {
    readChoice<Mode>(
        n, key,
        {{"fixed", Mode::kFixed}, {"consider", Mode::kConsider}, {"estimate", Mode::kEstimate}},
        out);
  };
  mode("imu_extrinsics", c.imu_extrinsics);
  mode("stereo_extrinsics", c.stereo_extrinsics);
  mode("time_offset", c.time_offset);
  mode("intrinsics", c.intrinsics);
  mode("distortion", c.distortion);
  mode("imu_intrinsics", c.imu_intrinsics);
  read(n, "sigma_gyro_misalign", c.sigma_gyro_misalign);
  read(n, "sigma_accel_scale", c.sigma_accel_scale);
  read(n, "sigma_accel_misalign", c.sigma_accel_misalign);
  read(n, "sigma_accel_temp", c.sigma_accel_temp);
  read(n, "sigma_theta_ci", c.sigma_theta_ci);
  read(n, "sigma_p_ci", c.sigma_p_ci);
  read(n, "sigma_theta_s", c.sigma_theta_s);
  read(n, "sigma_p_s", c.sigma_p_s);
  read(n, "sigma_time_offset", c.sigma_time_offset);
  read(n, "sigma_focal_rel", c.sigma_focal_rel);
  read(n, "sigma_center", c.sigma_center);
  read(n, "sigma_distortion", c.sigma_distortion);
  read(n, "initial_time_offset", c.initial_time_offset);
  return c;
}

SchmidtMsckf::Params loadEstimator(const YAML::Node& root) {
  const YAML::Node n = root["estimator"];
  SchmidtMsckf::Params p;
  p.imu = loadImu(root["imu"]);
  p.calibration = loadCalibration(root["calibration"]);
  require(n, "sigma_pixel", p.sigma_pixel);
  read(n, "max_keyframes", p.max_keyframes);
  read(n, "keyframe_min_overlap", p.keyframe_min_overlap);
  read(n, "keyframe_min_parallax", p.keyframe_min_parallax);
  read(n, "keyframe_max_interval", p.keyframe_max_interval);
  read(n, "min_track_length", p.min_track_length);
  read(n, "max_landmarks", p.max_landmarks);
  read(n, "gate_rms_px", p.gate_rms_px);
  read(n, "shift_gate_min_range", p.shift_gate_min_range);
  read(n, "shift_gate_sigmas", p.shift_gate_sigmas);
  read(n, "shift_gate_noise_px", p.shift_gate_noise_px);
  read(n, "min_update_tracks", p.min_update_tracks);
  return p;
}

StereoTracker::Params loadTracker(const YAML::Node& n) {
  StereoTracker::Params p;
  require(n, "max_features", p.max_features);
  require(n, "lk_win_size", p.lk_win_size);
  require(n, "lk_max_level", p.lk_max_level);
  require(n, "ransac_thresh_px", p.ransac_thresh_px);
  read(n, "min_zncc", p.guided.min_zncc);
  read(n, "min_flow_zncc", p.min_flow_zncc);
  read(n, "stereo_retry_interval", p.stereo_retry_interval);
  read(n, "max_detect_theta", p.max_detect_theta);

  const YAML::Node grid = n["grid"];
  read(grid, "cell", p.grid.cell);
  read(grid, "fast_threshold", p.grid.fast_threshold);
  read(grid, "max_per_cell", p.grid.max_per_cell);
  read(grid, "min_distance", p.grid.min_distance);
  read(grid, "by_information", p.grid.by_information);

  const YAML::Node patches = n["reference_patches"];
  read(patches, "enabled", p.reference.enabled);
  read(patches, "min_zncc", p.reference.min_zncc);
  read(patches, "max_shift", p.reference.max_shift);
  p.guided.align_patches = p.reference.enabled;

  const YAML::Node prior = n["motion_prior"];
  read(prior, "lk_win_size", p.prior.lk_win_size);
  read(prior, "lk_max_level", p.prior.lk_max_level);
  read(prior, "gate", p.prior.gate);
  read(prior, "gate_px", p.prior.gate_px);
  read(prior, "gate_sigma_t", p.prior.gate_sigma_t);
  read(prior, "gate_sigma_td", p.prior.gate_sigma_td);
  read(prior, "min_tracked_ratio", p.prior.min_tracked_ratio);
  read(prior, "min_range", p.prior.min_range);
  read(prior, "min_inlier_ratio", p.prior.min_inlier_ratio);
  return p;
}

InitialCovarianceConfig loadInitialCovariance(const YAML::Node& n) {
  InitialCovarianceConfig c{};
  require(n, "position", c.position);
  require(n, "velocity", c.velocity);
  require(n, "orientation", c.orientation);
  require(n, "gyro_bias", c.gyro_bias);
  require(n, "accel_bias", c.accel_bias);
  require(n, "gyro_scale", c.gyro_scale);
  return c;
}

StaticInitializer::Params loadStaticStart(const YAML::Node& n,
                                          const ImuPropagator::NoiseParams& imu,
                                          const InitialCovarianceConfig& ic) {
  StaticInitializer::Params p;
  read(n, "window", p.window);
  read(n, "max_gyro_spread", p.max_gyro_spread);
  read(n, "max_accel_spread", p.max_accel_spread);
  read(n, "max_gravity_error", p.max_gravity_error);
  read(n, "max_feature_motion", p.max_feature_motion);
  read(n, "min_features", p.min_features);
  read(n, "velocity_sigma", p.velocity_sigma);
  read(n, "accel_bias_sigma", p.accel_bias_sigma);
  p.gravity = imu.gravity;
  p.sigma_gyro = imu.sigma_gyro;
  p.sigma_accel = imu.sigma_accel;
  p.position_var = ic.position;
  p.yaw_var = ic.orientation;
  p.gyro_scale_var = ic.gyro_scale;
  return p;
}

DynamicStart::Params loadDynamicStart(const YAML::Node& n, const ImuPropagator::NoiseParams& imu,
                                      const InitialCovarianceConfig& ic) {
  DynamicStart::Params p;
  double max_tilt_sigma_deg = 1.5;
  double max_velocity_sigma = 0.1;  // m/s
  double gyro_bias_sigma = std::sqrt(ic.gyro_bias);
  double accel_bias_sigma = std::sqrt(ic.accel_bias);
  read(n, "window", p.window);
  read(n, "retry_every", p.retry_every);
  read(n, "pixel_sigma_scale", p.pixel_sigma_scale);
  read(n, "max_tilt_sigma_deg", max_tilt_sigma_deg);
  read(n, "max_velocity_sigma", max_velocity_sigma);
  read(n, "gyro_bias_sigma", gyro_bias_sigma);
  read(n, "accel_bias_sigma", accel_bias_sigma);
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

Config loadConfig(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  warnAboutRemovedKeys(root, path);

  Config cfg{};
  cfg.camera = loadCamera(root["camera"]);
  cfg.estimator = loadEstimator(root);
  cfg.tracker = loadTracker(root["tracker"]);
  read(root["tracker"]["motion_prior"], "enabled", cfg.motion_prior);
  cfg.initial_covariance = loadInitialCovariance(root["initial_covariance"]);

  using Mode = InitializationConfig::Mode;
  const YAML::Node init = root["initialization"];
  readChoice<Mode>(init, "mode",
                   {{"ground_truth", Mode::kGroundTruth},
                    {"static", Mode::kStatic},
                    {"dynamic", Mode::kDynamic},
                    {"auto", Mode::kAuto}},
                   cfg.initialization.mode);
  const YAML::Node none;
  cfg.initialization.at_rest =
      loadStaticStart(init ? init["static"] : none, cfg.estimator.imu, cfg.initial_covariance);
  cfg.initialization.in_motion =
      loadDynamicStart(init ? init["dynamic"] : none, cfg.estimator.imu, cfg.initial_covariance);
  return cfg;
}

}  // namespace ekf_vio
