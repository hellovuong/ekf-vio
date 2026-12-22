// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

/**
 * ekf_vio/config.hpp — YAML configuration loader for EKF-VIO.
 *
 * Parses a standalone YAML file (config/euroc.yaml) into a Config struct
 * that feeds all sub-systems (camera, IMU, tracker, VO, EKF).
 */
#pragma once

#include "ekf_vio/dynamic_start.hpp"
#include "ekf_vio/logging.hpp"
#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/static_initializer.hpp"
#include "ekf_vio/stereo_tracker.hpp"

#include <Eigen/Dense>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace ekf_vio {

// ── Sub-configs ──────────────────────────────────────────────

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

struct ImuConfig {
  double noise_gyro;         // rad/s/√Hz
  double noise_accel;        // m/s²/√Hz
  double gyro_walk;          // rad/s²/√Hz
  double accel_walk;         // m/s³/√Hz
  double gyro_scale_walk;    // 1/s/√Hz
  double gravity = GRAVITY;  // m/s², optional imu.gravity
  double frequency;          // Hz
};

struct EstimatorConfig {
  double sigma_pixel = 1.5;             // px, per component of [u_l, v_l, u_r, v_r]
  int max_keyframes = 5;                // keyframes in the window, besides the 2 newest frames
  double keyframe_min_overlap = 0.7;    // new keyframe: share of features still tracked below this
  double keyframe_min_parallax = 10.0;  // new keyframe: median parallax above this [px]
  double keyframe_max_interval = 1.0;   // new keyframe: last one older than this [s]
  int min_track_length = 3;             // observations needed to use a feature track
  int max_landmarks = 20;               // Schmidt landmark cap; 0 = window only
  double gate_rms_px = 0.0;             // reject tracks with a larger residual RMS [px]; 0 = off
  int min_update_tracks = 5;            // skip an update with fewer accepted residuals; 0 = off
};

struct TrackerConfig {
  int max_features;
  int fast_threshold;
  int lk_win_size;
  int lk_max_level;
  double min_disparity;
  double max_disparity;
  int stereo_search_radius = 50;
  bool use_lk_stereo = false;
  double ransac_thresh_px;
  double epipolar_thresh_px = 3.0;
  double min_zncc = 0.8;           // fisheye left-to-right matcher (stage 5)
  double min_flow_zncc = 0.5;      // drop a temporal track whose patches match worse; 0 = off
  double max_detect_theta = 1.45;  // fisheye: detect within this angle of the axis [rad]
  // Motion prior from the filter (optional block tracker.motion_prior): predicted optical flow
  // and the epipolar-arc gate instead of RANSAC.  See StereoTracker::Params::Prior.
  bool motion_prior = false;  // a config without the block keeps the previous behaviour
  StereoTracker::Params::Prior prior;
  StereoTracker::Params::Grid grid;
  int stereo_retry_interval = 1;  // fisheye: full stereo search of a rangeless track every n frames
  bool stereo_direct_seed = false;
  bool stereo_ecc = false;  // fisheye: ECC instead of LK in the left-right refinement
                            // refine from the seed's curve point, no ZNCC search
};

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
  // Rest window (mode static); see StaticInitializer::Params
  double window = 1.0;
  double max_gyro_spread = 0.02;
  double max_accel_spread = 0.15;
  double max_gravity_error = 0.5;
  double max_feature_motion = 1.0;
  int min_features = 10;
  double velocity_sigma = 0.02;
  double accel_bias_sigma = 0.1;
  // Window in motion (mode dynamic); see DynamicStart::Params.
  struct Dynamic {
    double window = 2.0;              // s
    int retry_every = 4;              // frames between attempts
    double max_tilt_sigma_deg = 1.5;  // largest predicted tilt σ
    double max_velocity_sigma = 0.1;  // m/s, largest predicted velocity σ
    double pixel_sigma_scale = 10.0;  // vision noise of the joint adjustment over the measured
    // Priors of the biases, per axis: what is known of the sensor before it moves.  Unset
    // (negative): those of initial_covariance, which a config written for a start from ground
    // truth makes far too tight for a real start.
    double gyro_bias_sigma = -1.0;   // rad/s
    double accel_bias_sigma = -1.0;  // m/s²
  };
  Dynamic dynamic;
};

struct Config {
  SchmidtMsckf::CalibrationParams
      calibration;  // optional block `calibration:`; all fixed if absent
  CameraConfig camera;
  ImuConfig imu;
  EstimatorConfig estimator;
  TrackerConfig tracker;
  InitialCovarianceConfig initial_covariance;
  InitializationConfig initialization;
};

// ── Helpers ──────────────────────────────────────────────────

namespace detail {

inline CameraIntrinsics loadIntrinsics(const YAML::Node& n) {
  CameraIntrinsics ci;
  ci.fx = n["fx"].as<double>();
  ci.fy = n["fy"].as<double>();
  ci.cx = n["cx"].as<double>();
  ci.cy = n["cy"].as<double>();
  ci.distortion = n["distortion"].as<std::vector<double>>();
  if (n["model"]) ci.model = n["model"].as<std::string>();
  if (ci.model != "pinhole" && ci.model != "equidistant")
    throw std::invalid_argument("camera model: expected pinhole or equidistant, got " + ci.model);
  if (ci.model == "equidistant" && ci.distortion.size() != 4)
    throw std::invalid_argument("equidistant camera: distortion needs k1..k4");
  return ci;
}

inline Eigen::Matrix4d loadMatrix4d(const YAML::Node& n) {
  auto v = n.as<std::vector<double>>();
  Eigen::Matrix4d M;
  for (int i = 0; i < 16; ++i)
    M(i / 4, i % 4) = v[static_cast<size_t>(i)];
  return M;
}

}  // namespace detail

inline SchmidtMsckf::CalibMode parseCalibMode(const YAML::Node& n, const std::string& key) {
  const auto v = n.as<std::string>();
  if (v == "fixed") return SchmidtMsckf::CalibMode::kFixed;
  if (v == "consider") return SchmidtMsckf::CalibMode::kConsider;
  if (v == "estimate") return SchmidtMsckf::CalibMode::kEstimate;
  throw std::invalid_argument("calibration." + key +
                              ": expected fixed, consider or estimate, got " + v);
}

inline SchmidtMsckf::CalibrationParams loadCalibration(const YAML::Node& n) {
  SchmidtMsckf::CalibrationParams c;
  if (!n) return c;
  const auto mode = [&](const char* key, SchmidtMsckf::CalibMode& m) {
    if (n[key]) m = parseCalibMode(n[key], key);
  };
  const auto num = [&](const char* key, double& v) {
    if (n[key]) v = n[key].as<double>();
  };
  mode("imu_extrinsics", c.imu_extrinsics);
  mode("stereo_extrinsics", c.stereo_extrinsics);
  mode("time_offset", c.time_offset);
  mode("intrinsics", c.intrinsics);
  mode("distortion", c.distortion);
  mode("imu_intrinsics", c.imu_intrinsics);
  num("sigma_gyro_misalign", c.sigma_gyro_misalign);
  num("sigma_accel_scale", c.sigma_accel_scale);
  num("sigma_accel_misalign", c.sigma_accel_misalign);
  num("sigma_accel_temp", c.sigma_accel_temp);
  num("sigma_theta_ci", c.sigma_theta_ci);
  num("sigma_p_ci", c.sigma_p_ci);
  num("sigma_theta_s", c.sigma_theta_s);
  num("sigma_p_s", c.sigma_p_s);
  num("sigma_time_offset", c.sigma_time_offset);
  num("sigma_focal_rel", c.sigma_focal_rel);
  num("sigma_center", c.sigma_center);
  num("sigma_distortion", c.sigma_distortion);
  num("initial_time_offset", c.initial_time_offset);
  return c;
}

// ── Main loader ──────────────────────────────────────────────

inline Config loadConfig(const std::string& path) {
  YAML::Node root = YAML::LoadFile(path);
  Config cfg;

  // Camera
  const auto& cam = root["camera"];
  cfg.camera.image_width = cam["image_width"].as<int>();
  cfg.camera.image_height = cam["image_height"].as<int>();
  cfg.camera.cam0 = detail::loadIntrinsics(cam["cam0"]);
  cfg.camera.cam1 = detail::loadIntrinsics(cam["cam1"]);
  cfg.camera.T_BS0 = detail::loadMatrix4d(cam["T_BS0"]);
  cfg.camera.T_BS1 = detail::loadMatrix4d(cam["T_BS1"]);

  // IMU
  const auto& imu = root["imu"];
  cfg.imu.noise_gyro = imu["noise_gyro"].as<double>();
  cfg.imu.noise_accel = imu["noise_accel"].as<double>();
  cfg.imu.gyro_walk = imu["gyro_walk"].as<double>();
  cfg.imu.accel_walk = imu["accel_walk"].as<double>();
  cfg.imu.gyro_scale_walk = imu["gyro_scale_walk"].as<double>();
  if (imu["gravity"]) cfg.imu.gravity = imu["gravity"].as<double>();
  cfg.imu.frequency = imu["frequency"].as<double>();

  // Estimator (Schmidt-MSCKF)
  const auto& est = root["estimator"];
  cfg.estimator.sigma_pixel = est["sigma_pixel"].as<double>();
  if (est["max_clones"]) {
    get_logger()->warn(
        "{}: estimator.max_clones is ignored. The window is now set by max_keyframes, "
        "keyframe_min_overlap, keyframe_min_parallax and keyframe_max_interval.",
        path);
  }
  if (est["max_keyframes"]) cfg.estimator.max_keyframes = est["max_keyframes"].as<int>();
  if (est["keyframe_min_overlap"])
    cfg.estimator.keyframe_min_overlap = est["keyframe_min_overlap"].as<double>();
  if (est["keyframe_min_parallax"])
    cfg.estimator.keyframe_min_parallax = est["keyframe_min_parallax"].as<double>();
  if (est["keyframe_max_interval"])
    cfg.estimator.keyframe_max_interval = est["keyframe_max_interval"].as<double>();
  if (est["min_track_length"]) cfg.estimator.min_track_length = est["min_track_length"].as<int>();
  if (est["max_landmarks"]) cfg.estimator.max_landmarks = est["max_landmarks"].as<int>();
  if (est["gate_rms_px"]) cfg.estimator.gate_rms_px = est["gate_rms_px"].as<double>();
  if (est["min_update_tracks"])
    cfg.estimator.min_update_tracks = est["min_update_tracks"].as<int>();

  // Tracker
  const auto& tr = root["tracker"];
  cfg.tracker.max_features = tr["max_features"].as<int>();
  cfg.tracker.fast_threshold = tr["fast_threshold"].as<int>();
  cfg.tracker.lk_win_size = tr["lk_win_size"].as<int>();
  cfg.tracker.lk_max_level = tr["lk_max_level"].as<int>();
  cfg.tracker.min_disparity = tr["min_disparity"].as<double>();
  cfg.tracker.max_disparity = tr["max_disparity"].as<double>();
  cfg.tracker.ransac_thresh_px = tr["ransac_thresh_px"].as<double>();
  if (tr["stereo_search_radius"])
    cfg.tracker.stereo_search_radius = tr["stereo_search_radius"].as<int>();
  if (tr["use_lk_stereo"]) cfg.tracker.use_lk_stereo = tr["use_lk_stereo"].as<bool>();
  if (tr["epipolar_thresh_px"])
    cfg.tracker.epipolar_thresh_px = tr["epipolar_thresh_px"].as<double>();
  if (tr["min_zncc"]) cfg.tracker.min_zncc = tr["min_zncc"].as<double>();
  if (tr["min_flow_zncc"]) cfg.tracker.min_flow_zncc = tr["min_flow_zncc"].as<double>();
  if (tr["stereo_retry_interval"])
    cfg.tracker.stereo_retry_interval = tr["stereo_retry_interval"].as<int>();
  if (tr["stereo_ecc"]) cfg.tracker.stereo_ecc = tr["stereo_ecc"].as<bool>();
  if (tr["stereo_direct_seed"])
    cfg.tracker.stereo_direct_seed = tr["stereo_direct_seed"].as<bool>();
  if (tr["max_detect_theta"]) cfg.tracker.max_detect_theta = tr["max_detect_theta"].as<double>();
  if (const auto& gd = tr["grid"]) {
    auto& g = cfg.tracker.grid;
    if (gd["enabled"]) g.enabled = gd["enabled"].as<bool>();
    if (gd["cell"]) g.cell = gd["cell"].as<int>();
    if (gd["fast_threshold"]) g.fast_threshold = gd["fast_threshold"].as<int>();
    if (gd["max_per_cell"]) g.max_per_cell = gd["max_per_cell"].as<int>();
    if (gd["min_distance"]) g.min_distance = gd["min_distance"].as<double>();
    if (gd["shi_tomasi"]) g.shi_tomasi = gd["shi_tomasi"].as<bool>();
  }
  if (const auto& mp = tr["motion_prior"]) {
    auto& pr = cfg.tracker.prior;
    if (mp["enabled"]) cfg.tracker.motion_prior = mp["enabled"].as<bool>();
    if (mp["lk_win_size"]) pr.lk_win_size = mp["lk_win_size"].as<int>();
    if (mp["lk_max_level"]) pr.lk_max_level = mp["lk_max_level"].as<int>();
    if (mp["gate"]) pr.gate = mp["gate"].as<bool>();
    if (mp["gate_px"]) pr.gate_px = mp["gate_px"].as<double>();
    if (mp["gate_sigma_t"]) pr.gate_sigma_t = mp["gate_sigma_t"].as<double>();
    if (mp["gate_sigma_td"]) pr.gate_sigma_td = mp["gate_sigma_td"].as<double>();
    if (mp["gate_plane"]) pr.gate_plane = mp["gate_plane"].as<bool>();
    if (mp["ecc"]) pr.ecc = mp["ecc"].as<bool>();
    if (mp["ecc_min_score"]) pr.ecc_min_score = mp["ecc_min_score"].as<double>();
    if (mp["min_tracked_ratio"]) pr.min_tracked_ratio = mp["min_tracked_ratio"].as<double>();
    if (mp["min_range"]) pr.min_range = mp["min_range"].as<double>();
    if (mp["min_inlier_ratio"]) pr.min_inlier_ratio = mp["min_inlier_ratio"].as<double>();
  }

  // Initial covariance
  const auto& ic = root["initial_covariance"];
  cfg.initial_covariance.position = ic["position"].as<double>();
  cfg.initial_covariance.velocity = ic["velocity"].as<double>();
  cfg.initial_covariance.orientation = ic["orientation"].as<double>();
  cfg.initial_covariance.gyro_bias = ic["gyro_bias"].as<double>();
  cfg.initial_covariance.accel_bias = ic["accel_bias"].as<double>();
  cfg.initial_covariance.gyro_scale = ic["gyro_scale"].as<double>();

  if (const auto& in = root["initialization"]) {
    auto& ic2 = cfg.initialization;
    if (in["mode"]) {
      const auto mode = in["mode"].as<std::string>();
      if (mode == "ground_truth") {
        ic2.mode = InitializationConfig::Mode::kGroundTruth;
      } else if (mode == "static") {
        ic2.mode = InitializationConfig::Mode::kStatic;
      } else if (mode == "dynamic") {
        ic2.mode = InitializationConfig::Mode::kDynamic;
      } else if (mode == "auto") {
        ic2.mode = InitializationConfig::Mode::kAuto;
      } else {
        throw std::runtime_error(
            path + ": initialization.mode must be ground_truth, static, dynamic or auto, got " +
            mode);
      }
    }
    if (const auto& st = in["static"]) {
      if (st["window"]) ic2.window = st["window"].as<double>();
      if (st["max_gyro_spread"]) ic2.max_gyro_spread = st["max_gyro_spread"].as<double>();
      if (st["max_accel_spread"]) ic2.max_accel_spread = st["max_accel_spread"].as<double>();
      if (st["max_gravity_error"]) ic2.max_gravity_error = st["max_gravity_error"].as<double>();
      if (st["max_feature_motion"]) ic2.max_feature_motion = st["max_feature_motion"].as<double>();
      if (st["min_features"]) ic2.min_features = st["min_features"].as<int>();
      if (st["velocity_sigma"]) ic2.velocity_sigma = st["velocity_sigma"].as<double>();
      if (st["accel_bias_sigma"]) ic2.accel_bias_sigma = st["accel_bias_sigma"].as<double>();
    }
    if (const auto& dy = in["dynamic"]) {
      auto& d = ic2.dynamic;
      if (dy["window"]) d.window = dy["window"].as<double>();
      if (dy["retry_every"]) d.retry_every = dy["retry_every"].as<int>();
      if (dy["max_tilt_sigma_deg"]) d.max_tilt_sigma_deg = dy["max_tilt_sigma_deg"].as<double>();
      if (dy["max_velocity_sigma"]) d.max_velocity_sigma = dy["max_velocity_sigma"].as<double>();
      if (dy["pixel_sigma_scale"]) d.pixel_sigma_scale = dy["pixel_sigma_scale"].as<double>();
      if (dy["gyro_bias_sigma"]) d.gyro_bias_sigma = dy["gyro_bias_sigma"].as<double>();
      if (dy["accel_bias_sigma"]) d.accel_bias_sigma = dy["accel_bias_sigma"].as<double>();
    }
  }

  cfg.calibration = loadCalibration(root["calibration"]);

  return cfg;
}

// ── Config → Params factories ────────────────────────────────

inline StereoTracker::Params toTrackerParams(const TrackerConfig& tc) {
  StereoTracker::Params p;
  p.max_features = tc.max_features;
  p.fast_threshold = tc.fast_threshold;
  p.lk_win_size = tc.lk_win_size;
  p.lk_max_level = tc.lk_max_level;
  p.min_disparity = tc.min_disparity;
  p.max_disparity = tc.max_disparity;
  p.stereo_search_radius = tc.stereo_search_radius;
  p.use_lk_stereo = tc.use_lk_stereo;
  p.ransac_thresh_px = tc.ransac_thresh_px;
  p.epipolar_thresh_px = tc.epipolar_thresh_px;
  p.min_flow_zncc = tc.min_flow_zncc;
  p.guided.min_zncc = tc.min_zncc;
  p.guided.direct_seed = tc.stereo_direct_seed;
  p.guided.ecc = tc.stereo_ecc;
  p.stereo_retry_interval = tc.stereo_retry_interval;
  p.max_detect_theta = tc.max_detect_theta;
  p.prior = tc.prior;
  p.grid = tc.grid;
  return p;
}

inline SchmidtMsckf::Params toEstimatorParams(const ImuConfig& imu, const EstimatorConfig& est,
                                              const SchmidtMsckf::CalibrationParams& calib = {}) {
  SchmidtMsckf::Params p;
  p.imu = {.sigma_gyro = imu.noise_gyro,
           .sigma_accel = imu.noise_accel,
           .sigma_gyro_bias = imu.gyro_walk,
           .sigma_accel_bias = imu.accel_walk,
           .sigma_gyro_scale = imu.gyro_scale_walk,
           .gravity = imu.gravity};
  p.sigma_pixel = est.sigma_pixel;
  p.max_keyframes = est.max_keyframes;
  p.keyframe_min_overlap = est.keyframe_min_overlap;
  p.keyframe_min_parallax = est.keyframe_min_parallax;
  p.keyframe_max_interval = est.keyframe_max_interval;
  p.min_track_length = est.min_track_length;
  p.max_landmarks = est.max_landmarks;
  p.gate_rms_px = est.gate_rms_px;
  p.min_update_tracks = est.min_update_tracks;
  p.calibration = calib;
  return p;
}

// The variances the rest window does not observe (position, yaw, gyro scale) come from
// initial_covariance.
inline StaticInitializer::Params toStaticInitializerParams(const InitializationConfig& in,
                                                           const ImuConfig& imu,
                                                           const InitialCovarianceConfig& ic) {
  StaticInitializer::Params p;
  p.window = in.window;
  p.max_gyro_spread = in.max_gyro_spread;
  p.max_accel_spread = in.max_accel_spread;
  p.max_gravity_error = in.max_gravity_error;
  p.max_feature_motion = in.max_feature_motion;
  p.min_features = in.min_features;
  p.velocity_sigma = in.velocity_sigma;
  p.accel_bias_sigma = in.accel_bias_sigma;
  p.gravity = imu.gravity;
  p.sigma_gyro = imu.noise_gyro;
  p.sigma_accel = imu.noise_accel;
  p.position_var = ic.position;
  p.yaw_var = ic.orientation;
  p.gyro_scale_var = ic.gyro_scale;
  return p;
}

inline DynamicStart::Params toDynamicStartParams(const InitializationConfig& in,
                                                 const ImuConfig& imu,
                                                 const InitialCovarianceConfig& ic) {
  DynamicStart::Params p;
  p.window = in.dynamic.window;
  p.retry_every = in.dynamic.retry_every;
  p.noise = {.sigma_gyro = imu.noise_gyro,
             .sigma_accel = imu.noise_accel,
             .sigma_gyro_bias = imu.gyro_walk,
             .sigma_accel_bias = imu.accel_walk,
             .sigma_gyro_scale = imu.gyro_scale_walk,
             .gravity = imu.gravity};
  p.solver.gravity = imu.gravity;
  p.solver.gyro_bias_sigma =
      in.dynamic.gyro_bias_sigma > 0.0 ? in.dynamic.gyro_bias_sigma : std::sqrt(ic.gyro_bias);
  p.solver.accel_bias_sigma =
      in.dynamic.accel_bias_sigma > 0.0 ? in.dynamic.accel_bias_sigma : std::sqrt(ic.accel_bias);
  p.solver.max_tilt_sigma = in.dynamic.max_tilt_sigma_deg * std::numbers::pi / 180.0;
  p.solver.max_velocity_sigma = in.dynamic.max_velocity_sigma;
  p.pixel_sigma_scale = in.dynamic.pixel_sigma_scale;
  p.solver.position_var = ic.position;
  p.solver.yaw_var = ic.orientation;
  p.solver.gyro_scale_var = ic.gyro_scale;
  // The window is frames at the camera rate: the solver's own minimum is for sparse keyframes
  p.solver.min_keyframes = 10;
  p.joint.gravity = imu.gravity;
  p.joint.gyro_bias_sigma = p.solver.gyro_bias_sigma;
  p.joint.accel_bias_sigma = p.solver.accel_bias_sigma;
  p.joint.max_tilt_sigma = p.solver.max_tilt_sigma;
  p.joint.max_velocity_sigma = p.solver.max_velocity_sigma;
  p.joint.position_var = ic.position;
  p.joint.yaw_var = ic.orientation;
  p.joint.gyro_scale_var = ic.gyro_scale;
  return p;
}

}  // namespace ekf_vio
