// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

// ============================================================================
//  EuRoC dataset runner for the Schmidt-MSCKF VIO
//
//  Usage:  ./euroc_runner <path_to_sequence> [config.yaml] [--spawn] [--connect [url]]
//  [--save-rerun-file [file.rrd]] [--layout file.rbl] [--debug]
//
//  Without Rerun flags: runs headless with per-stage timing.
//  --spawn            : start a Rerun viewer (`rerun` on PATH) and stream to it.
//  --connect [url]    : stream to an already running viewer
//                       (default rerun+http://127.0.0.1:9876/proxy).
//  --save-rerun-file  : write a .rrd recording to open later with `rerun file.rrd`.
//  --layout file.rbl  : viewer layout (default config/ekf_vio.rbl, see scripts/rerun_layout.py).
//  --debug            : sets logger to debug level; with a Rerun flag, also logs the right image
//                       and what happened to every point and feature track.
//  --log-dir <dir>    : write state.csv (filter state and IMU covariance per frame) and
//                       tracks.csv (one line per processed feature track) to <dir>, for analysis.
//  Rerun support is built by default; a -DWITH_RERUN=OFF build rejects the Rerun flags.
// ============================================================================

#include "ekf_vio/config.hpp"
#include "ekf_vio/euroc_reader.hpp"
#include "ekf_vio/logging.hpp"
#include "ekf_vio/motion_prior.hpp"
#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/sequencer.hpp"
#include "ekf_vio/stereo_rectifier.hpp"
#include "ekf_vio/stereo_tracker.hpp"

#include "thread_name.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>

#ifdef EKF_VIO_WITH_RERUN
#include "rerun_logger.hpp"

#include <utility>
#endif  // EKF_VIO_WITH_RERUN

using namespace ekf_vio;

namespace {

const char* dynamicStatusName(ekf_vio::DynamicInitializer::Status s) {
  using Status = ekf_vio::DynamicInitializer::Status;
  switch (s) {
    case Status::kAccepted:
      return "accepted";
    case Status::kFewKeyframes:
      return "too few frames";
    case Status::kGravityNorm:
      return "gravity magnitude off";
    case Status::kWeakExcitation:
      return "too little motion";
    case Status::kNotConverged:
      return "not converged";
    case Status::kPoorFit:
      return "poses and IMU do not agree";
    case Status::kBadInput:
      return "bad input";
  }
  return "?";
}

const char* jointStatusName(ekf_vio::VisualInertialWindow::Status s) {
  using Status = ekf_vio::VisualInertialWindow::Status;
  switch (s) {
    case Status::kAccepted:
      return "accepted";
    case Status::kBadInput:
      return "bad input";
    case Status::kNotConverged:
      return "not converged";
    case Status::kWeakExcitation:
      return "too little motion";
    case Status::kPoorFit:
      return "vision and IMU disagree";
  }
  return "?";
}

const char* initStatusName(ekf_vio::StaticInitializer::Status s) {
  using Status = ekf_vio::StaticInitializer::Status;
  switch (s) {
    case Status::kWaiting:
      return "waiting for a full window";
    case Status::kFewFeatures:
      return "too few features tracked through the window";
    case Status::kImageMotion:
      return "the image moves";
    case Status::kImuMotion:
      return "the IMU means change";
    case Status::kGravityNorm:
      return "mean acceleration far from gravity";
    case Status::kAccepted:
      return "at rest";
  }
  return "";
}
// Names of the calibration states in the order of msckf::kCalib*
constexpr std::array<const char*, msckf::kCalibDim> kCalibNames = {
    "th_ci_x", "th_ci_y", "th_ci_z", "p_ci_x", "p_ci_y", "p_ci_z", "th_s_x", "th_s_y",
    "th_s_z",  "p_s_x",   "p_s_y",   "p_s_z",  "t_d",    "fx0",    "fy0",    "cx0",
    "cy0",     "k10",     "k20",     "k30",    "k40",    "fx1",    "fy1",    "cx1",
    "cy1",     "k11",     "k21",     "k31",    "k41"};
// IMU intrinsics: off-diagonal gyro (row, column), lower-triangular accelerometer, then the
// accelerometer bias temperature slope [m/s²/K]
constexpr std::array<const char*, IMU_INTRINSICS_DIM> kImuIntrinsicsNames = {
    "mg12", "mg13", "mg21", "mg23", "mg31", "mg32", "da11", "da21",
    "da22", "da31", "da32", "da33", "ka_x", "ka_y", "ka_z"};

// Calibration estimate with its standard deviations, for comparing sequences and as a start
// for a later run.  Rotations as rotation vectors of the full rotation (not of the offset).
void writeCalibration(const std::string& path, const SchmidtMsckf& est) {
  std::ofstream f(path);
  const StereoRig& rig = est.rig();
  const Eigen::VectorXd sd = est.calibrationCovariance().diagonal().cwiseSqrt();
  const Eigen::VectorXd off = est.calibrationOffset();
  const auto vec = [&](const Eigen::VectorXd& v) {
    std::ostringstream o;
    o << std::setprecision(10) << "[";
    for (Eigen::Index i = 0; i < v.size(); ++i)
      o << (i > 0 ? ", " : "") << v(i);
    o << "]";
    return o.str();
  };
  const auto mat = [&](const Sophus::SE3d& T) {
    const Eigen::Matrix4d M = T.matrix();
    Eigen::VectorXd v(16);
    for (int i = 0; i < 16; ++i)
      v(i) = M(i / 4, i % 4);
    return vec(v);
  };
  f << "# Online calibration at the end of the run (ekf_vio euroc_runner)\n";
  f << "T_c0_imu: " << mat(rig.T_c0_i) << "\n";
  f << "T_c1_c0: " << mat(rig.T_c1_c0) << "\n";
  f << "time_offset: " << std::setprecision(10) << est.timeOffset() << "\n";
  f << "intrinsics0: " << vec(rig.cam0.intrinsics()) << "\n";
  f << "intrinsics1: " << vec(rig.cam1.intrinsics()) << "\n";
  f << "# Estimate minus prior mean and standard deviation, in the filter's error-state order\n";
  f << "names: [";
  for (std::size_t i = 0; i < kCalibNames.size(); ++i)
    f << (i > 0 ? ", " : "") << kCalibNames[i];
  f << "]\n";
  f << "offset: " << vec(off) << "\n";
  f << "sigma: " << vec(sd) << "\n";
  if (est.imuIntrinsicsDim() > 0) {
    Eigen::VectorXd k(IMU_INTRINSICS_DIM);
    k << est.state().m_g, est.state().d_a, est.state().k_a;
    f << "# IMU intrinsics: gyro (I + D_g), D_g = diag(gyro scale) + these off-diagonal entries;\n"
         "# accelerometer (I + D_a)(a - b_a - dT k_a), D_a lower triangular, k_a in m/s^2/K\n";
    f << "gyro_scale: " << vec(est.state().s_g) << "\n";
    f << "imu_intrinsics_names: [";
    for (std::size_t i = 0; i < kImuIntrinsicsNames.size(); ++i)
      f << (i > 0 ? ", " : "") << kImuIntrinsicsNames[i];
    f << "]\n";
    f << "imu_intrinsics: " << vec(k) << "\n";
    f << "imu_intrinsics_sigma: " << vec(est.imuIntrinsicsCovariance().diagonal().cwiseSqrt())
      << "\n";
  }
}
}  // namespace

int main(int argc, char** argv) {
  setThreadName("vio_main");
  init_logging(spdlog::level::info);
  auto log = get_logger();

  if (argc < 2) {
    log->error(
        "Usage: {} <euroc_sequence_path> [config.yaml] [--spawn] [--connect [url]] "
        "[--save-rerun-file [file.rrd]] [--layout file.rbl] [--debug]",
        argv[0]);
    return 1;
  }

  // ── Parse optional flags ─────────────────────────────────────────────────
  bool want_rerun = false;
  bool debug_mode = false;
  std::string rerun_mode = "connect";
  std::string rerun_url = "rerun+http://127.0.0.1:9876/proxy";
  std::string rerun_file = "ekf_vio.rrd";
  std::string rerun_layout = "config/ekf_vio.rbl";
  std::string log_dir;
  // Evaluation of the dynamic start: never start the filter, attempt a start every
  // `retry_every` frames over the whole sequence and write every attempt to this CSV
  std::string init_eval_path;

  for (int i = 3; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--spawn") {
      want_rerun = true;
      rerun_mode = "spawn";
    } else if (arg == "--connect") {
      want_rerun = true;
      rerun_mode = "connect";
      if (i + 1 < argc && argv[i + 1][0] != '-') rerun_url = argv[++i];
    } else if (arg == "--save-rerun-file") {
      want_rerun = true;
      rerun_mode = "save";
      if (i + 1 < argc && argv[i + 1][0] != '-') rerun_file = argv[++i];
    } else if (arg == "--layout" && i + 1 < argc) {
      rerun_layout = argv[++i];
    } else if (arg == "--debug") {
      debug_mode = true;
    } else if (arg == "--log-dir" && i + 1 < argc) {
      log_dir = argv[++i];
    } else if (arg == "--init-eval" && i + 1 < argc) {
      init_eval_path = argv[++i];
    }
  }

  if (debug_mode) {
    log->set_level(spdlog::level::debug);
    log->debug("Debug mode enabled");
  }

#ifndef EKF_VIO_WITH_RERUN
  if (want_rerun) {
    log->error(
        "Rerun visualisation requested but this binary was built without Rerun support.\n"
        "Rebuild with:  conan install . -o with_rerun=True ... (or cmake -DWITH_RERUN=ON)");
    return 1;
  }
#endif

  // ── Load config ─────────────────────────────────────────────────────────
  const std::string config_path = (argc >= 3) ? argv[2] : "config/euroc.yaml";
  Config cfg;
  try {
    cfg = loadConfig(config_path);
    log->info("Loaded config from: {}", config_path);
  } catch (const std::exception& e) {
    log->error("Failed to load config '{}': {}", config_path, e.what());
    return 1;
  }

  // ── Load dataset ─────────────────────────────────────────────────────────
  EurocReader reader(argv[1]);
  if (!reader.load()) {
    log->error("Failed to load EuRoC sequence from: {}", argv[1]);
    return 1;
  }

  // ── Stereo rectification + camera setup ─────────────────────────────────
  // Raw fisheye input (camera model equidistant): no rectification, the rig is the calibrated
  // pair and the tracker matches left to right along its epipolar curve.
  const bool fisheye = cfg.camera.cam0.model == "equidistant";
  StereoRectifier rectifier;
  StereoCamera cam;
  std::optional<StereoRig> fisheye_rig;
  if (fisheye) {
    const auto model = [&](const CameraIntrinsics& c) {
      CameraModel::Intrinsics xi;
      xi << c.fx, c.fy, c.cx, c.cy, c.distortion[0], c.distortion[1], c.distortion[2],
          c.distortion[3];
      return CameraModel(CameraModel::Type::kEquidistant, xi, cfg.camera.image_width,
                         cfg.camera.image_height);
    };
    const auto se3 = [](const Eigen::Matrix4d& M) {
      Eigen::Quaterniond q(M.block<3, 3>(0, 0));
      q.normalize();
      return Sophus::SE3d(q, M.block<3, 1>(0, 3));
    };
    StereoRig rig;
    rig.cam0 = model(cfg.camera.cam0);
    rig.cam1 = model(cfg.camera.cam1);
    rig.T_c0_i = se3(cfg.camera.T_BS0).inverse();
    rig.T_c1_c0 = se3(cfg.camera.T_BS1).inverse() * se3(cfg.camera.T_BS0);
    fisheye_rig = rig;
    // Only the non-fisheye paths of the tracker read this
    cam = {.fx = rig.cam0.intrinsics()(0),
           .fy = rig.cam0.intrinsics()(1),
           .cx = rig.cam0.intrinsics()(2),
           .cy = rig.cam0.intrinsics()(3),
           .baseline = rig.T_c1_c0.translation().norm(),
           .T_cam_imu = rig.T_c0_i};
    log->info("Raw fisheye input: equidistant pair, baseline {:.4f} m", cam.baseline);
  } else {
    rectifier.init(cfg.camera);
    cam = makeStereoCamera(rectifier, cfg.camera);
  }

  // ── Initialise VIO subsystems ────────────────────────────────────────────
  const auto est_params = toEstimatorParams(cfg.imu, cfg.estimator, cfg.calibration);
  SchmidtMsckf estimator =
      fisheye ? SchmidtMsckf(*fisheye_rig, est_params) : SchmidtMsckf(cam, est_params);

  auto tracker_params = toTrackerParams(cfg.tracker);
  if (debug_mode) {
    tracker_params.debug_save_dir = "debug_frames";
    tracker_params.debug_save_start_frame = 0;
    tracker_params.debug_save_count = 5;
    log->debug("Tracker debug frames will be saved to: debug_frames/");
  }
  StereoTracker tracker(cam, tracker_params);

  long tracked_frames = 0;  // front-end summary: features per frame and stereo share
  long tracked_features = 0;
  long stereo_features = 0;
  bool initialized = false;
  std::optional<StaticInitializer> static_init;
  const bool auto_init = cfg.initialization.mode == InitializationConfig::Mode::kAuto;
  if (cfg.initialization.mode == InitializationConfig::Mode::kStatic || auto_init) {
    auto static_params =
        toStaticInitializerParams(cfg.initialization, cfg.imu, cfg.initial_covariance);
    static_params.focal_px = cam.fx;  // pixels per radian at the image centre, both models
    static_init.emplace(static_params);
    log->info("Initialisation: from a {:.1f} s window at rest", cfg.initialization.window);
  }
  std::optional<DynamicStart> dynamic_init;
  std::ofstream init_eval;
  if (cfg.initialization.mode == InitializationConfig::Mode::kDynamic || auto_init ||
      !init_eval_path.empty()) {
    dynamic_init.emplace(toDynamicStartParams(cfg.initialization, cfg.imu, cfg.initial_covariance),
                         estimator.priorRig(), ImuState{});
    log->info("Initialisation: from a {:.1f} s window in motion",
              cfg.initialization.dynamic.window);
    if (!init_eval_path.empty()) {
      init_eval.open(init_eval_path);
      init_eval << "stamp,frames,vision_ok,imu_ok,status,landmarks,rms_px,variance_factor,"
                   "chi2_per_dof,gravity_norm,tilt_sigma,velocity_sigma,qw,qx,qy,qz,vx,vy,vz,"
                   "bgx,bgy,bgz,bax,bay,baz,solve_ms,fit_per_dof,decrement,vision_decrement";
      // Upper triangle of the (δv, δθ) block of P0, for a full consistency test
      for (int i = 3; i < 9; ++i) {
        for (int j = i; j < 9; ++j)
          init_eval << fmt::format(",P{}{}", i, j);
      }
      init_eval << "\n";
      log->info("Start evaluation: every attempt is written to {}, the filter does not run",
                init_eval_path);
    }
  }
  int dynamic_attempts = 0;
  auto last_init_status = StaticInitializer::Status::kAccepted;
  ImuData last_imu{};

  // ── Motion prior for the tracker ─────────────────────────────────────────
  // The camera motion from the previous tracked frame to the next one: the pose of the previous
  // frame (after its update, or predicted if the filter has not reached it yet) and a mean-only
  // prediction of the current state to the new exposure time.
  MotionPriorSource prior_source(cfg.imu.gravity);
  long prior_frames = 0;  // frames tracked with a prior, RANSAC fallbacks, re-tracked points
  long prior_fallbacks = 0;
  long lk_fallbacks = 0;
  int stereo_count = 0;

  // ── Per-stage timing accumulators (microseconds) ─────────────────────────
  using Clock = std::chrono::steady_clock;
  double t_rectify_us = 0.0;
  double t_track_us = 0.0;
  double t_update_us = 0.0;
  double t_total_us = 0.0;

  auto print_timing = [&]() {
    const auto n = static_cast<double>(stereo_count);
    log->info("── Timing ({} frames) ──────────────────────────────────", stereo_count);
    log->info("  Rectify : {:6.2f} ms/frame", t_rectify_us / n / 1e3);
    log->info("  Track   : {:6.2f} ms/frame", t_track_us / n / 1e3);
    log->info("  Update  : {:6.2f} ms/frame", t_update_us / n / 1e3);
    log->info("  Total   : {:6.2f} ms/frame  →  {:.1f} Hz", t_total_us / n / 1e3,
              n * 1e6 / t_total_us);
  };

  std::ofstream traj_out("euroc_traj.csv");
  traj_out << "# timestamp,px,py,pz,qw,qx,qy,qz\n";

  // ── Analysis log (--log-dir) ─────────────────────────────────────────────
  std::ofstream state_log;
  std::ofstream track_log;
  std::ofstream fej_log;
  std::ofstream fej_clone_log;
  if (!log_dir.empty()) {
    std::filesystem::create_directories(log_dir);
    state_log.open(log_dir + "/state.csv");
    track_log.open(log_dir + "/tracks.csv");
    if (!state_log || !track_log) {
      log->error("Cannot write the analysis log to {}", log_dir);
      return 1;
    }
    state_log << "# t,px,py,pz,qw,qx,qy,qz,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,sgx,sgy,sgz";
    for (int k = 0; k < ERR_DIM; ++k)
      state_log << ",P" << k;
    // Off-diagonal entries of the position and attitude blocks, for the full-block NEES
    state_log << ",P0_1,P0_2,P1_2,P6_7,P6_8,P7_8";
    // Calibration states: estimate minus prior mean, then the standard deviation
    if (estimator.calibrationDim() > 0) {
      for (const char* pre : {"c_", "sd_"}) {
        for (const char* name : kCalibNames)
          state_log << "," << pre << name;
      }
    }
    if (estimator.imuIntrinsicsDim() > 0) {
      for (const char* pre : {"c_", "sd_"}) {
        for (const char* name : kImuIntrinsicsNames)
          state_log << "," << pre << name;
      }
    }
    state_log << "\n";
    track_log << "# t,id,observations,outcome,rms_rejected,u,v,depth,rms,gamma,dof,promoted,"
                 "ru_l,rv_l,ru_r,rv_r\n";
    estimator.setDiagnostics(true);
    // Cost of the first estimates per update (FEJ++ phase 2, docs/ekf_vio_math.md §10.7)
    fej_log.open(log_dir + "/fej.csv");
    fej_clone_log.open(log_dir + "/fej_clones.csv");
    fej_log << "# t,rho_track,rho_landmark,track_rows,landmark_rows,track_dhpdh,track_s,"
               "landmark_dhpdh,landmark_s,jump_p,jump_theta,dh_theta_max,promotion_gap_max\n";
    fej_clone_log << "# t,clone_id,age,keyframe,gap_p,gap_theta\n";
    estimator.setFejDiagnostics(true);
  }
  // Diagnostic switch, not a configuration option: EKF_VIO_DIAG_JACOBIANS=latest evaluates every
  // Jacobian at the latest estimate (SchmidtMsckf::JacobianPoint::kLatest).
  if (const char* jac = std::getenv("EKF_VIO_DIAG_JACOBIANS"); jac != nullptr) {
    if (std::string(jac) == "latest") {
      estimator.setDiagnosticJacobians(SchmidtMsckf::JacobianPoint::kLatest);
      log->warn("Diagnostic run: Jacobians at the latest estimates (EKF_VIO_DIAG_JACOBIANS)");
    } else if (std::string(jac) != "first") {
      log->error("EKF_VIO_DIAG_JACOBIANS must be first or latest");
      return 1;
    }
  }
  const auto write_logs = [&](double t, const ImuState& s) {
    if (!state_log.is_open()) return;
    {
      const SchmidtMsckf::FejStats& f = estimator.lastFejStats();
      const double dh_max =
          f.landmark_dh_theta.empty() ? 0.0 : *std::ranges::max_element(f.landmark_dh_theta);
      const double pg_max =
          f.promotion_gaps.empty() ? 0.0 : *std::ranges::max_element(f.promotion_gaps);
      fej_log << std::fixed << std::setprecision(9) << t << std::defaultfloat
              << std::setprecision(6) << "," << f.rhoTrack() << "," << f.rhoLandmark() << ","
              << f.track_rows << "," << f.landmark_rows << "," << f.track_dhpdh << "," << f.track_s
              << "," << f.landmark_dhpdh << "," << f.landmark_s << "," << f.jump_p << ","
              << f.jump_theta << "," << dh_max << "," << pg_max << "\n";
      for (const auto& c : f.clones) {
        fej_clone_log << std::fixed << std::setprecision(9) << t << std::defaultfloat
                      << std::setprecision(6) << "," << c.clone_id << "," << c.age << ","
                      << (c.keyframe ? 1 : 0) << "," << c.gap_p << "," << c.gap_theta << "\n";
      }
    }
    const auto& p = s.T_wb.translation();
    const auto& q = s.T_wb.unit_quaternion();
    state_log << std::fixed << std::setprecision(9) << t << std::setprecision(6) << "," << p.x()
              << "," << p.y() << "," << p.z() << "," << q.w() << "," << q.x() << "," << q.y() << ","
              << q.z() << std::scientific << std::setprecision(6);
    for (const auto* vec : {&s.v, &s.b_g, &s.b_a, &s.s_g}) {
      for (int k = 0; k < 3; ++k)
        state_log << "," << (*vec)(k);
    }
    const ImuMat P = estimator.imuCovariance();
    for (int k = 0; k < ERR_DIM; ++k)
      state_log << "," << P(k, k);
    state_log << "," << P(0, 1) << "," << P(0, 2) << "," << P(1, 2) << "," << P(6, 7) << ","
              << P(6, 8) << "," << P(7, 8);
    if (estimator.calibrationDim() > 0) {
      const Eigen::VectorXd c = estimator.calibrationOffset();
      const Eigen::VectorXd sd = estimator.calibrationCovariance().diagonal().cwiseSqrt();
      for (Eigen::Index k = 0; k < c.size(); ++k)
        state_log << "," << c(k);
      for (Eigen::Index k = 0; k < sd.size(); ++k)
        state_log << "," << sd(k);
    }
    if (estimator.imuIntrinsicsDim() > 0) {
      for (int k = 0; k < 6; ++k)
        state_log << "," << s.m_g(k);
      for (int k = 0; k < 6; ++k)
        state_log << "," << s.d_a(k);
      const Eigen::VectorXd sd = estimator.imuIntrinsicsCovariance().diagonal().cwiseSqrt();
      for (Eigen::Index k = 0; k < sd.size(); ++k)
        state_log << "," << sd(k);
    }
    state_log << "\n";
    track_log << std::fixed;
    for (const auto& d : estimator.lastDiagnostics()) {
      track_log << std::setprecision(4) << t << "," << d.feature_id << "," << d.observations << ","
                << static_cast<int>(d.outcome) << "," << static_cast<int>(d.rms_rejected) << ","
                << std::setprecision(2) << d.pixel.x() << "," << d.pixel.y() << ","
                << std::setprecision(3) << d.depth << "," << d.rms << "," << d.gamma << "," << d.dof
                << "," << static_cast<int>(d.promoted) << "," << d.residual.x() << ","
                << d.residual.y() << "," << d.residual_right.x() << "," << d.residual_right.y()
                << "\n";
    }
  };

#ifdef EKF_VIO_WITH_RERUN
  // ── Rerun logging (when requested) ───────────────────────────────────────
  // Longest ground-truth gap to interpolate over; TUM-VI ground truth is 20 Hz.
  constexpr double kGtMaxGap = 0.06;
  std::optional<RerunLogger> rerun_logger;
  if (want_rerun) {
    RerunLogger::Options options;
    if (rerun_mode == "save") {
      options.sink = RerunLogger::Sink::kSave;
      options.target = rerun_file;
    } else if (rerun_mode == "spawn") {
      options.sink = RerunLogger::Sink::kSpawn;
    } else {
      options.target = rerun_url;
    }
    options.layout_file = rerun_layout;
    std::ostringstream config_text;
    config_text << std::ifstream(config_path).rdbuf();
    options.config_text = config_text.str();
    options.camera = cam;
    options.gt_has_bias = std::ranges::any_of(reader.groundTruth(), [](const GroundTruth& gt) {
      return !gt.b_g.isZero(0.0) || !gt.b_a.isZero(0.0);
    });
    rerun_logger.emplace(std::move(options));
    if (!rerun_logger->start()) return 1;
    tracker.setDiagnostics(debug_mode);
    estimator.setDiagnostics(debug_mode || !log_dir.empty());
  }
#endif  // EKF_VIO_WITH_RERUN

  // ── Replay ───────────────────────────────────────────────────────────────
  // Frames are tracked as they arrive and handed to the sequencer, which runs the filter
  // update at the exposure time (image stamp + estimated time offset) between IMU samples.
  struct PendingFrame {
    double stamp = 0.0;
    std::vector<Feature> features;
    cv::Mat left;
    cv::Mat right;
    double rectify_us = 0.0;
    double track_us = 0.0;
#ifdef EKF_VIO_WITH_RERUN
    StereoTracker::TrackStats track_stats;
    std::vector<StereoTracker::PointDiagnostic> point_diagnostics;
#endif  // EKF_VIO_WITH_RERUN
  };
  // The filter state, and so every pose written below, is at the exposure time (image stamp +
  // estimated time offset), not at the image stamp.
  const auto on_frame = [&](PendingFrame&& frame, double exposure_time) {
    const auto t2 = Clock::now();
#ifdef EKF_VIO_WITH_RERUN
    const ImuState prior = estimator.state();
#endif  // EKF_VIO_WITH_RERUN
    estimator.update(frame.features);
    prior_source.onUpdate(frame.stamp, exposure_time, estimator.state().T_wb);
    const auto t3 = Clock::now();
    const double update_us = std::chrono::duration<double, std::micro>(t3 - t2).count();
    t_rectify_us += frame.rectify_us;
    t_track_us += frame.track_us;
    t_update_us += update_us;
    t_total_us += frame.rectify_us + frame.track_us + update_us;

    ++stereo_count;
    const ImuState& s = estimator.state();
    write_logs(exposure_time, s);
    const auto& p = s.T_wb.translation();
    const auto& q = s.T_wb.unit_quaternion();
    traj_out << std::fixed << std::setprecision(9) << exposure_time << "," << p.x() << "," << p.y()
             << "," << p.z() << "," << q.w() << "," << q.x() << "," << q.y() << "," << q.z()
             << "\n";

#ifdef EKF_VIO_WITH_RERUN
    // ── Hand a copy of this frame to the Rerun thread ────────────────
    if (rerun_logger) {
      VioFrame vf;
      vf.timestamp = exposure_time;
      vf.index = stereo_count;
      vf.prior = prior;
      vf.posterior = s;
      vf.covariance = estimator.imuCovariance();
      vf.clones.reserve(static_cast<std::size_t>(estimator.numClones()));
      for (int i = 0; i < estimator.numClones(); ++i)
        vf.clones.push_back(estimator.clonePose(i));
      vf.landmarks.reserve(static_cast<std::size_t>(estimator.numLandmarks()));
      for (int j = 0; j < estimator.numLandmarks(); ++j) {
        vf.landmarks.push_back({.position = estimator.landmarkPosition(j),
                                .covariance = estimator.landmarkCovariance(j)});
      }
      vf.update_stats = estimator.lastStats();
      vf.track_diagnostics = estimator.lastDiagnostics();
      vf.landmark_diagnostics = estimator.lastLandmarkDiagnostics();
      vf.features = frame.features;
      vf.track_stats = frame.track_stats;
      vf.point_diagnostics = frame.point_diagnostics;
      vf.ground_truth = interpolateGroundTruth(reader.groundTruth(), exposure_time, kGtMaxGap);
      vf.left = frame.left;
      if (debug_mode) vf.right = frame.right;
      vf.rectify_ms = frame.rectify_us / 1e3;
      vf.track_ms = frame.track_us / 1e3;
      vf.update_ms = update_us / 1e3;
      rerun_logger->push(std::move(vf));
    }
#endif  // EKF_VIO_WITH_RERUN

    if (stereo_count % 100 == 0) {
      log->info("Frame {:4d}  t={:.3f}  feat={}  pos=({:.3f}, {:.3f}, {:.3f})  t_d={:.2f} ms",
                stereo_count, frame.stamp, frame.features.size(), p.x(), p.y(), p.z(),
                estimator.timeOffset() * 1e3);
      print_timing();
    }
  };
  Sequencer<PendingFrame> sequencer({.time_offset = [&] { return estimator.timeOffset(); },
                                     .predict =
                                         [&](const ImuData& m, double dt) {
                                           estimator.predict(m, dt);
                                           prior_source.onFilterTime(m.timestamp);
                                         },
                                     .update = on_frame});

  // ── Initialisation from a window in motion ───────────────────────────────
  // The tracker runs from the first frame; every few frames the last 2 s are solved for the
  // velocity, the gravity direction and the biases, until a window is accepted.  The filter
  // then starts at the stamp of the window's last frame.
  ImuData prev_imu{};
  const auto on_dynamic_imu = [&](const ImuData& imu) {
    const ImuData before = prev_imu;
    prev_imu = imu;
    const auto ts = Clock::now();
    const auto attempt = dynamic_init->addImu(imu);
    if (!attempt) return;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
    ++dynamic_attempts;
    const auto& r = attempt->joint;
    const char* why = jointStatusName(r.status);
    if (!attempt->vision_ok) {
      why = "no visual poses";
    } else if (!attempt->imu_ok) {
      why = "IMU readings do not cover the window";
    } else if (!attempt->start_ok) {
      why = dynamicStatusName(attempt->init.status);
    }
    if (init_eval.is_open()) {
      const Eigen::Quaterniond q = r.x0.T_wb.unit_quaternion();
      init_eval << fmt::format(
          "{:.6f},{},{},{},{},{},{:.4f},{:.4f},{:.4f},{:.5f},{:.6f},{:.6f},{:.8f},{:.8f},"
          "{:.8f},{:.8f},{:.6f},{:.6f},{:.6f},{:.7f},{:.7f},{:.7f},{:.6f},{:.6f},{:.6f},"
          "{:.2f},{:.5f},{:.3e},{:.3e}",
          attempt->stamp, attempt->frames, static_cast<int>(attempt->vision_ok),
          static_cast<int>(attempt->imu_ok && attempt->start_ok),
          attempt->start_ok ? static_cast<int>(r.status)
                            : 10 + static_cast<int>(attempt->init.status),
          attempt->vision.landmarks, r.pixel_rms, attempt->vision.variance_factor,
          r.imu_chi2_per_dof, attempt->init.gravity_norm, r.tilt_sigma, r.velocity_sigma, q.w(),
          q.x(), q.y(), q.z(), r.x0.v.x(), r.x0.v.y(), r.x0.v.z(), r.x0.b_g.x(), r.x0.b_g.y(),
          r.x0.b_g.z(), r.x0.b_a.x(), r.x0.b_a.y(), r.x0.b_a.z(), ms, r.fit_per_dof, r.decrement,
          attempt->vision.decrement);
      for (int i = 3; i < 9; ++i) {
        for (int j = i; j < 9; ++j)
          init_eval << fmt::format(",{:.6e}", r.P0(i, j));
      }
      init_eval << "\n";
      return;
    }
    log->info(
        "Dynamic initialisation t={:.3f}: {} ({} landmarks, {:.2f} px, fit per dof {:.2f}, "
        "|g| {:.3f}, tilt sigma {:.2f} deg, velocity sigma {:.3f} m/s, {:.0f} ms)",
        attempt->stamp, why, attempt->vision.landmarks, r.pixel_rms, r.fit_per_dof,
        attempt->init.gravity_norm, r.tilt_sigma * 180.0 / M_PI, r.velocity_sigma, ms);
    if (!attempt->accepted()) return;
    estimator.initialize(r.x0, r.P0);
    initialized = true;
    log->info(
        "Dynamic initialisation at t={:.6f}s after {} attempts: v [{:.3f}, {:.3f}, {:.3f}] "
        "m/s, b_g [{:.5f}, {:.5f}, {:.5f}] rad/s, b_a [{:.3f}, {:.3f}, {:.3f}] m/s2",
        attempt->stamp, dynamic_attempts, r.x0.v.x(), r.x0.v.y(), r.x0.v.z(), r.x0.b_g.x(),
        r.x0.b_g.y(), r.x0.b_g.z(), r.x0.b_a.x(), r.x0.b_a.y(), r.x0.b_a.z());
    // The state is at the frame's stamp; the reading there lies between the last two samples
    const ImuData at_stamp = before.timestamp > 0.0 && before.timestamp <= attempt->stamp
                                 ? ImuPreintegrator::interpolate(before, imu, attempt->stamp)
                                 : imu;
    sequencer.start(attempt->stamp, at_stamp);
    prior_source.onFilterTime(attempt->stamp);
  };

  reader.replay(
      [&](const ImuData& imu) {
        last_imu = imu;
        prior_source.addImu(imu);
        if (!initialized && static_init) static_init->addImu(imu);
        sequencer.pushImu(imu);
        if (!initialized && dynamic_init) on_dynamic_imu(imu);
      },

      [&](const StereoImages& stereo) {
        if (stereo.left.empty() || stereo.right.empty()) return;

        // ── Initialisation from ground truth ─────────────────────────────
        if (!initialized && !static_init && !dynamic_init) {
          GroundTruth gt;
          // EuRoC GT often starts 1–2 s after the cameras.  Adopting the first
          // GT pose at an earlier stereo timestamp silently initialises at the
          // wrong time.  Wait until a GT sample lies within 50 ms.
          constexpr double kGtInitMaxDt = 0.05;
          ImuState x0;
          if (reader.closestGroundTruth(stereo.timestamp, gt, kGtInitMaxDt)) {
            x0.T_wb = Sophus::SE3d(Sophus::SO3d(gt.q), gt.p);
            x0.v = gt.v;
            x0.b_g = gt.b_g;
            x0.b_a = gt.b_a;
            log->info("Using ground truth at t={:.6f}s (gt_t={:.6f}s)", stereo.timestamp,
                      gt.timestamp);
          } else if (!reader.groundTruth().empty()) {
            // GT exists but not yet overlapping — keep waiting.
            return;
          } else {
            log->info("No ground truth; starting at identity");
          }
          const auto& ic = cfg.initial_covariance;
          ImuMat P0 = ImuMat::Zero();
          P0.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * ic.position;
          P0.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * ic.velocity;
          P0.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * ic.orientation;
          P0.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * ic.gyro_bias;
          P0.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * ic.accel_bias;
          P0.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * ic.gyro_scale;
          estimator.initialize(x0, P0);
          initialized = true;
          // The state is at the stamp of this frame (the time offset is assumed small here)
          sequencer.start(stereo.timestamp, last_imu);
          prior_source.onFilterTime(stereo.timestamp);
          return;
        }

        // ── Front end: rectify and track now, filter at the exposure time ─────
        const auto t0 = Clock::now();
        PendingFrame frame;
        frame.stamp = stereo.timestamp;
        if (fisheye) {
          frame.left = stereo.left;
          frame.right = stereo.right;
          // The matcher uses the current rig estimate and its left-right covariance
          if (!initialized) {
            tracker.setRig(*fisheye_rig, nullptr);  // no estimate yet: the calibrated rig
          } else if (estimator.calibrationDim() > 0) {
            const Eigen::Matrix<double, 6, 6> P_S = estimator.calibrationCovariance().block<6, 6>(
                msckf::kCalibThetaS, msckf::kCalibThetaS);
            tracker.setRig(estimator.rig(), &P_S);
          } else {
            tracker.setRig(estimator.rig(), nullptr);
          }
        } else {
          rectifier.rectify(stereo.left, stereo.right, frame.left, frame.right);
        }
        const auto t1 = Clock::now();
        if (cfg.tracker.motion_prior) {
          prior_source.setTemperatureReference(estimator.temperatureReference());
          if (const auto prior = prior_source.prior(stereo.timestamp, estimator.state(),
                                                    estimator.timeOffset(), estimator.rig().T_c0_i))
            tracker.setMotionPrior(prior->T_c1_c0, prior->dt);
        }
        frame.features = tracker.track(frame.left, frame.right);
        prior_source.onTracked(stereo.timestamp);
        prior_frames += static_cast<long>(tracker.lastStats().prior_used);
        prior_fallbacks += static_cast<long>(tracker.lastStats().gate_fallback);
        lk_fallbacks += tracker.lastStats().lk_fallback;
        ++tracked_frames;
        tracked_features += static_cast<long>(frame.features.size());
        for (const auto& f : frame.features)
          stereo_features += static_cast<long>(f.stereo);
        const auto t2 = Clock::now();

        // ── Initialisation from a window in motion ───────────────────────
        // The frames are collected here; the window is solved in the IMU callback, once the
        // readings have reached the newest frame.
        // With `mode: auto` both starts watch the same frames and readings, and the filter
        // starts at the first window either of them accepts.
        if (!initialized && dynamic_init) {
          dynamic_init->addFrame(stereo.timestamp, frame.features);
          if (!static_init || init_eval.is_open()) return;
        }

        // ── Initialisation from a window at rest ─────────────────────────
        // The tracker runs from the first frame and keeps its tracks; the filter starts at the
        // last frame of the first window in which neither the image nor the IMU means move.
        if (!initialized) {
          const auto init = static_init->addFrame(stereo.timestamp, frame.features);
          if (!init) {
            const auto status = static_init->status();
            const auto& m = static_init->measured();
            log->debug(
                "Static initialisation t={:.3f}: {} features, image {:.2f} px, gyro "
                "spread {:.4f} rad/s, accel spread {:.3f} m/s2, |a| {:.3f}",
                stereo.timestamp, m.features, m.image_motion, m.gyro_spread, m.accel_spread,
                m.accel_norm);
            if (status != last_init_status) {
              log->info("Static initialisation at t={:.3f}s: {}", stereo.timestamp,
                        initStatusName(status));
              last_init_status = status;
            }
            return;
          }
          estimator.initialize(init->x0, init->P0);
          initialized = true;
          const Eigen::Vector3d z = init->x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
          log->info(
              "Static initialisation at t={:.6f}s: gravity axis in body [{:.4f}, {:.4f}, "
              "{:.4f}], tilt sigma {:.2f} deg, b_g [{:.5f}, {:.5f}, {:.5f}] rad/s, median depth "
              "{:.1f} m, velocity sigma {:.3f} m/s",
              stereo.timestamp, z.x(), z.y(), z.z(), init->tilt_sigma * 180.0 / M_PI,
              init->x0.b_g.x(), init->x0.b_g.y(), init->x0.b_g.z(),
              static_init->measured().median_depth, static_init->measured().velocity_sigma);
          sequencer.start(stereo.timestamp, last_imu);
          prior_source.onFilterTime(stereo.timestamp);
          return;
        }
        frame.rectify_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        frame.track_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
#ifdef EKF_VIO_WITH_RERUN
        frame.track_stats = tracker.lastStats();
        frame.point_diagnostics = tracker.lastDiagnostics();
        if (!rerun_logger) frame.left.release();
#else
        frame.left.release();
#endif  // EKF_VIO_WITH_RERUN
        if (!debug_mode) frame.right.release();
        sequencer.pushFrame(stereo.timestamp, std::move(frame));
      });
  sequencer.finish();
  if (sequencer.lateFrames() > 0) {
    log->warn("{} frames were processed after their exposure time (time offset below -{} ms)",
              sequencer.lateFrames(), 30);
  }
  if (sequencer.skippedGaps() > 0) {
    log->warn("{} IMU gaps over {} s were not integrated: the state jumped over them",
              sequencer.skippedGaps(), Sequencer<PendingFrame>::kMaxImuGap);
  }

#ifdef EKF_VIO_WITH_RERUN
  if (rerun_logger) rerun_logger->stop();
#endif  // EKF_VIO_WITH_RERUN

  print_timing();

  const ImuState& s = estimator.state();
  const auto& p_final = s.T_wb.translation();
  if (init_eval.is_open()) {
    log->info("Start evaluation: {} attempts written", dynamic_attempts);
    return 0;
  }
  if (!initialized && dynamic_init && static_init) {
    log->error(
        "Never initialised: no window at rest (last reason: {}) and no window in motion "
        "accepted in {} attempts",
        initStatusName(static_init->status()), dynamic_attempts);
    return 1;
  }
  if (!initialized && dynamic_init) {
    log->error("Never initialised: no window in motion was accepted in {} attempts",
               dynamic_attempts);
    return 1;
  }
  if (!initialized && static_init) {
    log->error("Never initialised: no window at rest (last reason: {})",
               initStatusName(static_init->status()));
    return 1;
  }
  if (!initialized) {
    log->error("Never initialised: no ground-truth sample within 50 ms of any stereo frame");
    return 1;
  }
  log->info("=== Done ===");
  if (tracked_frames > 0) {
    log->info("Front end: {:.1f} features per frame, {:.1f} % with a right match",
              static_cast<double>(tracked_features) / static_cast<double>(tracked_frames),
              100.0 * static_cast<double>(stereo_features) /
                  static_cast<double>(std::max(tracked_features, 1L)));
    log->info(
        "Motion prior: {} of {} frames, RANSAC fallback in {}, {} points tracked again "
        "without it",
        prior_frames, tracked_frames, prior_fallbacks, lk_fallbacks);
  }
  log->info("Processed {} stereo frames, {} IMU samples", stereo_count, reader.numImu());
  log->info("Final pos: ({:.3f}, {:.3f}, {:.3f})", p_final.x(), p_final.y(), p_final.z());
  log->info("Trajectory saved to euroc_traj.csv");
  if (estimator.calibrationDim() > 0 || estimator.imuIntrinsicsDim() > 0) {
    const std::string path = log_dir.empty() ? "calibration.yaml" : log_dir + "/calibration.yaml";
    writeCalibration(path, estimator);
    log->info("Calibration saved to {}: t_d = {:.3f} ms", path, estimator.timeOffset() * 1e3);
  }
  return 0;
}
