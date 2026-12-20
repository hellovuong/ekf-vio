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
#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/stereo_rectifier.hpp"
#include "ekf_vio/stereo_tracker.hpp"

#include "thread_name.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>

#ifdef EKF_VIO_WITH_RERUN
#include "rerun_logger.hpp"

#include <optional>
#include <sstream>
#include <utility>
#endif  // EKF_VIO_WITH_RERUN

using namespace ekf_vio;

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
  StereoRectifier rectifier;
  rectifier.init(cfg.camera);
  auto cam = makeStereoCamera(rectifier, cfg.camera);

  // ── Initialise VIO subsystems ────────────────────────────────────────────
  SchmidtMsckf estimator(cam, toEstimatorParams(cfg.imu, cfg.estimator));

  auto tracker_params = toTrackerParams(cfg.tracker);
  if (debug_mode) {
    tracker_params.debug_save_dir = "debug_frames";
    tracker_params.debug_save_start_frame = 0;
    tracker_params.debug_save_count = 5;
    log->debug("Tracker debug frames will be saved to: debug_frames/");
  }
  StereoTracker tracker(cam, tracker_params);

  bool initialized = false;
  double last_imu_time = 0.0;
  ImuData last_imu{};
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
    state_log << ",P0_1,P0_2,P1_2,P6_7,P6_8,P7_8\n";
    track_log << "# t,id,observations,outcome,rms_rejected,u,v,depth,rms,gamma,dof,promoted,"
                 "ru_l,rv_l,ru_r,rv_r\n";
    estimator.setDiagnostics(true);
  }
  const auto write_logs = [&](double t, const ImuState& s) {
    if (!state_log.is_open()) return;
    const auto& p = s.T_wb.translation();
    const auto& q = s.T_wb.unit_quaternion();
    state_log << std::fixed << std::setprecision(9) << t << std::setprecision(6) << "," << p.x()
              << "," << p.y() << "," << p.z() << "," << q.w() << "," << q.x() << "," << q.y()
              << "," << q.z() << std::scientific << std::setprecision(6);
    for (const auto* vec : {&s.v, &s.b_g, &s.b_a, &s.s_g}) {
      for (int k = 0; k < 3; ++k)
        state_log << "," << (*vec)(k);
    }
    const ImuMat P = estimator.imuCovariance();
    for (int k = 0; k < ERR_DIM; ++k)
      state_log << "," << P(k, k);
    state_log << "," << P(0, 1) << "," << P(0, 2) << "," << P(1, 2) << "," << P(6, 7) << ","
              << P(6, 8) << "," << P(7, 8) << "\n";
    track_log << std::fixed;
    for (const auto& d : estimator.lastDiagnostics()) {
      track_log << std::setprecision(4) << t << "," << d.feature_id << "," << d.observations << ","
                << static_cast<int>(d.outcome) << "," << static_cast<int>(d.rms_rejected) << ","
                << std::setprecision(2) << d.pixel.x() << "," << d.pixel.y() << ","
                << std::setprecision(3) << d.depth << "," << d.rms << "," << d.gamma << ","
                << d.dof << "," << static_cast<int>(d.promoted) << "," << d.residual.x() << ","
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
  reader.replay(
      [&](const ImuData& imu) {
        last_imu = imu;
        if (!initialized) {
          last_imu_time = imu.timestamp;
          return;
        }
        const double dt = imu.timestamp - last_imu_time;
        if (dt <= 0.0 || dt > 0.5) {
          last_imu_time = imu.timestamp;
          return;
        }
        estimator.predict(imu, dt);
        last_imu_time = imu.timestamp;
      },

      [&](const StereoImages& stereo) {
        if (stereo.left.empty() || stereo.right.empty()) return;

        // ── Initialisation ───────────────────────────────────────────────
        if (!initialized) {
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
          last_imu_time = stereo.timestamp;
          return;
        }

        // ── VIO step ─────────────────────────────────────────────────────
        const auto t0 = Clock::now();

        cv::Mat rect_left;
        cv::Mat rect_right;
        rectifier.rectify(stereo.left, stereo.right, rect_left, rect_right);
        const auto t1 = Clock::now();

        const auto features = tracker.track(rect_left, rect_right);
        const auto t2 = Clock::now();

        // Propagate from the last IMU sample to the image timestamp, holding the
        // last reading (ZOH).  Images fall between IMU samples, so without this the
        // update compares pixels taken at t_img with a pose that is on average half
        // an IMU period old: an attitude error of |ω|·(t_img − t_imu).
        // last_imu.timestamp is 0 until the first IMU sample arrives.
        const double dt_img = stereo.timestamp - last_imu_time;
        if (last_imu.timestamp > 0.0 && dt_img > 0.0 && dt_img <= 0.5) {
          ImuData imu_at_image = last_imu;
          imu_at_image.timestamp = stereo.timestamp;
          estimator.predict(imu_at_image, dt_img);
          last_imu_time = stereo.timestamp;
        }

#ifdef EKF_VIO_WITH_RERUN
        const ImuState prior = estimator.state();
#endif  // EKF_VIO_WITH_RERUN
        estimator.update(features);
        const auto t3 = Clock::now();

        t_rectify_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        t_track_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
        t_update_us += std::chrono::duration<double, std::micro>(t3 - t2).count();
        t_total_us += std::chrono::duration<double, std::micro>(t3 - t0).count();

        ++stereo_count;
        const ImuState& s = estimator.state();
        write_logs(stereo.timestamp, s);
        const auto& p = s.T_wb.translation();
        const auto& q = s.T_wb.unit_quaternion();
        traj_out << std::fixed << std::setprecision(9) << stereo.timestamp << "," << p.x() << ","
                 << p.y() << "," << p.z() << "," << q.w() << "," << q.x() << "," << q.y() << ","
                 << q.z() << "\n";

#ifdef EKF_VIO_WITH_RERUN
        // ── Hand a copy of this frame to the Rerun thread ────────────────
        if (rerun_logger) {
          const auto ms = [](auto d) {
            return std::chrono::duration<double, std::milli>(d).count();
          };
          VioFrame frame;
          frame.timestamp = stereo.timestamp;
          frame.index = stereo_count;
          frame.prior = prior;
          frame.posterior = s;
          frame.covariance = estimator.imuCovariance();
          frame.clones.reserve(static_cast<std::size_t>(estimator.numClones()));
          for (int i = 0; i < estimator.numClones(); ++i)
            frame.clones.push_back(estimator.clonePose(i));
          // Landmark blocks follow the IMU (18) and the clones (6 each) in P
          const Eigen::Index landmark_start = ERR_DIM + (Eigen::Index{6} * estimator.numClones());
          frame.landmarks.reserve(static_cast<std::size_t>(estimator.numLandmarks()));
          for (int j = 0; j < estimator.numLandmarks(); ++j) {
            const Eigen::Index c = landmark_start + (Eigen::Index{3} * j);
            frame.landmarks.push_back({.position = estimator.landmarkPosition(j),
                                       .covariance = estimator.covariance().block<3, 3>(c, c)});
          }
          frame.update_stats = estimator.lastStats();
          frame.track_diagnostics = estimator.lastDiagnostics();
          frame.landmark_diagnostics = estimator.lastLandmarkDiagnostics();
          frame.features = features;
          frame.track_stats = tracker.lastStats();
          frame.point_diagnostics = tracker.lastDiagnostics();
          frame.ground_truth =
              interpolateGroundTruth(reader.groundTruth(), stereo.timestamp, kGtMaxGap);
          frame.left = rect_left;  // rectify() allocates new images every frame
          if (debug_mode) frame.right = rect_right;
          frame.rectify_ms = ms(t1 - t0);
          frame.track_ms = ms(t2 - t1);
          frame.update_ms = ms(t3 - t2);
          rerun_logger->push(std::move(frame));
        }
#endif  // EKF_VIO_WITH_RERUN

        if (stereo_count % 100 == 0) {
          log->info("Frame {:4d}  t={:.3f}  feat={}  pos=({:.3f}, {:.3f}, {:.3f})", stereo_count,
                    stereo.timestamp, features.size(), p.x(), p.y(), p.z());
          print_timing();
        }
      });

#ifdef EKF_VIO_WITH_RERUN
  if (rerun_logger) rerun_logger->stop();
#endif  // EKF_VIO_WITH_RERUN

  print_timing();

  const ImuState& s = estimator.state();
  const auto& p_final = s.T_wb.translation();
  if (!initialized) {
    log->error("Never initialised: no ground-truth sample within 50 ms of any stereo frame");
    return 1;
  }
  log->info("=== Done ===");
  log->info("Processed {} stereo frames, {} IMU samples", stereo_count, reader.numImu());
  log->info("Final pos: ({:.3f}, {:.3f}, {:.3f})", p_final.x(), p_final.y(), p_final.z());
  log->info("Trajectory saved to euroc_traj.csv");
  return 0;
}
