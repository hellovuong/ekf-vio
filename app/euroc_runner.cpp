// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "euroc_runner.hpp"

#include "ekf_vio/logging.hpp"
#include "ekf_vio/profiler.hpp"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ekf_vio {

namespace {

constexpr double kRadToDeg = 180.0 / std::numbers::pi;

const char* statusName(DynamicInitializer::Status s) {
  using Status = DynamicInitializer::Status;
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
  std::unreachable();
}

const char* statusName(VisualInertialWindow::Status s) {
  using Status = VisualInertialWindow::Status;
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
  std::unreachable();
}

const char* statusName(StaticInitializer::Status s) {
  using Status = StaticInitializer::Status;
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

const char* attemptOutcome(const DynamicStart::Attempt& attempt) {
  if (!attempt.vision_ok) return "no visual poses";
  if (!attempt.imu_ok) return "IMU readings do not cover the window";
  if (!attempt.start_ok) return statusName(attempt.init.status);
  return statusName(attempt.joint.status);
}

std::optional<StereoRig> makeFisheyeRig(const CameraConfig& config) {
  if (config.cam0.model != "equidistant") return std::nullopt;
  const auto camera = [&](const CameraIntrinsics& c) {
    CameraModel::Intrinsics xi;
    xi << c.fx, c.fy, c.cx, c.cy, c.distortion[0], c.distortion[1], c.distortion[2],
        c.distortion[3];
    return CameraModel(CameraModel::Type::kEquidistant, xi, config.image_width,
                       config.image_height);
  };
  const auto pose = [](const Eigen::Matrix4d& T) {
    return Sophus::SE3d(Eigen::Quaterniond(T.topLeftCorner<3, 3>()).normalized(),
                        T.topRightCorner<3, 1>());
  };
  StereoRig rig;
  rig.cam0 = camera(config.cam0);
  rig.cam1 = camera(config.cam1);
  rig.T_c0_i = pose(config.T_BS0).inverse();
  rig.T_c1_c0 = pose(config.T_BS1).inverse() * pose(config.T_BS0);
  return rig;
}

// Pinhole view of the fisheye pair: its focal length and extrinsics, for the static start and the
// Rerun view.  The tracker does not project with it in fisheye mode.
StereoCamera nominalCamera(const StereoRig& rig) {
  const auto& xi = rig.cam0.intrinsics();
  return {.fx = xi(0),
          .fy = xi(1),
          .cx = xi(2),
          .cy = xi(3),
          .baseline = rig.T_c1_c0.translation().norm(),
          .T_cam_imu = rig.T_c0_i};
}

StereoTracker::Params trackerParams(const Config& config, bool debug) {
  StereoTracker::Params params = config.tracker;
  if (debug) {
    params.debug_save_dir = "debug_frames";
    get_logger()->debug("Tracker debug frames will be saved to: debug_frames/");
  }
  return params;
}

ImuMat initialCovariance(const InitialCovarianceConfig& c) {
  ImuVec variances;
  variances << Eigen::Vector3d::Constant(c.position), Eigen::Vector3d::Constant(c.velocity),
      Eigen::Vector3d::Constant(c.orientation), Eigen::Vector3d::Constant(c.gyro_bias),
      Eigen::Vector3d::Constant(c.accel_bias), Eigen::Vector3d::Constant(c.gyro_scale);
  return variances.asDiagonal();
}

}  // namespace

// ---------------------------------------------------------------------------
EurocRunner::EurocRunner(const RunOptions& options, const Config& config, const EurocReader& reader)
    : options_(options),
      config_(config),
      reader_(reader),
      log_(get_logger()),
      fisheye_rig_(makeFisheyeRig(config.camera)),
      rectifier_(fisheye_rig_ ? std::nullopt : std::make_optional<StereoRectifier>(config.camera)),
      camera_(fisheye_rig_ ? nominalCamera(*fisheye_rig_) : rectifier_->camera()),
      estimator_(fisheye_rig_ ? SchmidtMsckf(*fisheye_rig_, config.estimator)
                              : SchmidtMsckf(camera_, config.estimator)),
      tracker_(camera_, trackerParams(config, options.debug)),
      motion_prior_(config.estimator.imu.gravity),
      sequencer_({.time_offset = [this] { return estimator_.timeOffset(); },
                  .predict =
                      [this](const ImuData& imu, double dt) {
                        estimator_.predict(imu, dt);
                        motion_prior_.onFilterTime(imu.timestamp);
                      },
                  .update =
                      [this](PendingFrame&& frame, double exposure_time) {
                        updateFilter(std::move(frame), exposure_time);
                      }}),
      trajectory_("euroc_traj.csv") {
  if (fisheye_rig_) {
    log_->info("Raw fisheye input: equidistant pair, baseline {:.4f} m", camera_.baseline);
  }
  trajectory_ << "# timestamp,px,py,pz,qw,qx,qy,qz\n";
  createInitializers();
  if (!options_.log_dir.empty()) {
    analysis_log_.emplace(options_.log_dir, estimator_);
    estimator_.setDiagnostics(true);
    estimator_.setFejDiagnostics(true);
  }
  applyDiagnosticSwitch();
  if (options_.rerun != RunOptions::Rerun::kOff) openRerun();
}

// With `mode: auto` both starts watch the same frames and readings, and the filter starts at the
// first window either of them accepts.  Without any, it starts from ground truth.
void EurocRunner::createInitializers() {
  using Mode = InitializationConfig::Mode;
  const InitializationConfig& init = config_.initialization;
  if (init.mode == Mode::kStatic || init.mode == Mode::kAuto) {
    StaticInitializer::Params params = init.at_rest;
    params.focal_px = camera_.fx;  // pixels per radian at the image centre, both models
    static_init_.emplace(params);
    log_->info("Initialisation: from a {:.1f} s window at rest", params.window);
  }
  if (init.mode == Mode::kDynamic || init.mode == Mode::kAuto || !options_.init_eval.empty()) {
    dynamic_init_.emplace(init.in_motion, estimator_.priorRig(), ImuState{});
    log_->info("Initialisation: from a {:.1f} s window in motion", init.in_motion.window);
  }
  if (!options_.init_eval.empty()) {
    start_log_.emplace(options_.init_eval);
    log_->info("Start evaluation: every attempt is written to {}, the filter does not run",
               options_.init_eval);
  }
}

// Diagnostic switch, not a configuration option: EKF_VIO_DIAG_JACOBIANS=latest evaluates every
// Jacobian at the latest estimate (SchmidtMsckf::JacobianPoint::kLatest).
void EurocRunner::applyDiagnosticSwitch() {
  const char* value = std::getenv("EKF_VIO_DIAG_JACOBIANS");  // NOLINT(concurrency-mt-unsafe)
  if (value == nullptr || std::string_view(value) == "first") return;
  if (std::string_view(value) != "latest")
    throw std::runtime_error("EKF_VIO_DIAG_JACOBIANS must be first or latest");
  estimator_.setDiagnosticJacobians(SchmidtMsckf::JacobianPoint::kLatest);
  log_->warn("Diagnostic run: Jacobians at the latest estimates (EKF_VIO_DIAG_JACOBIANS)");
}

// ---------------------------------------------------------------------------
bool EurocRunner::run() {
  reader_.replay([this](const ImuData& imu) { onImu(imu); },
                 [this](const StereoImages& images) { onStereo(images); });
  sequencer_.finish();
#ifdef EKF_VIO_WITH_RERUN
  if (rerun_) rerun_->stop();
#endif  // EKF_VIO_WITH_RERUN
  return report();
}

void EurocRunner::onImu(const ImuData& imu) {
  const ImuData previous = std::exchange(last_imu_, imu);
  motion_prior_.addImu(imu);
  if (!started_ && static_init_) static_init_->addImu(imu);
  sequencer_.pushImu(imu);
  if (!started_ && dynamic_init_) startInMotion(*dynamic_init_, previous, imu);
}

void EurocRunner::onStereo(const StereoImages& images) {
  EASY_BLOCK("Frame", profiler::colors::Blue);
  if (images.left.empty() || images.right.empty()) return;
  if (!started_ && !static_init_ && !dynamic_init_) {
    startFromGroundTruth(images.timestamp);
    return;
  }

  // The tracker runs from the first frame and keeps its tracks through the initialisation
  PendingFrame frame = trackFrame(images);
  if (started_) {
    sequencer_.pushFrame(images.timestamp, std::move(frame));
    return;
  }
  // The window in motion is solved in startInMotion, once the readings have reached the frame
  if (dynamic_init_) dynamic_init_->addFrame(frame.stamp, frame.features);
  if (static_init_ && !start_log_) startAtRest(*static_init_, frame);
}

// ---------------------------------------------------------------------------
EurocRunner::PendingFrame EurocRunner::trackFrame(const StereoImages& images) {
  EASY_FUNCTION(profiler::colors::Blue);
  const auto begin = Clock::now();
  PendingFrame frame;
  frame.stamp = images.timestamp;
  if (fisheye_rig_) {
    frame.left = images.left;
    frame.right = images.right;
    // The matcher uses the current rig estimate and its left-right covariance; before the filter
    // starts, the calibrated rig
    if (started_ && estimator_.calibrationDim() > 0) {
      const Eigen::Matrix<double, 6, 6> P_S =
          estimator_.calibrationCovariance().block<6, 6>(msckf::kCalibThetaS, msckf::kCalibThetaS);
      tracker_.setRig(estimator_.rig(), &P_S);
    } else {
      tracker_.setRig(started_ ? estimator_.rig() : *fisheye_rig_, nullptr);
    }
  } else if (rectifier_) {
    rectifier_->rectify(images.left, images.right, frame.left, frame.right);
  }
  const auto rectified = Clock::now();

  if (config_.motion_prior) {
    motion_prior_.setTemperatureReference(estimator_.temperatureReference());
    if (const auto prior = motion_prior_.prior(frame.stamp, estimator_.state(),
                                               estimator_.timeOffset(), estimator_.rig().T_c0_i))
      tracker_.setMotionPrior(prior->T_c1_c0, prior->dt);
  }
  frame.features = tracker_.track(frame.left, frame.right);
  motion_prior_.onTracked(frame.stamp);
  frame.track_stats = tracker_.lastStats();
  frame.point_diagnostics = tracker_.lastDiagnostics();
  frame.rectify = rectified - begin;
  frame.track = Clock::now() - rectified;

  ++totals_.tracked_frames;
  totals_.features += std::ssize(frame.features);
  totals_.stereo_features += std::ranges::count_if(frame.features, &Feature::stereo);
  totals_.prior_frames += frame.track_stats.prior_used ? 1 : 0;
  totals_.ransac_fallbacks += frame.track_stats.gate_fallback ? 1 : 0;
  totals_.lk_fallbacks += frame.track_stats.lk_fallback;

  if (options_.rerun == RunOptions::Rerun::kOff) frame.left.release();
  if (options_.rerun == RunOptions::Rerun::kOff || !options_.debug) frame.right.release();
  return frame;
}

// The filter state, and so every pose written here, is at the exposure time (image stamp +
// estimated time offset), not at the image stamp.
void EurocRunner::updateFilter(PendingFrame&& frame, double exposure_time) {
  EASY_FUNCTION(profiler::colors::Green);
  const auto begin = Clock::now();
  const ImuState prior = estimator_.state();
  estimator_.update(frame.features);
  const ImuState& state = estimator_.state();
  motion_prior_.onUpdate(frame.stamp, exposure_time, state.T_wb);
  const Milliseconds elapsed = Clock::now() - begin;

  ++totals_.updates;
  totals_.rectify += frame.rectify;
  totals_.track += frame.track;
  totals_.update += elapsed;

  const auto& p = state.T_wb.translation();
  const auto& q = state.T_wb.unit_quaternion();
  if (analysis_log_) analysis_log_->write(exposure_time, estimator_);
  trajectory_ << std::fixed << std::setprecision(9) << exposure_time << "," << p.x() << "," << p.y()
              << "," << p.z() << "," << q.w() << "," << q.x() << "," << q.y() << "," << q.z()
              << "\n";
  if (totals_.updates % 100 == 0) {
    log_->info("Frame {:4d}  t={:.3f}  feat={}  pos=({:.3f}, {:.3f}, {:.3f})  t_d={:.2f} ms",
               totals_.updates, frame.stamp, frame.features.size(), p.x(), p.y(), p.z(),
               estimator_.timeOffset() * 1e3);
    logTiming();
  }
  showFrame(std::move(frame), exposure_time, prior, elapsed);
}

// ---------------------------------------------------------------------------
void EurocRunner::startFilter(const ImuState& x0, const ImuMat& P0, double stamp,
                              const ImuData& reading) {
  estimator_.initialize(x0, P0);
  sequencer_.start(stamp, reading);
  motion_prior_.onFilterTime(stamp);
  started_ = true;
}

void EurocRunner::startFromGroundTruth(double stamp) {
  // The ground truth often starts 1-2 s after the cameras: wait for a sample at a frame, a pose
  // from another time would be wrong.
  constexpr double kMaxDt = 0.05;  // s
  ImuState x0;
  if (const auto gt = reader_.closestGroundTruth(stamp, kMaxDt)) {
    x0.T_wb = Sophus::SE3d(Sophus::SO3d(gt->q), gt->p);
    x0.v = gt->v;
    x0.b_g = gt->b_g;
    x0.b_a = gt->b_a;
    log_->info("Using ground truth at t={:.6f}s (gt_t={:.6f}s)", stamp, gt->timestamp);
  } else if (reader_.groundTruth().empty()) {
    log_->info("No ground truth; starting at identity");
  } else {
    return;
  }
  // The state is at the stamp of this frame (the time offset is assumed small here)
  startFilter(x0, initialCovariance(config_.initial_covariance), stamp, last_imu_);
}

// The filter starts at the last frame of the first window in which neither the image nor the IMU
// means move.
void EurocRunner::startAtRest(StaticInitializer& initializer, const PendingFrame& frame) {
  const auto init = initializer.addFrame(frame.stamp, frame.features);
  const auto& m = initializer.measured();
  if (!init) {
    const auto status = initializer.status();
    log_->debug(
        "Static initialisation t={:.3f}: {} features, image {:.2f} px, gyro spread {:.4f} rad/s, "
        "accel spread {:.3f} m/s2, |a| {:.3f}",
        frame.stamp, m.features, m.image_motion, m.gyro_spread, m.accel_spread, m.accel_norm);
    if (std::exchange(static_status_, status) != status) {
      log_->info("Static initialisation at t={:.3f}s: {}", frame.stamp, statusName(status));
    }
    return;
  }
  const Eigen::Vector3d z = init->x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d& b_g = init->x0.b_g;
  log_->info(
      "Static initialisation at t={:.6f}s: gravity axis in body [{:.4f}, {:.4f}, {:.4f}], tilt "
      "sigma {:.2f} deg, b_g [{:.5f}, {:.5f}, {:.5f}] rad/s, median depth {:.1f} m, velocity "
      "sigma {:.3f} m/s",
      frame.stamp, z.x(), z.y(), z.z(), init->tilt_sigma * kRadToDeg, b_g.x(), b_g.y(), b_g.z(),
      m.median_depth, m.velocity_sigma);
  startFilter(init->x0, init->P0, frame.stamp, last_imu_);
}

// Every few frames the last window is solved for the velocity, the gravity direction and the
// biases.  The filter starts at the stamp of the last frame of the first accepted window.
void EurocRunner::startInMotion(DynamicStart& initializer, const ImuData& previous,
                                const ImuData& imu) {
  const auto begin = Clock::now();
  const auto attempt = initializer.addImu(imu);
  if (!attempt) return;
  const Milliseconds elapsed = Clock::now() - begin;
  ++dynamic_attempts_;
  if (start_log_) {
    start_log_->write(*attempt, elapsed.count());
    return;
  }
  const auto& r = attempt->joint;
  log_->info(
      "Dynamic initialisation t={:.3f}: {} ({} landmarks, {:.2f} px, fit per dof {:.2f}, "
      "|g| {:.3f}, tilt sigma {:.2f} deg, velocity sigma {:.3f} m/s, {:.0f} ms)",
      attempt->stamp, attemptOutcome(*attempt), attempt->vision.landmarks, r.pixel_rms,
      r.fit_per_dof, attempt->init.gravity_norm, r.tilt_sigma * kRadToDeg, r.velocity_sigma,
      elapsed.count());
  if (!attempt->accepted()) return;
  const auto& [v, b_g, b_a] = std::tie(r.x0.v, r.x0.b_g, r.x0.b_a);
  log_->info(
      "Dynamic initialisation at t={:.6f}s after {} attempts: v [{:.3f}, {:.3f}, {:.3f}] "
      "m/s, b_g [{:.5f}, {:.5f}, {:.5f}] rad/s, b_a [{:.3f}, {:.3f}, {:.3f}] m/s2",
      attempt->stamp, dynamic_attempts_, v.x(), v.y(), v.z(), b_g.x(), b_g.y(), b_g.z(), b_a.x(),
      b_a.y(), b_a.z());
  // The state is at the frame's stamp; the reading there lies between the last two samples
  const bool between = previous.timestamp > 0.0 && previous.timestamp <= attempt->stamp;
  startFilter(r.x0, r.P0, attempt->stamp,
              between ? ImuPreintegrator::interpolate(previous, imu, attempt->stamp) : imu);
}

// ---------------------------------------------------------------------------
#ifdef EKF_VIO_WITH_RERUN
void EurocRunner::openRerun() {
  RerunLogger::Options options;
  switch (options_.rerun) {
    case RunOptions::Rerun::kSave:
      options.sink = RerunLogger::Sink::kSave;
      options.target = options_.rerun_file;
      break;
    case RunOptions::Rerun::kSpawn:
      options.sink = RerunLogger::Sink::kSpawn;
      break;
    default:
      options.sink = RerunLogger::Sink::kConnect;
      options.target = options_.rerun_url;
  }
  options.layout_file = options_.rerun_layout;
  std::ostringstream config_text;
  config_text << std::ifstream(options_.config).rdbuf();
  options.config_text = config_text.str();
  options.camera = camera_;
  options.gt_has_bias = std::ranges::any_of(reader_.groundTruth(), [](const GroundTruth& gt) {
    return !gt.b_g.isZero(0.0) || !gt.b_a.isZero(0.0);
  });
  rerun_.emplace(std::move(options));
  if (!rerun_->start()) throw std::runtime_error("cannot start the Rerun logger");
  tracker_.setDiagnostics(options_.debug);
  estimator_.setDiagnostics(options_.debug || analysis_log_);
}

// Hand a copy of this frame to the Rerun thread
void EurocRunner::showFrame(PendingFrame&& frame, double exposure_time, const ImuState& prior,
                            Milliseconds update) {
  if (!rerun_) return;
  // TUM-VI ground truth is 20 Hz
  constexpr double kGtMaxGap = 0.06;  // s, longest gap to interpolate over
  EASY_FUNCTION(profiler::colors::Grey);
  VioFrame f;
  f.timestamp = exposure_time;
  f.index = totals_.updates;
  f.prior = prior;
  f.posterior = estimator_.state();
  f.covariance = estimator_.imuCovariance();
  for (int i = 0; i < estimator_.numClones(); ++i)
    f.clones.push_back(estimator_.clonePose(i));
  for (int j = 0; j < estimator_.numLandmarks(); ++j) {
    f.landmarks.push_back({.position = estimator_.landmarkPosition(j),
                           .covariance = estimator_.landmarkCovariance(j)});
  }
  f.update_stats = estimator_.lastStats();
  f.track_diagnostics = estimator_.lastDiagnostics();
  f.landmark_diagnostics = estimator_.lastLandmarkDiagnostics();
  f.features = std::move(frame.features);
  f.track_stats = frame.track_stats;
  f.point_diagnostics = std::move(frame.point_diagnostics);
  f.ground_truth = interpolateGroundTruth(reader_.groundTruth(), exposure_time, kGtMaxGap);
  f.left = frame.left;
  f.right = frame.right;
  f.rectify_ms = frame.rectify.count();
  f.track_ms = frame.track.count();
  f.update_ms = update.count();
  rerun_->push(std::move(f));
}
#else
void EurocRunner::openRerun() {}
void EurocRunner::showFrame(PendingFrame&& /*frame*/, double /*exposure_time*/,
                            const ImuState& /*prior*/, Milliseconds /*update*/) {}
#endif  // EKF_VIO_WITH_RERUN

// ---------------------------------------------------------------------------
void EurocRunner::logTiming() const {
  if (totals_.updates == 0) return;
  const double n = totals_.updates;
  const double total = (totals_.rectify + totals_.track + totals_.update).count() / n;
  log_->info("── Timing ({} frames) ──────────────────────────────────", totals_.updates);
  log_->info("  Rectify : {:6.2f} ms/frame", totals_.rectify.count() / n);
  log_->info("  Track   : {:6.2f} ms/frame", totals_.track.count() / n);
  log_->info("  Update  : {:6.2f} ms/frame", totals_.update.count() / n);
  log_->info("  Total   : {:6.2f} ms/frame  →  {:.1f} Hz", total, 1e3 / total);
}

bool EurocRunner::report() const {
  if (sequencer_.lateFrames() > 0) {
    log_->warn("{} frames were processed after their exposure time (time offset below -{} ms)",
               sequencer_.lateFrames(), 30);
  }
  if (sequencer_.skippedGaps() > 0) {
    log_->warn("{} IMU gaps over {} s were not integrated: the state jumped over them",
               sequencer_.skippedGaps(), Sequencer<PendingFrame>::kMaxImuGap);
  }
  logTiming();
  if (start_log_) {
    log_->info("Start evaluation: {} attempts written", dynamic_attempts_);
    return true;
  }
  if (!started_) {
    if (!static_init_ && !dynamic_init_) {
      log_->error("Never initialised: no ground-truth sample within 50 ms of any stereo frame");
    }
    if (static_init_) {
      log_->error("Never initialised: no window at rest (last reason: {})",
                  statusName(static_init_->status()));
    }
    if (dynamic_init_) {
      log_->error("Never initialised: no window in motion was accepted in {} attempts",
                  dynamic_attempts_);
    }
    return false;
  }

  log_->info("=== Done ===");
  if (totals_.tracked_frames > 0) {
    log_->info("Front end: {:.1f} features per frame, {:.1f} % with a right match",
               static_cast<double>(totals_.features) / static_cast<double>(totals_.tracked_frames),
               100.0 * static_cast<double>(totals_.stereo_features) /
                   static_cast<double>(std::max(totals_.features, 1L)));
    log_->info(
        "Motion prior: {} of {} frames, RANSAC fallback in {}, {} points tracked again without it",
        totals_.prior_frames, totals_.tracked_frames, totals_.ransac_fallbacks,
        totals_.lk_fallbacks);
  }
  const auto& p = estimator_.state().T_wb.translation();
  log_->info("Processed {} stereo frames, {} IMU samples", totals_.updates, reader_.numImu());
  log_->info("Final pos: ({:.3f}, {:.3f}, {:.3f})", p.x(), p.y(), p.z());
  log_->info("Trajectory saved to euroc_traj.csv");
  if (estimator_.calibrationDim() > 0 || estimator_.imuIntrinsicsDim() > 0) {
    const std::string path =
        (options_.log_dir.empty() ? "" : options_.log_dir + "/") + "calibration.yaml";
    writeCalibration(path, estimator_);
    log_->info("Calibration saved to {}: t_d = {:.3f} ms", path, estimator_.timeOffset() * 1e3);
  }
  return true;
}

}  // namespace ekf_vio
