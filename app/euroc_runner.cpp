// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "euroc_runner.hpp"

#include "ekf_vio/logging.hpp"
#include "ekf_vio/profiler.hpp"

#include <algorithm>
#include <future>
#include <iomanip>
#include <iterator>
#include <numbers>
#include <sstream>
#include <stdexcept>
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

// "equidistant pair, baseline 0.1010 m" or "equidistant camera"
std::string describe(const StereoRig& unit) {
  const char* model = unit.cam0.type() == CameraModel::Type::kRadtan ? "radtan" : "equidistant";
  if (!unit.has_right) return fmt::format("{} camera", model);
  return fmt::format("{} pair, baseline {:.4f} m", model, unit.T_c1_c0.translation().norm());
}

ImuMat initialCovariance(const InitialCovarianceConfig& c) {
  ImuVec variances;
  variances << Eigen::Vector3d::Constant(c.position), Eigen::Vector3d::Constant(c.velocity),
      Eigen::Vector3d::Constant(c.orientation), Eigen::Vector3d::Constant(c.gyro_bias),
      Eigen::Vector3d::Constant(c.accel_bias), Eigen::Vector3d::Constant(c.gyro_scale);
  return variances.asDiagonal();
}

}  // namespace

EurocRunner::EurocRunner(RunOptions options, const Config& config, const EurocReader& reader)
    : options_(std::move(options)),
      config_(config),
      reader_(reader),
      log_(get_logger()),
      rig_(config.camera.rig()),
      estimator_(rig_, config.estimator),
      motion_prior_(config.estimator.imu.gravity),
      sequencer_({.time_offset = [this] { return estimator_.timeOffset(); },
                  .predict =
                      [this](const ImuData& imu, double dt) {
                        const auto begin = Clock::now();
                        estimator_.predict(imu, dt);
                        totals_.predict += Clock::now() - begin;
                        motion_prior_.onFilterTime(imu.timestamp);
                      },
                  .update =
                      [this](PendingFrame&& frame, double exposure_time) {
                        updateFilter(std::move(frame), exposure_time);
                      }}),
      trajectory_("euroc_traj.csv") {
  for (int i = 0; i < rig_.size(); ++i) {
    log_->info("Cameras: {}", describe(rig_.unit(i)));
    trackers_.emplace_back(rig_.unit(i), config.tracker, i, rig_.size());
  }
  if (config.estimator.map.max_points > 0) map_.emplace(config.map_search);
  trajectory_ << "# timestamp,px,py,pz,qw,qx,qy,qz\n";
  for (const AuxiliaryImuParams& imu : config.estimator.auxiliary_imus)
    auxiliary_.emplace_back(imu.noise);
  createInitializers();
  if (!options_.log_dir.empty()) {
    analysis_log_.emplace(options_.log_dir, estimator_);
    estimator_.setDiagnostics(true);
  }
  if (options_.rerun != RunOptions::Rerun::kOff) openRerun();
}

// With `mode: auto` both starts watch the same frames and readings, and the filter starts at the
// first window either of them accepts.  Without any, it starts from ground truth.
void EurocRunner::createInitializers() {
  using Mode = InitializationConfig::Mode;
  const InitializationConfig& init = config_.initialization;
  if (init.mode == Mode::kStatic || init.mode == Mode::kAuto) {
    StaticInitializer::Params params = init.at_rest;
    params.focal_px =
        rig_.unit(0).cam0.intrinsics()(0);  // pixels per radian at the image centre, both models
    static_init_.emplace(params);
    log_->info("Initialisation: from a {:.1f} s window at rest", params.window);
  }
  if (init.mode == Mode::kHeld) {
    held_init_.emplace(init.held);
    log_->info("Initialisation: from the IMU while the device is held still");
  }
  if (init.mode == Mode::kDynamic || init.mode == Mode::kAuto || !options_.init_eval.empty()) {
    // It takes its scale from stereo points, so it uses the first unit that is a pair
    const auto pair = std::ranges::find_if(rig_.units, &StereoRig::has_right);
    if (pair != rig_.units.end()) {
      dynamic_unit_ = static_cast<int>(pair - rig_.units.begin());
      dynamic_init_.emplace(init.in_motion, *pair, ImuState{});
      log_->info("Initialisation: from a {:.1f} s window in motion", init.in_motion.window);
    } else if (static_init_) {
      log_->warn("No start in motion: it needs a stereo pair");
    } else {
      throw std::runtime_error("the start in motion needs a stereo pair");
    }
  }
  if (!options_.init_eval.empty()) {
    start_log_.emplace(options_.init_eval);
    log_->info("Start evaluation: every attempt is written to {}, the filter does not run",
               options_.init_eval);
  }
}

bool EurocRunner::run() {
  reader_.replay([this](const ImuData& imu) { onImu(imu); },
                 [this](const CameraFrame& images) { onFrame(images); },
                 [this](std::size_t k, const ImuData& imu) { auxiliary_[k].add(imu); });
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
  if (!started_ && held_init_) held_init_->addImu(imu);
  sequencer_.pushImu(imu);
  if (!started_ && dynamic_init_) startInMotion(*dynamic_init_, previous, imu);
}

void EurocRunner::onFrame(const CameraFrame& images) {
  EASY_BLOCK("Frame", profiler::colors::Blue);
  if (std::ranges::any_of(images.images, &cv::Mat::empty)) return;
  if (!started_ && !static_init_ && !dynamic_init_ && !held_init_) {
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
  if (dynamic_init_) {
    std::vector<Feature> of_pair;
    std::ranges::copy_if(frame.features, std::back_inserter(of_pair),
                         [this](const Feature& f) { return f.unit == dynamic_unit_; });
    dynamic_init_->addFrame(frame.stamp, of_pair);
  }
  if (static_init_ && !start_log_) startAtRest(*static_init_, frame);
  if (held_init_ && !start_log_) startHeld(*held_init_, frame.stamp);
}

EurocRunner::PendingFrame EurocRunner::trackFrame(const CameraFrame& images) {
  EASY_FUNCTION(profiler::colors::Blue);
  const auto begin = Clock::now();
  PendingFrame frame;
  frame.stamp = images.timestamp;
  const bool calibrating = started_ && estimator_.calibrationDim() > 0;
  const Eigen::MatrixXd P_calib =
      calibrating ? estimator_.calibrationCovariance() : Eigen::MatrixXd();
  motion_prior_.setTemperatureReference(estimator_.temperatureReference());
  // Each camera is tracked in its own thread; the trackers share nothing
  std::vector<std::future<std::vector<Feature>>> tracked;
  std::vector<cv::Mat> lefts;
  auto image = images.images.begin();
  for (int i = 0; i < rig_.size(); ++i) {
    StereoTracker& tracker = trackers_[static_cast<std::size_t>(i)];
    // The matcher uses the current rig estimate and its left-right covariance; before the filter
    // starts, the calibrated rig
    if (calibrating) {
      const int s = estimator_.calibrationLayout().units[static_cast<std::size_t>(i)].theta_s;
      Eigen::Matrix<double, 6, 6> P_S = Eigen::Matrix<double, 6, 6>::Zero();
      if (s >= 0) P_S = P_calib.block<6, 6>(s, s);
      tracker.setRig(estimator_.rig(i), &P_S);
    }
    if (const auto prior =
            motion_prior_.prior(frame.stamp, estimator_.state(), estimator_.timeOffset(),
                                estimator_.rig(i).T_c0_i, 0.5 * std::abs(rig_.unit(i).readout)))
      tracker.setMotionPrior(prior->T_c1_c0, prior->dt, prior->rows0, prior->rows1);
    const cv::Mat left = *image++;
    const cv::Mat right = rig_.unit(i).has_right ? *image++ : cv::Mat();
    lefts.push_back(left);
    // The last one runs here, so a single camera needs no thread
    tracked.push_back(std::async(i + 1 < rig_.size() ? std::launch::async : std::launch::deferred,
                                 [&tracker, left, right] { return tracker.track(left, right); }));
  }
  tracked.back().wait();
  for (int i = 0; i < rig_.size(); ++i) {
    const auto index = static_cast<std::size_t>(i);
    const StereoTracker& tracker = trackers_[index];
    const auto features = tracked[index].get();
    if (map_) {
      frame.images.push_back(lefts[index]);
      frame.references.push_back(tracker.references());
    }
    frame.features.insert(frame.features.end(), features.begin(), features.end());

    const auto& stats = tracker.lastStats();
    ++totals_.views;
    totals_.prior_views += stats.prior_used ? 1 : 0;
    totals_.ransac_fallbacks += stats.gate_fallback ? 1 : 0;
    totals_.lk_fallbacks += stats.lk_fallback;
  }
  motion_prior_.onTracked(frame.stamp);
  frame.track_stats = trackers_.front().lastStats();
  frame.point_diagnostics = trackers_.front().lastDiagnostics();
  frame.track = Clock::now() - begin;

  ++totals_.tracked_frames;
  totals_.features += std::ssize(frame.features);
  totals_.stereo_features += std::ranges::count_if(frame.features, &Feature::stereo);

  if (options_.rerun != RunOptions::Rerun::kOff) {
    // The viewer shows the first unit
    frame.left = images.images[0];
    if (options_.debug && rig_.unit(0).has_right) frame.right = images.images[1];
  }
  return frame;
}

// The auxiliary IMUs over the time since the last frame.  Their readings are there, because the
// sequencer holds the frames back.
void EurocRunner::updateAuxiliary(double exposure_time) {
  if (auxiliary_.empty()) return;
  std::vector<std::optional<AuxiliaryInterval>> intervals;
  for (std::size_t k = 0; k < auxiliary_.size(); ++k) {
    const AuxiliaryImuState& state = estimator_.auxiliaryState(static_cast<int>(k));
    intervals.push_back(auxiliary_[k].between(auxiliary_from_, exposure_time, state));
    auxiliary_[k].dropBefore(exposure_time, state);
  }
  estimator_.updateAuxiliary(intervals);
  auxiliary_from_ = exposure_time;
}

// The filter state, and so every pose written here, is at the exposure time (image stamp +
// estimated time offset), not at the image stamp.
void EurocRunner::updateFilter(PendingFrame&& frame, double exposure_time) {
  EASY_FUNCTION(profiler::colors::Green);
  const auto begin = Clock::now();
  updateAuxiliary(exposure_time);
  const ImuState prior = estimator_.state();
  RowMotion rows;
  if (const double half = estimator_.halfReadout(); half > 0.0)
    rows = motion_prior_.rowMotion(prior, exposure_time, half).value_or(RowMotion());
  if (map_) {
    const auto search = Clock::now();
    const SchmidtMsckf::MapMatches matches = map_->find(estimator_, frame.images, rows);
    totals_.map_search += Clock::now() - search;
    estimator_.update(frame.features, std::move(rows), matches);
    map_->update(estimator_, frame.references);
  } else {
    estimator_.update(frame.features, std::move(rows));
  }
  const ImuState& state = estimator_.state();
  motion_prior_.onUpdate(frame.stamp, exposure_time, state.T_wb);
  const Milliseconds elapsed = Clock::now() - begin;

  ++totals_.updates;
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

void EurocRunner::startFilter(const ImuState& x0, const ImuMat& P0, double stamp,
                              const ImuData& reading) {
  estimator_.initialize(x0, P0);
  sequencer_.start(stamp, reading);
  motion_prior_.onFilterTime(stamp);
  auxiliary_from_ = stamp;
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

void EurocRunner::startHeld(const HeldInitializer& initializer, double stamp) {
  const auto init = initializer.solve();
  if (!init) return;
  const Eigen::Vector3d z = init->x0.T_wb.so3().inverse() * Eigen::Vector3d::UnitZ();
  log_->info(
      "Held start at t={:.6f}s: gravity axis in body [{:.4f}, {:.4f}, {:.4f}], tilt sigma {:.2f} "
      "deg",
      stamp, z.x(), z.y(), z.z(), init->tilt_sigma * kRadToDeg);
  startFilter(init->x0, init->P0, stamp, last_imu_);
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
  options.camera = rig_.unit(0).cam0;
  options.T_cam_imu = rig_.unit(0).T_c0_i;
  options.gt_has_bias = std::ranges::any_of(reader_.groundTruth(), [](const GroundTruth& gt) {
    return !gt.b_g.isZero(0.0) || !gt.b_a.isZero(0.0);
  });
  rerun_.emplace(std::move(options));
  if (!rerun_->start()) throw std::runtime_error("cannot start the Rerun logger");
  trackers_.front().setDiagnostics(options_.debug);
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
  const auto other_unit = [](const auto& x) { return x.unit != 0; };  // the images are of unit 0
  std::erase_if(f.features, other_unit);
  std::erase_if(f.track_diagnostics, other_unit);
  std::erase_if(f.landmark_diagnostics, other_unit);
  f.track_stats = frame.track_stats;
  f.point_diagnostics = std::move(frame.point_diagnostics);
  f.ground_truth = interpolateGroundTruth(reader_.groundTruth(), exposure_time, kGtMaxGap);
  f.left = frame.left;
  f.right = frame.right;
  f.track_ms = frame.track.count();
  f.update_ms = update.count();
  rerun_->push(std::move(f));
}
#else
void EurocRunner::openRerun() {}
void EurocRunner::showFrame(PendingFrame&& /*frame*/, double /*exposure_time*/,
                            const ImuState& /*prior*/, Milliseconds /*update*/) {}
#endif  // EKF_VIO_WITH_RERUN

void EurocRunner::logTiming() const {
  if (totals_.updates == 0) return;
  const double n = totals_.updates;
  const double total = (totals_.track + totals_.predict + totals_.update).count() / n;
  log_->info("── Timing ({} frames) ──────────────────────────────────", totals_.updates);
  log_->info("  Track   : {:6.2f} ms/frame", totals_.track.count() / n);
  log_->info("  Predict : {:6.2f} ms/frame", totals_.predict.count() / n);
  log_->info("  Update  : {:6.2f} ms/frame", totals_.update.count() / n);
  log_->info("  Total   : {:6.2f} ms/frame  →  {:.1f} Hz", total, 1e3 / total);
}

void EurocRunner::logAuxiliary() const {
  for (int k = 0; k < estimator_.numAuxiliary(); ++k) {
    const auto& s = estimator_.auxiliaryStats(k);
    log_->info("Auxiliary IMU {}: {} updates, {} rejected, {} without readings, NIS/dof {:.2f}",
               config_.auxiliary_imus[static_cast<std::size_t>(k)], s.accepted, s.rejected,
               s.missing, s.accepted > 0 ? s.nis_sum / (9.0 * s.accepted) : 0.0);
  }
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
    if (!static_init_ && !dynamic_init_ && !held_init_) {
      log_->error("Never initialised: no ground-truth sample within 50 ms of any frame");
    }
    if (held_init_) {
      log_->error("Never initialised: the device was not held still");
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
        "Motion prior: {} of {} frames, RANSAC fallback in {}, {} points tracked again without "
        "it{}",
        totals_.prior_views, totals_.views, totals_.ransac_fallbacks, totals_.lk_fallbacks,
        rig_.size() > 1 ? " (summed over the camera units)" : "");
  }
  logAuxiliary();
  if (map_) {
    const LiveMap::Stats& m = map_->stats();
    log_->info(
        "Live map: {} searches, {} matches, {} after a break, {} in another camera than the "
        "first one, {:.2f} ms/frame for the search",
        m.tried, m.found, m.after_break, m.other_camera,
        totals_.map_search.count() / std::max(totals_.updates, 1));
  }
  const auto& p = estimator_.state().T_wb.translation();
  log_->info("Processed {} frames, {} IMU samples", totals_.updates, reader_.numImu());
  log_->info("Final pos: ({:.3f}, {:.3f}, {:.3f})", p.x(), p.y(), p.z());
  log_->info("Trajectory saved to euroc_traj.csv");
  if (estimator_.calibrationDim() > 0 || estimator_.imuIntrinsicsDim() > 0 ||
      estimator_.numAuxiliary() > 0) {
    const std::string path =
        (options_.log_dir.empty() ? "" : options_.log_dir + "/") + "calibration.yaml";
    writeCalibration(path, estimator_);
    log_->info("Calibration saved to {}: t_d = {:.3f} ms", path, estimator_.timeOffset() * 1e3);
  }
  return true;
}

}  // namespace ekf_vio
