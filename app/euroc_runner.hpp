// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/config.hpp"
#include "ekf_vio/dynamic_start.hpp"
#include "ekf_vio/euroc_reader.hpp"
#include "ekf_vio/motion_prior.hpp"
#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/sequencer.hpp"
#include "ekf_vio/static_initializer.hpp"
#include "ekf_vio/stereo_rectifier.hpp"
#include "ekf_vio/stereo_tracker.hpp"

#include "analysis_log.hpp"
#include "run_options.hpp"
#ifdef EKF_VIO_WITH_RERUN
#include "rerun_logger.hpp"
#endif  // EKF_VIO_WITH_RERUN

#include <spdlog/logger.h>

#include <chrono>
#include <fstream>
#include <memory>
#include <optional>
#include <vector>

namespace ekf_vio {

// Runs the filter over one sequence and writes the trajectory (euroc_traj.csv) and the logs asked
// for in the options.
//
// Frames are tracked as they arrive (onStereo) and handed to the sequencer, which runs the filter
// update at the exposure time, image stamp + estimated time offset, between IMU samples
// (updateFilter).  Until the filter has started, the frames and readings go to the initialisers
// instead.
class EurocRunner {
 public:
  // `reader` holds the loaded sequence and must outlive the runner.  Throws std::runtime_error if
  // an output cannot be opened.
  EurocRunner(const RunOptions& options, const Config& config, const EurocReader& reader);

  // Replay the sequence.  Returns false if the filter never started.
  bool run();

 private:
  using Clock = std::chrono::steady_clock;
  using Milliseconds = std::chrono::duration<double, std::milli>;

  // A tracked frame that waits for the filter to reach its exposure time
  struct PendingFrame {
    double stamp = 0.0;
    std::vector<Feature> features;
    cv::Mat left;   // empty unless shown in Rerun
    cv::Mat right;  // empty unless shown in Rerun with --debug
    Milliseconds rectify{};
    Milliseconds track{};
    StereoTracker::TrackStats track_stats;
    std::vector<StereoTracker::PointDiagnostic> point_diagnostics;
  };

  void createInitializers();
  void applyDiagnosticSwitch();

  void onImu(const ImuData& imu);
  void onStereo(const StereoImages& images);
  // Front end: rectify (pinhole) or set the rig (fisheye), then track
  [[nodiscard]] PendingFrame trackFrame(const StereoImages& images);
  void updateFilter(PendingFrame&& frame, double exposure_time);

  // Initialisation: each starts the filter when it can.
  void startFromGroundTruth(double stamp);
  void startAtRest(StaticInitializer& initializer, const PendingFrame& frame);
  void startInMotion(DynamicStart& initializer, const ImuData& previous, const ImuData& imu);
  // The filter state is x0 at time `stamp`, where the IMU reads `reading`
  void startFilter(const ImuState& x0, const ImuMat& P0, double stamp, const ImuData& reading);

  void openRerun();
  void showFrame(PendingFrame&& frame, double exposure_time, const ImuState& prior,
                 Milliseconds update);
  void logTiming() const;
  [[nodiscard]] bool report() const;

  RunOptions options_;
  Config config_;
  const EurocReader& reader_;
  std::shared_ptr<spdlog::logger> log_;

  // Raw fisheye input (camera model equidistant) is not rectified: the rig is the calibrated pair
  // and the tracker matches left to right along its epipolar curve.
  std::optional<StereoRig> fisheye_rig_;
  std::optional<StereoRectifier> rectifier_;  // pinhole input
  StereoCamera camera_;

  SchmidtMsckf estimator_;
  StereoTracker tracker_;
  MotionPriorSource motion_prior_;
  Sequencer<PendingFrame> sequencer_;

  bool started_ = false;
  std::optional<StaticInitializer> static_init_;
  std::optional<DynamicStart> dynamic_init_;
  StaticInitializer::Status static_status_ = StaticInitializer::Status::kAccepted;  // last logged
  int dynamic_attempts_ = 0;
  ImuData last_imu_{};

  std::ofstream trajectory_;
  std::optional<AnalysisLog> analysis_log_;      // --log-dir
  std::optional<StartEvaluationLog> start_log_;  // --init-eval
#ifdef EKF_VIO_WITH_RERUN
  std::optional<RerunLogger> rerun_;
#endif  // EKF_VIO_WITH_RERUN

  // Totals for the summary
  struct {
    int updates = 0;
    Milliseconds rectify{};
    Milliseconds track{};
    Milliseconds update{};
    long tracked_frames = 0;
    long features = 0;
    long stereo_features = 0;
    long prior_frames = 0;      // tracked with a motion prior
    long ransac_fallbacks = 0;  // frames whose tracks did not pass the prior's gate
    long lk_fallbacks = 0;      // points tracked again without the prior
  } totals_;
};

}  // namespace ekf_vio
