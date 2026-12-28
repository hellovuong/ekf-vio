// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// ===========================================================================
//  RerunLogger — streams the state of the VIO pipeline to Rerun.
//
//  The VIO thread fills one VioFrame per stereo frame and calls push(); a
//  worker thread turns it into Rerun entities, so encoding and I/O do not
//  stall the estimator.  A VioFrame owns copies of everything it shows: the
//  worker never reads the estimator or the tracker.
//
//  Timelines:  stable_time (dataset time), frame (stereo frame number)
//  Entities:
//    world/{est,gt}_trajectory, world/clones, world/position_3sigma
//    world/landmarks, world/landmarks/sigma3   Schmidt landmarks with 3σ ellipsoids
//    world/stereo_points              tracker points of this frame
//    world/camera/left                pinhole + raw left image
//    world/camera/left/{trails,points,lost,tracks,landmarks}   2D overlays
//    right, right/{matches,disparity}                right image (debug)
//    plots/...                        time series, see scripts/rerun_layout.py
//    info/{config,legend}             static text
// ===========================================================================

#include "ekf_vio/euroc_reader.hpp"
#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/stereo_tracker.hpp"
#include "ekf_vio/types.hpp"

#include <opencv2/core.hpp>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <queue>
#include <rerun.hpp>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ekf_vio {

// Everything shown for one stereo frame
struct VioFrame {
  double timestamp = 0.0;
  std::int64_t index = 0;

  ImuState prior;      // before the visual update
  ImuState posterior;  // after it
  ImuMat covariance = ImuMat::Zero();
  std::vector<Sophus::SE3d> clones;
  struct Landmark {
    Eigen::Vector3d position;
    Eigen::Matrix3d covariance;
  };
  std::vector<Landmark> landmarks;
  SchmidtMsckf::UpdateStats update_stats;
  std::vector<SchmidtMsckf::TrackDiagnostic> track_diagnostics;        // debug only
  std::vector<SchmidtMsckf::LandmarkDiagnostic> landmark_diagnostics;  // debug only

  std::vector<Feature> features;
  StereoTracker::TrackStats track_stats;
  std::vector<StereoTracker::PointDiagnostic> point_diagnostics;  // debug only

  std::optional<GroundTruth> ground_truth;

  cv::Mat left;   // raw, grayscale (reference-counted, not modified)
  cv::Mat right;  // debug only

  double track_ms = 0.0;
  double update_ms = 0.0;
};

// Ground truth at time t, interpolated between the two samples around it.
// Empty if t is outside the ground truth or those samples are more than
// max_gap seconds apart.
std::optional<GroundTruth> interpolateGroundTruth(const std::vector<GroundTruth>& samples, double t,
                                                  double max_gap);

class RerunLogger {
 public:
  enum class Sink : std::uint8_t { kConnect, kSpawn, kSave };
  struct Options {
    Sink sink = Sink::kConnect;
    std::string target;       // viewer URL (kConnect) or file (kSave)
    std::string layout_file;  // .rbl written by scripts/rerun_layout.py; empty = none
    std::string config_text;  // shown as is
    CameraModel camera;       // left; the viewer shows it without its distortion
    Sophus::SE3d T_cam_imu;
    bool gt_has_bias = false;
  };

  explicit RerunLogger(Options options);
  ~RerunLogger();
  RerunLogger(const RerunLogger&) = delete;
  RerunLogger& operator=(const RerunLogger&) = delete;
  RerunLogger(RerunLogger&&) = delete;
  RerunLogger& operator=(RerunLogger&&) = delete;

  // Open the sink and start the worker.  Returns false on failure (logged).
  bool start();
  // Queue one frame.  When the queue is full, a file sink waits (the recording
  // is complete) and a live sink drops the frame (plots/dropped_frames).
  void push(VioFrame frame);
  // Log what is queued, then stop the worker.
  void stop();

 private:
  void run();
  void logStatic();
  void logFrame(const VioFrame& f);
  void logWorld(const VioFrame& f);
  void logLandmarks(const VioFrame& f);
  void logImages(const VioFrame& f);
  void logPointOutcomes(const VioFrame& f);
  void logTrackOutcomes(const VioFrame& f);
  void logLandmarkOutcomes(const VioFrame& f);
  void logFilterPlots(const VioFrame& f);
  void logCounters(const VioFrame& f);

  Options options_;
  rerun::RecordingStream rec_;

  std::mutex mutex_;
  std::condition_variable not_empty_;
  std::condition_variable not_full_;
  std::queue<VioFrame> queue_;  // guarded by mutex_
  std::int64_t dropped_ = 0;    // guarded by mutex_
  bool stopping_ = false;       // guarded by mutex_
  std::thread worker_;

  // Worker-thread state
  std::optional<Eigen::Vector3d> last_est_;
  std::optional<Eigen::Vector3d> last_gt_;
  struct Trail {
    std::deque<cv::Point2f> points;  // newest last, at most kTrailLength
    int age = 0;                     // frames tracked
  };
  std::unordered_map<int, Trail> trails_;
};

}  // namespace ekf_vio
