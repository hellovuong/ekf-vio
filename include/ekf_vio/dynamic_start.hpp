// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/dynamic_initializer.hpp"
#include "ekf_vio/imu_preintegration.hpp"
#include "ekf_vio/stereo_window.hpp"
#include "ekf_vio/vi_window.hpp"

#include <deque>
#include <optional>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  DynamicStart — the first state of the filter from a window in motion.
//
//  Keeps the last `window` seconds of tracked frames and IMU readings.  Once the window is
//  full, every `retry_every` frames:
//    1. StereoWindow: the pose of every frame relative to the first, from the tracks alone
//    2. ImuPreintegrator: the readings between consecutive frames
//    3. DynamicInitializer: velocities, gravity and biases with those poses held fixed.
//       Refuses gross cases (gravity magnitude); its result is the start of
//    4. VisualInertialWindow: poses, velocities, gravity, biases and landmarks together,
//       which gives the state and P0 at the last frame.
//  The camera and IMU clocks are taken as aligned (a time offset of a few ms moves the
//  velocity by a·t_d and is left to the filter).
// ===========================================================================
class DynamicStart {
 public:
  struct Params {
    double window = 2.0;          // s
    int retry_every = 4;          // frames between attempts once the window is full
    double max_frame_gap = 0.11;  // s; a longer gap between frames empties the window
    StereoWindow::Params vision;
    DynamicInitializer::Params solver;
    VisualInertialWindow::Params joint;
    // Pixel noise of the joint adjustment: the noise measured by StereoWindow on this window
    // (not below min_pixel_sigma) times this factor.  With factor 1 (white pixel noise of the
    // measured size) the predicted σ are 5 to 6 times too small on TUM-VI rooms 1 and 2: the
    // errors of tracked features are correlated over the frames, and the camera model has
    // errors of its own.  8 makes the predicted tilt and velocity σ match the errors against
    // motion capture (chosen on room 1, confirmed on room 2; docs/ekf_vio_math.md §11.3).
    double pixel_sigma_scale = 10.0;
    double min_pixel_sigma = 0.3;
    ImuPropagator::NoiseParams noise;
  };

  struct Attempt {
    double stamp = 0.0;  // of the last frame
    int frames = 0;
    bool vision_ok = false;
    bool imu_ok = false;    // the readings cover every interval
    bool start_ok = false;  // step 3 gave start values
    StereoWindow::Result vision;
    DynamicInitializer::Result init;     // step 3
    VisualInertialWindow::Result joint;  // step 4: the state and P0 to start the filter with
    [[nodiscard]] bool accepted() const {
      return vision_ok && imu_ok && start_ok &&
             joint.status == VisualInertialWindow::Status::kAccepted;
    }
  };

  DynamicStart(const Params& params, StereoRig rig, ImuState prior);

  // A frame is solved once the IMU readings have reached its stamp, so the attempt is made
  // in addImu (the first reading at or after the stamp of a frame that is due).
  std::optional<Attempt> addImu(const ImuData& imu);
  void addFrame(double stamp, const std::vector<Feature>& features);

 private:
  [[nodiscard]] Attempt attempt() const;

  Params params_;
  StereoRig rig_;
  ImuState prior_;
  std::deque<StereoWindow::Frame> frames_;
  std::vector<ImuData> imu_;
  int since_attempt_ = 0;
  bool due_ = false;  // the newest frame waits for the IMU to reach it
};

}  // namespace ekf_vio
