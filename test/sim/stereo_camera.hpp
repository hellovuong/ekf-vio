// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/camera_model.hpp"

#include <sophus/se3.hpp>

namespace ekf_vio::sim {

// An ideal stereo pair for tests: two equal pinhole cameras without distortion, the right one
// `baseline` metres along the x axis of the left one.  A point at depth z then has the disparity
// u_l − u_r = fx baseline / z and v_l = v_r.
struct StereoCamera {
  double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
  double baseline = 0.0;   // m
  Sophus::SE3d T_cam_imu;  // left camera ← IMU
  int width = 0;           // image size, for the tests that use images
  int height = 0;

  // NOLINTNEXTLINE(google-explicit-constructor): it is the rig, in the numbers the tests use
  operator StereoRig() const {
    return StereoRig::rectified(fx, fy, cx, cy, baseline, T_cam_imu, width, height);
  }
};

}  // namespace ekf_vio::sim
