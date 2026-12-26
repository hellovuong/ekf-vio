// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/config.hpp"
#include "ekf_vio/types.hpp"

#include <opencv2/core.hpp>

namespace ekf_vio {

// Rectifies the images of a calibrated pinhole stereo pair.
class StereoRectifier {
 public:
  explicit StereoRectifier(const CameraConfig& config);

  void rectify(const cv::Mat& raw_left, const cv::Mat& raw_right, cv::Mat& rect_left,
               cv::Mat& rect_right) const;

  // The rectified pair; T_cam_imu includes the rectifying rotation of the left camera
  [[nodiscard]] const StereoCamera& camera() const { return camera_; }

 private:
  cv::Mat map1_left_, map2_left_;
  cv::Mat map1_right_, map2_right_;
  StereoCamera camera_;
};

}  // namespace ekf_vio
