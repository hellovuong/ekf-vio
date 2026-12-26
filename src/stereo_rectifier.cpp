// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/stereo_rectifier.hpp"

#include "ekf_vio/logging.hpp"
#include "ekf_vio/profiler.hpp"

#include <Eigen/Dense>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>

namespace ekf_vio {

StereoRectifier::StereoRectifier(const CameraConfig& config) {
  const auto intrinsics = [](const CameraIntrinsics& c) {
    return cv::Matx33d(c.fx, 0.0, c.cx, 0.0, c.fy, c.cy, 0.0, 0.0, 1.0);
  };
  const cv::Matx33d K0 = intrinsics(config.cam0);
  const cv::Matx33d K1 = intrinsics(config.cam1);

  // T_{cam1<-cam0} = inv(T_BS1) * T_BS0
  const Eigen::Matrix4d T_rel = config.T_BS1.inverse() * config.T_BS0;
  cv::Mat R_rel;
  cv::Mat t_rel;
  cv::eigen2cv(Eigen::Matrix3d(T_rel.topLeftCorner<3, 3>()), R_rel);
  cv::eigen2cv(Eigen::Vector3d(T_rel.topRightCorner<3, 1>()), t_rel);

  const cv::Size size(config.image_width, config.image_height);
  cv::Mat R1;
  cv::Mat R2;
  cv::Mat P1;
  cv::Mat P2;
  cv::Mat Q;
  cv::stereoRectify(K0, config.cam0.distortion, K1, config.cam1.distortion, size, R_rel, t_rel, R1,
                    R2, P1, P2, Q, cv::CALIB_ZERO_DISPARITY, 0.0, size);
  cv::initUndistortRectifyMap(K0, config.cam0.distortion, R1, P1, size, CV_32FC1, map1_left_,
                              map2_left_);
  cv::initUndistortRectifyMap(K1, config.cam1.distortion, R2, P2, size, CV_32FC1, map1_right_,
                              map2_right_);

  camera_.fx = camera_.fy = P1.at<double>(0, 0);
  camera_.cx = P1.at<double>(0, 2);
  camera_.cy = P1.at<double>(1, 2);
  camera_.baseline = std::abs(P2.at<double>(0, 3)) / camera_.fx;

  // T_{rect_cam←imu} = R1 * T_BS0^{-1}
  Eigen::Matrix3d R_rect;
  cv::cv2eigen(R1, R_rect);
  Eigen::Matrix4d T_rect = Eigen::Matrix4d::Identity();
  T_rect.topLeftCorner<3, 3>() = R_rect;
  camera_.T_cam_imu = Sophus::SE3d(T_rect * config.T_BS0.inverse());

  get_logger()->info("Rectify: fx={:.1f} fy={:.1f} cx={:.1f} cy={:.1f} baseline={:.4f}m",
                     camera_.fx, camera_.fy, camera_.cx, camera_.cy, camera_.baseline);
}

void StereoRectifier::rectify(const cv::Mat& raw_left, const cv::Mat& raw_right, cv::Mat& rect_left,
                              cv::Mat& rect_right) const {
  EASY_FUNCTION(profiler::colors::Blue);
  cv::remap(raw_left, rect_left, map1_left_, map2_left_, cv::INTER_LINEAR);
  cv::remap(raw_right, rect_right, map1_right_, map2_right_, cv::INTER_LINEAR);
}

}  // namespace ekf_vio
