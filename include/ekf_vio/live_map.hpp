// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/camera_model.hpp"
#include "ekf_vio/row_motion.hpp"
#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/stereo_tracker.hpp"

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <opencv2/core.hpp>

#include <unordered_map>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  LiveMap — finds the map points of the filter in new images (math doc §24).
//
//  The filter keeps long tracks as map points (SchmidtMsckf::MapParams): a position with its
//  covariance.  This class keeps what they look like: the first patch of each point and the camera
//  pose it was cut out at.  In every frame each point is projected into every camera with the
//  predicted pose, and its patch, warped for that view, is aligned with the image there.  So a
//  point is found again after a break, and in another camera than the one that saw it first.
//  Only rigs of single cameras are supported.
// ===========================================================================
class LiveMap {
 public:
  struct Params {
    double max_theta = 1.7;      // rad from the optical axis, where points are looked for
    double min_zncc = 0.85;      // of a match
    double search_radius = 6.0;  // px around the predicted pixel
    int max_misses = 45;         // frames in view without a match before a point is forgotten
    int max_retry_interval = 8;  // frames; a point that is not found is tried less and less often
  };

  // The first patches of the tracks of one camera (StereoTracker::references)
  using References = std::unordered_map<int, StereoTracker::ReferencePatch>;

  // Counters since the start
  struct Stats {
    long tried = 0;         // searches
    long found = 0;         // of those, matches
    long after_break = 0;   // of those, of points not seen in the last frames
    long other_camera = 0;  // of those, in another camera than the first one
  };

  explicit LiveMap(const Params& params) : params_(params) {}

  // Look for the points of `filter`, which is predicted to the exposure time of the images.
  // `images`: one per unit of the rig; `rows`: the body motion within the exposure.
  [[nodiscard]] SchmidtMsckf::MapMatches find(const SchmidtMsckf& filter,
                                              const std::vector<cv::Mat>& images,
                                              const RowMotion& rows);

  // After the update with those images: keep the patches of new points and drop those of points the
  // filter no longer has.  `references`: one per unit, of the same images.
  void update(const SchmidtMsckf& filter, const std::vector<References>& references);

  [[nodiscard]] const Stats& stats() const { return stats_; }

 private:
  struct Point {
    StereoTracker::ReferencePatch patch;
    int unit = 0;
    Sophus::SE3d T_w_c;  // camera pose of the patch
    int misses = 0;      // frames in view since the last match
    int wait = 0;        // frames in view until the next search
  };
  // Where a point should appear in a camera
  struct View {
    Eigen::Vector2d px;
    Sophus::SE3d T_w_c;  // at the exposure of its row
  };
  [[nodiscard]] bool project(const StereoRig& unit, const Sophus::SE3d& T_wb, const RowMotion& rows,
                             const Eigen::Vector3d& p_w, View& view) const;
  // Match the patch near view.px; the best place on success
  [[nodiscard]] bool match(const CameraModel& first, const CameraModel& cam, const Point& point,
                           const View& view, const Eigen::Vector3d& p_w, const cv::Mat& image,
                           Eigen::Vector2d& px) const;

  Params params_;
  std::unordered_map<int, Point> points_;  // by feature id
  Stats stats_;
};

}  // namespace ekf_vio
