// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include "ekf_vio/camera_model.hpp"
#include "ekf_vio/guided_matcher.hpp"
#include "ekf_vio/types.hpp"

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  StereoTracker
//
//  Tracks features across:
//    (a) Temporal pairs : prev ↔ curr   Lucas-Kanade optical flow, from the motion prior's
//        prediction when there is one, then the epipolar gate or RANSAC
//    (b) Stereo pairs   : left ↔ right  rectified pair: ZNCC along the row;
//        fisheye pair (setRig): along the epipolar curve (guided_matcher.hpp)
//  and refills the empty cells of a grid with new corners in every frame.
//
//  Output: vector<Feature> with stereo pixel coords + triangulated 3-D point
// ===========================================================================
class StereoTracker {
 public:
  struct Params {
    int max_features = 300;
    int lk_win_size = 21;
    int lk_max_level = 3;        // pyramid levels
    double min_disparity = 1.0;  // pixels (reject degenerate stereo)
    double max_disparity = 200.0;
    int stereo_search_radius = 50;  // ZNCC 1-D search half-width (px) around left position
    double ransac_thresh_px = 1.5;  // for outlier rejection via E-matrix
    // Drop a temporal track whose patches in the two frames have a lower ZNCC (0 = off).  Optical
    // flow assumes constant brightness; an exposure step (I → a I + b) can move its minimum to
    // another place, where the ZNCC, which such a step does not change, is low.  0.5 is where the
    // noise of a patch equals its texture; a stricter score drops faint, distant points that hold
    // the heading (math doc §18).
    double min_flow_zncc = 0.5;
    // Fisheye mode (setRig): left-to-right matcher along the epipolar curve
    GuidedMatchParams guided;
    // Fisheye mode: a tracked feature without a right match (no range) searches the whole
    // epipolar curve only every stereo_retry_interval frames (new corners always do); in
    // between it stays a left-only observation.  1: every frame.
    int stereo_retry_interval = 1;
    double max_detect_theta = 1.45;  // rad from the optical axis, inside the image circle
    // Motion prior (setMotionPrior): optical flow starts at the predicted pixel with a smaller
    // window and fewer pyramid levels.  With `gate`, the epipolar-arc gate replaces the
    // essential-matrix RANSAC.  Without a prior the tracker runs as above.
    struct Prior {
      int lk_win_size = 15;
      int lk_max_level = 1;  // pyramid levels above the base
      // The threshold is multiplied by c², c = max(min cos θ of the two rays, 0.2) (edgeScale):
      // it down-weights fisheye edge tracks and is tighter than RANSAC there (math doc §19).
      bool gate = false;
      double gate_px = 1.0;           // gate at zero range [px]
      double gate_sigma_t = 0.003;    // m, translation error of the prior: + f λ σ_t
      double gate_sigma_td = 0.001;   // s, time-offset error: rotation error |ω| σ_td, + f |ω| σ_td
      double min_range = 0.3;         // m, nearest point the gate allows
      double min_inlier_ratio = 0.5;  // fewer tracks pass: RANSAC for this frame instead
      // Fewer tracks than this share of the previous ones survive the predicted flow and the
      // outlier test (a bad prior): all are tracked again from their previous pixels with the
      // full window and pyramid (lk_win_size, lk_max_level above) and tested with RANSAC; the
      // result with more inliers is kept.
      double min_tracked_ratio = 0.5;
    } prior;

    // Detection: every frame, the best corner (smaller gradient eigenvalue) of each empty cell, so
    // tracks stay spread over the image instead of bunching on the strongest texture.
    struct Grid {
      int cell = 24;              // cell size [px]
      int fast_threshold = 7;     // low, so that weak-texture cells get corners too
      int max_per_cell = 2;       // cap when cells are filled beyond one corner
      double min_distance = 8.0;  // [px] from every tracked or chosen corner
      // Fisheye mode: choose the corners by what they add to the information on the camera motion
      // (FeatureSelector) instead of the best corner per empty cell.  The caps above still hold.
      bool by_information = false;
    } grid;

    // Fisheye mode, with a motion prior: match a feature against the patch of the frame where it
    // was detected, warped for the predicted motion, instead of the previous frame's.  The error of
    // a track then does not add up from frame to frame.  Optical flow gets what fails (math doc
    // §21).
    struct Reference {
      bool enabled = false;
      double min_zncc = 0.85;  // lowest ZNCC of a match
      double max_shift = 3.0;  // px, farthest from the predicted pixel
    } reference;

    // Debug image saving (empty = disabled)
    // Saves debug_save_count frames starting at debug_save_start_frame:
    //   <dir>/flow_NNNN.png   — temporal LK flow (arrows prev→curr, blue = new detections)
    //   <dir>/stereo_NNNN.png — stereo match (left|right side-by-side with match lines)
    std::string debug_save_dir;      // empty = disabled
    int debug_save_start_frame = 0;  // first frame index to save
    int debug_save_count = 5;        // how many consecutive frames to save
  };

  explicit StereoTracker(StereoCamera cam, const Params& p);

  // -----------------------------------------------------------------------
  // Feed a new stereo pair.  Returns tracked + triangulated features.
  // Call this at camera rate.
  // -----------------------------------------------------------------------
  std::vector<Feature> track(const cv::Mat& img_left, const cv::Mat& img_right);

  // Counters of the last track() call.  Every point ends in exactly one bin:
  //   previous + detected = lk_lost + ransac_rejected + stereo_failed +
  //                         disparity_failed + depth_failed + output
  struct TrackStats {
    int previous = 0;            // points carried over from the previous frame
    int lk_lost = 0;             // temporal optical flow failed, or its patch does not match
    int ransac_rejected = 0;     // outliers: off the motion prior's epipolar arc, or RANSAC
    int detected = 0;            // new corners
    int stereo_failed = 0;       // no match in the right image
    int disparity_failed = 0;    // matched, disparity outside the limits
    int depth_failed = 0;        // triangulated depth outside the limits
    int output = 0;              // features returned
    int mono = 0;                // of those, seen by the left camera only (fisheye mode)
    bool prior_used = false;     // optical flow started at the motion prior's prediction
    bool gate_fallback = false;  // too few tracks passed the prior's gate: RANSAC was used
    int lk_fallback = 0;         // bad prior: tracks kept by the flow without it (0: not needed)
    int stereo_skipped = 0;      // tracks without a range not searched this frame (retry interval)
  };
  [[nodiscard]] const TrackStats& lastStats() const { return stats_; }

  // Fisheye mode (sensor model, stage 5): track on the raw images of `rig`, reject outliers on
  // rays, match left to right along the epipolar curve of the rig, and keep features without a
  // right match as left-only observations.  Call before each track() with the current estimate;
  // P_S is the covariance of [θ_S, p_S] (null: gate at its minimum).
  void setRig(const StereoRig& rig, const Eigen::Matrix<double, 6, 6>* P_S);

  // Motion of the left camera from the previous frame to the next one, T_{c1 c0}, over dt
  // seconds (dt > 0 adds the time-offset term |ω| σ_td to the gate, |ω| = ‖log R‖ / dt).  Used
  // by the next track() call only; set it before every call that has one.
  void setMotionPrior(const Sophus::SE3d& T_c1_c0, double dt = 0.0) {
    prior_ = T_c1_c0;
    prior_rate_ = dt > 0.0 ? T_c1_c0.so3().log().norm() / dt : 0.0;
  }

  // What happened to one point in the last track() call
  enum class PointOutcome : std::uint8_t {
    kTracked,
    kNew,
    kLkLost,
    kRansacOutlier,
    kStereoFailed,
    kDisparityFailed,
    kDepthFailed,
  };
  struct PointDiagnostic {
    int id = -1;           // feature id; -1 for a new corner that was not kept
    cv::Point2f previous;  // left pixel in the previous frame (= current for new corners)
    cv::Point2f current;   // left pixel in this frame (= previous if optical flow failed)
    PointOutcome outcome = PointOutcome::kTracked;
  };
  // Per-point diagnostics are off by default and do not affect the output.
  void setDiagnostics(bool enabled) { diagnostics_enabled_ = enabled; }
  [[nodiscard]] const std::vector<PointDiagnostic>& lastDiagnostics() const { return diagnostics_; }

 private:
  // Result of one optical-flow pass over prev_pts_
  struct Flow {
    std::vector<cv::Point2f> px;
    std::vector<uchar> ok;
  };
  // The previous points in the new frame (parallel to prev_pts_)
  struct TemporalTracks {
    std::vector<cv::Point2f> px;
    std::vector<uchar> flow_ok;  // optical flow converged
    std::vector<uchar> inlier;   // and the outlier test passed
  };
  // Left keypoints of this frame: tracked ones first, then new corners
  struct LeftPoints {
    std::vector<cv::Point2f> px;
    std::vector<int> ids;              // −1: new corner
    std::vector<cv::Point2f> origins;  // previous pixel (= px for new corners), for diagnostics
  };
  // What the motion prior says about the previous points
  struct Prediction {
    std::vector<cv::Point2f> px;
    std::vector<double> inv_range;        // the point's own, else the median of the frame
    std::vector<double> moved_inv_range;  // its own moved to the new frame; −1 if it has none
  };

  // The patch around a feature in the frame where it was first seen
  struct ReferencePatch {
    cv::Mat image;           // cut out of that frame
    Eigen::Vector2d center;  // of the feature, in `image`
    Eigen::Vector2d px;      // and in the frame
    double inv_range = 0.0;  // 1/m along its ray there, 0: unknown
    Sophus::SE3d T_cur_ref;  // left camera, newest frame ← that frame
  };

  // The steps of track()
  // `found`: 1 where `start` is already the match, so no flow is needed
  [[nodiscard]] Flow opticalFlow(const CameraModel& cam, std::vector<cv::Point2f> start, int window,
                                 int levels, const std::vector<uchar>& found = {}) const;
  // Match the reference patch of a feature near px.  On success px is the match.
  static bool matchReference(const CameraModel& cam, const ReferencePatch& ref, const cv::Mat& img,
                             double min_zncc, double max_shift, Eigen::Vector2d& px);
  // Match the features with a reference patch from their predicted pixels; returns 1 for each match
  std::vector<uchar> matchReferences(const CameraModel& cam, const Sophus::SE3d& prior,
                                     std::vector<cv::Point2f>& px);
  // Move the points that optical flow tracked (ok, not found) onto their reference patches
  void refineOnReferences(const CameraModel& cam, const Sophus::SE3d& prior,
                          const std::vector<uchar>& found, const std::vector<uchar>& ok,
                          std::vector<cv::Point2f>& px);
  // Move the patches of the points still on them to this frame; forget the others
  void carryReferences(const std::optional<Sophus::SE3d>& prior, const LeftPoints& points);
  void addReferences(const cv::Mat& img, const std::vector<Feature>& features);
  TemporalTracks trackTemporal(const cv::Size& size, const std::optional<Sophus::SE3d>& prior);
  LeftPoints keepTracked(const TemporalTracks& tracks);
  [[nodiscard]] std::vector<cv::Point2f> detectGrid(const cv::Mat& img,
                                                    const LeftPoints& points) const;
  std::vector<Feature> matchRectified(const cv::Mat& left, const cv::Mat& right,
                                      const LeftPoints& points);
  std::vector<Feature> matchFisheye(const StereoRig& rig, const cv::Mat& left, const cv::Mat& right,
                                    const LeftPoints& points);

  // Stereo match via Zero-mean Normalized Cross-Correlation (ZNCC) patch matching.
  //
  // Exploits rectified stereo geometry: the right-image correspondent of a left
  // point (u_L, v_L) lies on the same row (v_R = v_L) at a disparity
  // d = u_L - u_R ∈ [min_disparity, max_disparity].  The search is therefore
  // strictly 1-D.
  //
  // Algorithm per feature:
  //   1. Extract an 11×11 patch centred on (u_L, v_L) from the left image.
  //   2. Build a 1-row search strip in the right image spanning
  //      [u_L - stereo_search_radius, u_L] on the same row. The right feature is assumed to be near
  //      the same x-position as the left (small-to-moderate disparity).  This
  //      keeps the strip tight (~50 px vs ~200 px), reducing both runtime and
  //      false-match probability.
  //   3. Run cv::matchTemplate(TM_CCOEFF_NORMED) across the strip — equivalent
  //      to ZNCC.  Score ∈ [-1, 1]; subtracting per-patch means makes it
  //      invariant to per-camera gain/exposure differences (unlike plain SAD).
  //   4. Accept the best candidate only if its NCC score ≥ 0.85.
  //   5. Apply parabolic sub-pixel refinement on the NCC response curve around
  //      the peak, achieving sub-pixel disparity accuracy.
  //   6. Refine the match in two dimensions with Lucas-Kanade (one pyramid level), which
  //      measures v_r and removes the bias of the parabola.
  void matchZncc(const cv::Mat& left, const cv::Mat& right,
                 const std::vector<cv::Point2f>& left_pts, std::vector<cv::Point2f>& right_pts,
                 std::vector<uchar>& status) const;

  // Triangulate from stereo (assuming rectified cameras)
  [[nodiscard]] Eigen::Vector3d triangulate(double u_l, double v_l, double u_r) const;

  [[nodiscard]] Prediction predictWithPrior(const CameraModel& cam, const Sophus::SE3d& T) const;
  // Reject tracks whose ray is off the prior's epipolar arc.  Returns the number that passed.
  int gateWithPrior(const CameraModel& cam, const Sophus::SE3d& T,
                    const std::vector<cv::Point2f>& curr, const std::vector<double>& lambdas,
                    std::vector<uchar>& status) const;
  // Left camera: the rig's, or the rectified pinhole of cam_
  [[nodiscard]] CameraModel leftCamera(const cv::Size& size) const;

  // Essential-matrix RANSAC, on pixels or (fisheye mode) on normalised rays
  void rejectOutliers(const std::vector<cv::Point2f>& prev, const std::vector<cv::Point2f>& curr,
                      std::vector<uchar>& status) const;
  void rejectOutliersOnRays(const StereoRig& rig, const std::vector<cv::Point2f>& prev,
                            const std::vector<cv::Point2f>& curr, std::vector<uchar>& status) const;

  void record(int id, const cv::Point2f& previous, const cv::Point2f& current,
              PointOutcome outcome);
  [[nodiscard]] bool saveDebugImage() const;  // is this frame one of the debug frames?

  StereoCamera cam_;
  Params params_;
  cv::Ptr<cv::FastFeatureDetector> fast_detector_;

  // Previous frame.  Its pyramid is kept, so the next temporal flow does not build it again.
  std::vector<cv::Mat> prev_pyramid_;
  std::vector<cv::Mat> cur_pyramid_;
  std::optional<Sophus::SE3d> prior_;
  double prior_rate_ = 0.0;  // |ω| of the prior [rad/s], 0 if unknown
  std::vector<cv::Point2f> prev_pts_;
  std::vector<int> prev_ids_;  // persistent feature IDs (parallel to prev_pts_)
  int next_id_ = 0;
  TrackStats stats_;
  bool diagnostics_enabled_ = false;
  std::vector<PointDiagnostic> diagnostics_;
  std::unordered_map<int, double> inv_range_;  // feature id → inverse range [1/m] along its ray
  std::unordered_map<int, ReferencePatch> references_;  // by feature id
  std::unordered_set<int> on_reference_;  // features whose pixel in this frame is a reference match
  // Fisheye mode
  std::optional<StereoRig> rig_;
  std::optional<Eigen::Matrix<double, 6, 6>> P_S_;
  std::unordered_map<int, int> last_search_;  // feature id → frame of its last full stereo search
  std::vector<cv::Mat> right_pyramid_;        // right image, for the left-right refinement
  cv::Mat circle_mask_;                       // pixels within max_detect_theta
  int frame_count_ = 0;                       // track() calls; also indexes the debug images

  void saveFlowImage(const cv::Mat& img_left, const std::vector<cv::Point2f>& prev_pts,
                     const std::vector<cv::Point2f>& curr_pts,
                     const std::vector<uchar>& status_temporal,
                     const std::vector<cv::Point2f>& new_pts) const;

  void saveStereoImage(const cv::Mat& img_left, const cv::Mat& img_right,
                       const std::vector<cv::Point2f>& left_pts,
                       const std::vector<cv::Point2f>& right_pts,
                       const std::vector<uchar>& status_stereo) const;
};

}  // namespace ekf_vio
