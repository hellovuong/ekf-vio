// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/stereo_tracker.hpp"

#include "ekf_vio/feature_selector.hpp"
#include "ekf_vio/logging.hpp"
#include "ekf_vio/motion_prior.hpp"
#include "ekf_vio/patch_aligner.hpp"
#include "ekf_vio/profiler.hpp"

#include <spdlog/common.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <filesystem>
#include <format>
#include <ranges>
#include <utility>

namespace ekf_vio {

namespace {
// Points that passed: a status vector holds 1 for each of them
int countOk(const std::vector<uchar>& status) {
  return static_cast<int>(std::ranges::count_if(status, [](uchar s) { return s != 0; }));
}

// ZNCC of the patches around p in `a` and q in `b`; -1 if one of them is flat
double patchZncc(const cv::Mat& a, const cv::Point2f& p, const cv::Mat& b, const cv::Point2f& q) {
  constexpr int kPatch = 15;
  cv::Mat pa;
  cv::Mat pb;
  cv::getRectSubPix(a, cv::Size(kPatch, kPatch), p, pa, CV_32F);
  cv::getRectSubPix(b, cv::Size(kPatch, kPatch), q, pb, CV_32F);
  pa -= cv::mean(pa)[0];
  pb -= cv::mean(pb)[0];
  const double na = cv::norm(pa);
  const double nb = cv::norm(pb);
  if (na < 1e-3 * kPatch || nb < 1e-3 * kPatch) return -1.0;
  return pa.dot(pb) / (na * nb);
}
}  // namespace

// ---------------------------------------------------------------------------
StereoTracker::StereoTracker(StereoCamera cam, const Params& p)
    : cam_(std::move(cam)),
      params_(p),
      fast_detector_(cv::FastFeatureDetector::create(p.grid.fast_threshold)) {}

// ---------------------------------------------------------------------------
std::vector<Feature> StereoTracker::track(const cv::Mat& img_left, const cv::Mat& img_right) {
  EASY_FUNCTION(profiler::colors::Blue);
  stats_ = TrackStats{};
  diagnostics_.clear();
  stats_.previous = static_cast<int>(prev_pts_.size());

  {
    // The pyramid of this image serves the optical flow now and as the previous one next frame
    EASY_BLOCK("Left pyramid", profiler::colors::Blue);
    cv::buildOpticalFlowPyramid(img_left, cur_pyramid_,
                                cv::Size(params_.lk_win_size, params_.lk_win_size),
                                params_.lk_max_level);
  }

  // Left image: the points of the previous frame, then new corners where they are missing
  const std::optional<Sophus::SE3d> prior = std::exchange(prior_, std::nullopt);
  TemporalTracks tracks;
  if (!prev_pyramid_.empty() && !prev_pts_.empty()) tracks = trackTemporal(img_left.size(), prior);
  LeftPoints points = keepTracked(tracks);
  carryReferences(prior, points);
  const std::vector<cv::Point2f> corners = detectGrid(img_left, points);
  stats_.detected = static_cast<int>(corners.size());
  get_logger()->debug("[Tracker] grid detect: {} new features (tracked={})", corners.size(),
                      points.px.size());
  if (saveDebugImage()) saveFlowImage(img_left, prev_pts_, tracks.px, tracks.inlier, corners);
  for (const auto& c : corners) {
    points.px.push_back(c);
    points.ids.push_back(-1);  // numbered when the feature is kept
    points.origins.push_back(c);
  }

  // Right image
  std::vector<Feature> features = rig_ ? matchFisheye(*rig_, img_left, img_right, points)
                                       : matchRectified(img_left, img_right, points);
  stats_.output = static_cast<int>(features.size());

  if (rig_ && params_.reference.enabled) addReferences(img_left, features);

  std::swap(prev_pyramid_, cur_pyramid_);
  prev_pts_.clear();
  prev_ids_.clear();
  for (const auto& f : features) {
    prev_pts_.emplace_back(static_cast<float>(f.u_l), static_cast<float>(f.v_l));
    prev_ids_.push_back(f.id);
  }
  ++frame_count_;
  return features;
}

void StereoTracker::record(int id, const cv::Point2f& previous, const cv::Point2f& current,
                           PointOutcome outcome) {
  if (!diagnostics_enabled_) return;
  diagnostics_.push_back({.id = id, .previous = previous, .current = current, .outcome = outcome});
}

bool StereoTracker::saveDebugImage() const {
  const int rel = frame_count_ - params_.debug_save_start_frame;
  return !params_.debug_save_dir.empty() && rel >= 0 && rel < params_.debug_save_count;
}

// ---------------------------------------------------------------------------
// Lucas-Kanade from the previous frame, starting at `start` (the previous pixels if empty)
StereoTracker::Flow StereoTracker::opticalFlow(const CameraModel& cam,
                                               std::vector<cv::Point2f> start, int window,
                                               int levels, const std::vector<uchar>& found) const {
  EASY_FUNCTION(profiler::colors::Blue);
  Flow out{.px = std::move(start), .ok = {}};
  const auto isFound = [&](std::size_t i) { return !found.empty() && found[i] != 0; };
  const int flags = out.px.empty() ? 0 : cv::OPTFLOW_USE_INITIAL_FLOW;
  const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
  std::vector<float> err;
  if (found.empty()) {
    cv::calcOpticalFlowPyrLK(prev_pyramid_, cur_pyramid_, prev_pts_, out.px, out.ok, err,
                             cv::Size(window, window), levels, criteria, flags);
  } else {
    std::vector<cv::Point2f> from;
    std::vector<cv::Point2f> to;
    std::vector<uchar> ok;
    for (std::size_t i = 0; i < prev_pts_.size(); ++i) {
      if (isFound(i)) continue;
      from.push_back(prev_pts_[i]);
      to.push_back(out.px[i]);
    }
    if (!from.empty()) {
      cv::calcOpticalFlowPyrLK(prev_pyramid_, cur_pyramid_, from, to, ok, err,
                               cv::Size(window, window), levels, criteria, flags);
    }
    out.ok.assign(prev_pts_.size(), 1);
    for (std::size_t i = 0, k = 0; i < prev_pts_.size(); ++i) {
      if (isFound(i)) continue;
      out.px[i] = to[k];
      out.ok[i] = ok[k++];
    }
  }
  // Whatever the flow status says, a point is lost if it left the image, or if its patch no longer
  // matches: the flow may converge to a wrong place, above all when the exposure changes
  EASY_BLOCK("Check patches", profiler::colors::Blue);
  for (std::size_t i = 0; i < prev_pts_.size(); ++i) {
    const cv::Point2f& prev = prev_pts_[i];
    const cv::Point2f& p = out.px[i];
    if (out.ok[i] == 0 || isFound(i)) continue;
    const bool matches =
        cam.inImage(Eigen::Vector2d(p.x, p.y), 1.0) &&
        (params_.min_flow_zncc <= 0.0 ||
         patchZncc(prev_pyramid_[0], prev, cur_pyramid_[0], p) >= params_.min_flow_zncc);
    if (!matches) out.ok[i] = 0;
  }
  return out;
}

StereoTracker::TemporalTracks StereoTracker::trackTemporal(
    const cv::Size& size, const std::optional<Sophus::SE3d>& prior) {
  EASY_FUNCTION(profiler::colors::Blue);
  const CameraModel cam = leftCamera(size);
  on_reference_.clear();
  const auto full_flow = [&] {
    return opticalFlow(cam, {}, params_.lk_win_size, params_.lk_max_level);
  };
  stats_.prior_used = prior.has_value();
  if (!prior) {
    auto [px, ok] = full_flow();
    TemporalTracks out{.px = std::move(px), .flow_ok = ok, .inlier = std::move(ok)};
    rejectOutliers(prev_pts_, out.px, out.inlier);
    return out;
  }

  // Start at the predicted pixel: a small window and one level above the base reach it
  const Prediction predicted = predictWithPrior(cam, *prior);
  std::vector<cv::Point2f> start = predicted.px;
  std::vector<uchar> found;
  if (rig_ && params_.reference.enabled) found = matchReferences(cam, *prior, start);
  auto [px, ok] = opticalFlow(cam, std::move(start), params_.prior.lk_win_size,
                              std::min(params_.prior.lk_max_level, params_.lk_max_level), found);
  if (!found.empty()) refineOnReferences(cam, *prior, found, ok, px);
  TemporalTracks out{.px = std::move(px), .flow_ok = ok, .inlier = std::move(ok)};
  const int n_flow = countOk(out.flow_ok);

  // Outliers: the prior's epipolar arc if most tracks pass it, essential-matrix RANSAC otherwise
  bool use_ransac = !params_.prior.gate;
  if (params_.prior.gate) {
    const int passed = gateWithPrior(cam, *prior, out.px, predicted.inv_range, out.inlier);
    if (n_flow >= 5 && passed < params_.prior.min_inlier_ratio * n_flow) {
      get_logger()->debug("[Tracker] prior gate: {}/{} passed, RANSAC instead", passed, n_flow);
      out.inlier = out.flow_ok;
      stats_.gate_fallback = true;
      use_ransac = true;
    }
  }
  if (use_ransac) rejectOutliers(prev_pts_, out.px, out.inlier);

  // From the prediction the flow reaches about win/2 · 2^levels px (15 px window, one level:
  // ~14 px).  A bad prior (filter diverging; ~0.07 rad rotation error at f = 190) starts it
  // outside that reach, where on texture it still converges, to the wrong place, so the flow
  // status alone does not show it: the outlier test does.  If fewer than min_tracked_ratio of
  // the previous points survive, track all points again from their previous pixels with the
  // full window and pyramid, test them with RANSAC, and keep whichever result has more
  // inliers.  The front end then does not depend on the filter's health.  (Frames after an
  // auto-exposure step also lose most tracks; there the flow without the prior does no
  // better, and the prior's result stays.)
  const int n_kept = countOk(out.inlier);
  if (n_kept < params_.prior.min_tracked_ratio * stats_.previous) {
    auto [full_px, full_ok] = full_flow();
    // Where both flows converged, a sound prior lands where the flow without it does.  If
    // most agree to a pixel, the tracks were lost for another reason (an exposure step) and
    // the prior's result stands, without a second RANSAC.
    int both = 0;
    int agree = 0;
    for (const auto& [a, a_ok, b, b_ok] : std::views::zip(full_px, full_ok, out.px, out.flow_ok)) {
      if (a_ok == 0 || b_ok == 0) continue;
      ++both;
      const cv::Point2f d = a - b;
      agree += static_cast<int>((d.x * d.x) + (d.y * d.y) < 1.0f);
    }
    if (both == 0 || 2 * agree < both) {
      std::vector<uchar> full_inlier = full_ok;
      rejectOutliers(prev_pts_, full_px, full_inlier);
      if (const int n_full = countOk(full_inlier); n_full > n_kept) {
        stats_.lk_fallback = n_full;
        on_reference_.clear();
        out = {.px = std::move(full_px),
               .flow_ok = std::move(full_ok),
               .inlier = std::move(full_inlier)};
      }
    }
    get_logger()->debug("[Tracker] {}/{} kept with the prior; flows agree {}/{}; {} without it",
                        n_kept, stats_.previous, agree, both, stats_.lk_fallback);
  }

  // Stereo seeds of the tracked points at their predicted range in this frame
  if (stats_.lk_fallback == 0 && !stats_.gate_fallback) {
    for (const auto& [id, inlier, range] :
         std::views::zip(prev_ids_, out.inlier, predicted.moved_inv_range)) {
      if (inlier != 0 && range > 0.0) inv_range_[id] = range;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Reference patches: the feature as it looked in the frame where it was detected
// ---------------------------------------------------------------------------
bool StereoTracker::matchReference(const CameraModel& cam, const ReferencePatch& ref,
                                   const cv::Mat& img, double min_zncc, double max_shift,
                                   Eigen::Vector2d& px) {
  Eigen::Matrix2d warp;
  PatchTemplate patch;
  if (!patchWarp(cam, cam, ref.T_cur_ref, ref.px, ref.inv_range, warp) ||
      !makeTemplate(ref.image, ref.center, warp.inverse(), patch)) {
    return false;
  }
  Eigen::Vector2d q = px;
  const PatchAlignment fit = alignPatch(patch, img, q);
  if (!fit.converged || fit.zncc < min_zncc || (q - px).norm() > max_shift) return false;
  px = q;
  return true;
}

std::vector<uchar> StereoTracker::matchReferences(const CameraModel& cam, const Sophus::SE3d& prior,
                                                  std::vector<cv::Point2f>& px) {
  EASY_FUNCTION(profiler::colors::Blue);
  std::vector<uchar> found(px.size(), 0);
  for (std::size_t i = 0; i < px.size(); ++i) {
    const auto it = references_.find(prev_ids_[i]);
    if (it == references_.end()) continue;
    ReferencePatch ref = it->second;  // shares the image
    ref.T_cur_ref = prior * ref.T_cur_ref;
    Eigen::Vector2d q(px[i].x, px[i].y);
    if (!matchReference(cam, ref, cur_pyramid_[0], params_.reference.min_zncc,
                        params_.reference.max_shift, q)) {
      continue;
    }
    px[i] = cv::Point2f(static_cast<float>(q.x()), static_cast<float>(q.y()));
    found[i] = 1;
    on_reference_.insert(prev_ids_[i]);
  }
  return found;
}

// Optical flow leaves a point where the patch of the previous frame went, with that frame's error:
// move it onto its reference patch.  A point that does not come back to it keeps the flow's pixel.
// This runs before the outlier test, so the test sees the pixels that the filter gets.
void StereoTracker::refineOnReferences(const CameraModel& cam, const Sophus::SE3d& prior,
                                       const std::vector<uchar>& found,
                                       const std::vector<uchar>& ok, std::vector<cv::Point2f>& px) {
  EASY_FUNCTION(profiler::colors::Blue);
  constexpr double kMinZncc = 0.8;   // a little looser: the optical flow agrees on the place
  constexpr double kMaxShift = 2.0;  // px
  for (std::size_t i = 0; i < px.size(); ++i) {
    const auto it = references_.find(prev_ids_[i]);
    if (ok[i] == 0 || found[i] != 0 || it == references_.end()) continue;
    ReferencePatch ref = it->second;  // shares the image
    ref.T_cur_ref = prior * ref.T_cur_ref;
    Eigen::Vector2d q(px[i].x, px[i].y);
    if (!matchReference(cam, ref, cur_pyramid_[0], kMinZncc, kMaxShift, q)) continue;
    px[i] = cv::Point2f(static_cast<float>(q.x()), static_cast<float>(q.y()));
    on_reference_.insert(prev_ids_[i]);
  }
}

// Move the references to this frame.  Points that are not on their reference get a new one here.
// Without a prior, or if the tracks contradict it, the motion since the references is unknown and
// all start again.
void StereoTracker::carryReferences(const std::optional<Sophus::SE3d>& prior,
                                    const LeftPoints& points) {
  std::unordered_map<int, ReferencePatch> kept;
  if (prior && stats_.lk_fallback == 0 && !stats_.gate_fallback) {
    for (const int id : points.ids) {
      const auto it = references_.find(id);
      if (it == references_.end() || !on_reference_.contains(id)) continue;
      it->second.T_cur_ref = *prior * it->second.T_cur_ref;
      kept.emplace(id, std::move(it->second));
    }
  }
  references_ = std::move(kept);
}

void StereoTracker::addReferences(const cv::Mat& img, const std::vector<Feature>& features) {
  constexpr int kHalf = 20;  // px: room for the template under any accepted warp
  for (const auto& f : features) {
    if (references_.contains(f.id)) continue;
    const cv::Rect box =
        cv::Rect(cvRound(f.u_l) - kHalf, cvRound(f.v_l) - kHalf, (2 * kHalf) + 1, (2 * kHalf) + 1) &
        cv::Rect(0, 0, img.cols, img.rows);
    const auto range = inv_range_.find(f.id);
    references_.emplace(
        f.id,
        ReferencePatch{.image = img(box).clone(),
                       .center = Eigen::Vector2d(f.u_l - box.x, f.v_l - box.y),
                       .px = Eigen::Vector2d(f.u_l, f.v_l),
                       .inv_range = range != inv_range_.end() ? std::max(range->second, 0.0) : 0.0,
                       .T_cur_ref = Sophus::SE3d()});
  }
}

// The points that survived the temporal tracking, with their ids; the others are counted
StereoTracker::LeftPoints StereoTracker::keepTracked(const TemporalTracks& tracks) {
  LeftPoints out;
  for (const auto& [id, from, to, flow_ok, inlier] :
       std::views::zip(prev_ids_, prev_pts_, tracks.px, tracks.flow_ok, tracks.inlier)) {
    if (inlier != 0) {
      out.px.push_back(to);
      out.ids.push_back(id);
      out.origins.push_back(from);
    } else if (flow_ok != 0) {
      ++stats_.ransac_rejected;
      record(id, from, to, PointOutcome::kRansacOutlier);
    } else {
      ++stats_.lk_lost;
      record(id, from, from, PointOutcome::kLkLost);
    }
  }
  get_logger()->debug("[Tracker] temporal: {}/{} tracked, {} lost, {} outliers{}", out.px.size(),
                      stats_.previous, stats_.lk_lost, stats_.ransac_rejected,
                      stats_.prior_used ? " (predicted)" : "");
  return out;
}

// ---------------------------------------------------------------------------
// Rectified pair: match along the row and triangulate from the disparity
// ---------------------------------------------------------------------------
std::vector<Feature> StereoTracker::matchRectified(const cv::Mat& left, const cv::Mat& right,
                                                   const LeftPoints& points) {
  EASY_FUNCTION(profiler::colors::Blue);
  std::vector<cv::Point2f> right_px;
  std::vector<uchar> matched;
  matchZncc(left, right, points.px, right_px, matched);
  if (saveDebugImage()) saveStereoImage(left, right, points.px, right_px, matched);

  std::vector<Feature> out;
  std::unordered_map<int, double> next_range;
  for (const auto& [px, id, origin, px_r, ok] :
       std::views::zip(points.px, points.ids, points.origins, right_px, matched)) {
    if (ok == 0) {
      ++stats_.stereo_failed;
      record(id, origin, px, PointOutcome::kStereoFailed);
      continue;
    }
    // The left pixel is to the right of the right one
    const double u_l = px.x;
    const double v_l = px.y;
    const double u_r = px_r.x;
    const double disparity = u_l - u_r;
    if (disparity < params_.min_disparity || disparity > params_.max_disparity) {
      ++stats_.disparity_failed;
      record(id, origin, px, PointOutcome::kDisparityFailed);
      continue;
    }
    const Eigen::Vector3d p_c = triangulate(u_l, v_l, u_r);
    if (p_c.z() < 0.2 || p_c.z() > 30.0) {
      ++stats_.depth_failed;
      record(id, origin, px, PointOutcome::kDepthFailed);
      continue;
    }
    const Feature& f = out.emplace_back(Feature{.id = id >= 0 ? id : next_id_++,
                                                .u_l = u_l,
                                                .v_l = v_l,
                                                .u_r = u_r,
                                                .v_r = px_r.y,
                                                .p_c = p_c});
    next_range[f.id] = 1.0 / p_c.norm();
    record(f.id, origin, px, id >= 0 ? PointOutcome::kTracked : PointOutcome::kNew);
  }
  inv_range_ = std::move(next_range);
  get_logger()->debug("[Tracker] stereo: {} ok, {} unmatched, {} disparity, {} depth", out.size(),
                      stats_.stereo_failed, stats_.disparity_failed, stats_.depth_failed);
  return out;
}

// ---------------------------------------------------------------------------
namespace {
// Smaller eigenvalue of the 2×2 gradient matrix G = Σ ∇I ∇Iᵀ over a 7×7 window (Shi-Tomasi).
// It bounds the sub-pixel error of the patch aligner, whose covariance is σ² G⁻¹.
float minEigenvalue(const cv::Mat& img, const cv::Point2f& pt) {
  constexpr int kHalf = 3;
  const int x = cvRound(pt.x);
  const int y = cvRound(pt.y);
  if (x < kHalf + 1 || y < kHalf + 1 || x >= img.cols - kHalf - 1 || y >= img.rows - kHalf - 1) {
    return 0.0f;
  }
  double a = 0.0;
  double b = 0.0;
  double c = 0.0;
  for (int v = y - kHalf; v <= y + kHalf; ++v) {
    const auto* up = img.ptr<uchar>(v - 1);
    const auto* row = img.ptr<uchar>(v);
    const auto* down = img.ptr<uchar>(v + 1);
    for (int u = x - kHalf; u <= x + kHalf; ++u) {
      const double ix = 0.5 * (row[u + 1] - row[u - 1]);
      const double iy = 0.5 * (down[u] - up[u]);
      a += ix * ix;
      b += ix * iy;
      c += iy * iy;
    }
  }
  return static_cast<float>(0.5 * ((a + c) - std::sqrt(((a - c) * (a - c)) + (4.0 * b * b))));
}
}  // namespace

// Two passes over the corners, best first: pass 1 takes the best corner of every cell that has
// no feature yet; pass 2 fills up to max_features with at most max_per_cell per cell.  Every
// corner keeps min_distance from the tracked points and from the corners already taken.
std::vector<cv::Point2f> StereoTracker::detectGrid(const cv::Mat& img,
                                                   const LeftPoints& points) const {
  EASY_FUNCTION(profiler::colors::Blue);
  const std::vector<cv::Point2f>& tracked = points.px;
  const auto& gp = params_.grid;
  const auto n_tracked = static_cast<int>(tracked.size());
  if (n_tracked >= params_.max_features || gp.cell <= 0) return {};
  const auto need = static_cast<std::size_t>(params_.max_features - n_tracked);
  const int gw = (img.cols + gp.cell - 1) / gp.cell;
  const int gh = (img.rows + gp.cell - 1) / gp.cell;
  const auto cellOf = [&](const cv::Point2f& p) {
    const int cx = std::clamp(static_cast<int>(p.x) / gp.cell, 0, gw - 1);
    const int cy = std::clamp(static_cast<int>(p.y) / gp.cell, 0, gh - 1);
    return (static_cast<std::size_t>(cy) * static_cast<std::size_t>(gw)) +
           static_cast<std::size_t>(cx);
  };

  cv::Mat mask = circle_mask_.empty() || circle_mask_.size() != img.size()
                     ? cv::Mat(cv::Mat::ones(img.size(), CV_8U) * 255)
                     : circle_mask_.clone();
  std::vector<int> occupied(static_cast<std::size_t>(gw) * static_cast<std::size_t>(gh), 0);
  const int radius = static_cast<int>(std::ceil(gp.min_distance));
  for (const auto& p : tracked) {
    ++occupied[cellOf(p)];
    cv::circle(mask, p, radius, 0, -1);
  }

  std::vector<cv::KeyPoint> kps;
  fast_detector_->detect(img, kps, mask);
  for (auto& k : kps)
    k.response = minEigenvalue(img, k.pt);
  std::ranges::sort(kps, [](const auto& a, const auto& b) { return a.response > b.response; });

  // Distance test against the corners taken so far, through a coarse bucket grid of size
  // min_distance so that each test looks at 3×3 buckets only.
  const double d2_min = gp.min_distance * gp.min_distance;
  const int bs = std::max(1, radius);
  const int bw = (img.cols + bs - 1) / bs;
  const int bh = (img.rows + bs - 1) / bs;
  std::vector<std::vector<cv::Point2f>> buckets(static_cast<std::size_t>(bw) *
                                                static_cast<std::size_t>(bh));
  const auto farEnough = [&](const cv::Point2f& p) {
    const int bx = static_cast<int>(p.x) / bs;
    const int by = static_cast<int>(p.y) / bs;
    for (int y = std::max(0, by - 1); y <= std::min(bh - 1, by + 1); ++y) {
      for (int x = std::max(0, bx - 1); x <= std::min(bw - 1, bx + 1); ++x) {
        const std::size_t b = (static_cast<std::size_t>(y) * static_cast<std::size_t>(bw)) +
                              static_cast<std::size_t>(x);
        for (const auto& q : buckets[b]) {
          const cv::Point2f d = p - q;
          if ((d.x * d.x) + (d.y * d.y) < d2_min) return false;
        }
      }
    }
    return true;
  };

  const auto keepDistance = [&](const cv::Point2f& p) {
    const auto bx = static_cast<std::size_t>(static_cast<int>(p.x) / bs);
    const auto by = static_cast<std::size_t>(static_cast<int>(p.y) / bs);
    buckets[(by * static_cast<std::size_t>(bw)) + bx].push_back(p);
  };

  std::vector<cv::Point2f> corners;
  if (rig_ && gp.by_information) {
    std::vector<FeatureSelector::Known> known;
    for (const auto& [px, id] : std::views::zip(tracked, points.ids)) {
      // A negative entry is a stereo match too far to give a range: far, not unknown
      const auto range = inv_range_.find(id);
      known.push_back({.px = px,
                       .inv_range = range == inv_range_.end()
                                        ? 0.0
                                        : std::max(range->second, FeatureSelector::kMinInvRange)});
    }
    std::vector<FeatureSelector::Corner> candidates;
    candidates.reserve(kps.size());
    for (const auto& k : kps)
      candidates.push_back({.px = k.pt, .score = k.response, .cell = cellOf(k.pt)});
    const auto accept = [&](const cv::Point2f& p) {
      if (occupied[cellOf(p)] >= gp.max_per_cell || !farEnough(p)) return false;
      keepDistance(p);
      return true;
    };
    FeatureSelector selector(rig_->cam0, known);
    for (const std::size_t i : selector.select(candidates, need, occupied, accept))
      corners.push_back(kps[i].pt);
    return corners;
  }

  std::vector<uchar> used(kps.size(), 0);
  for (int pass = 0; pass < 2 && corners.size() < need; ++pass) {
    for (std::size_t i = 0; i < kps.size() && corners.size() < need; ++i) {
      if (used[i] != 0 || kps[i].response <= 0.0f) continue;
      int& n = occupied[cellOf(kps[i].pt)];
      if ((pass == 0 && n > 0) || n >= gp.max_per_cell) continue;
      if (!farEnough(kps[i].pt)) continue;
      used[i] = 1;
      ++n;
      corners.push_back(kps[i].pt);
      keepDistance(kps[i].pt);
    }
  }
  return corners;
}

// ---------------------------------------------------------------------------
void StereoTracker::matchZncc(const cv::Mat& left, const cv::Mat& right,
                              const std::vector<cv::Point2f>& left_pts,
                              std::vector<cv::Point2f>& right_pts,
                              std::vector<uchar>& status) const {
  EASY_FUNCTION(profiler::colors::Blue);
  status.assign(left_pts.size(), 0);
  right_pts.assign(left_pts.size(), cv::Point2f(0.0f, 0.0f));

  const int win_size = 11;
  const int half_win = win_size / 2;
  constexpr float kMinNCC = 0.85f;  // ZNCC acceptance threshold (illumination-invariant)

  for (size_t i = 0; i < left_pts.size(); ++i) {
    const float lx = left_pts[i].x;
    const float ly = left_pts[i].y;

    const int u_L = static_cast<int>(std::round(lx));
    const int v_L = static_cast<int>(std::round(ly));

    if (u_L < half_win || u_L >= left.cols - half_win || v_L < half_win ||
        v_L >= left.rows - half_win)
      continue;

    // 1. Left patch
    const cv::Mat patch_L = left(cv::Rect(u_L - half_win, v_L - half_win, win_size, win_size));

    // 2. 1D search strip: tight window [u_L - stereo_search_radius, u_L] rather than the full
    // disparity range.
    const int x_start = std::max(half_win, u_L - params_.stereo_search_radius);
    const int strip_w = u_L - x_start + 1;  // number of candidate positions

    if (strip_w < 1) continue;

    // Build the right search strip: 1 row tall, strip_w + win_size - 1 wide
    const cv::Mat strip =
        right(cv::Rect(x_start - half_win, v_L - half_win, strip_w + win_size - 1, win_size));

    // cv::matchTemplate with CCOEFF_NORMED = ZNCC: illumination-invariant, score in [-1, 1]
    cv::Mat response;
    cv::matchTemplate(strip, patch_L, response, cv::TM_CCOEFF_NORMED);
    // response is 1 × strip_w

    double max_val{};
    cv::Point max_loc;
    cv::minMaxLoc(response, nullptr, &max_val, nullptr, &max_loc);

    if (static_cast<float>(max_val) < kMinNCC) continue;

    // 3. Parabolic sub-pixel refinement on the NCC response curve
    auto refined_x = static_cast<float>(x_start + max_loc.x);
    const int col = max_loc.x;
    if (col > 0 && col < response.cols - 1) {
      const float r_m1 = response.at<float>(0, col - 1);
      const float r_0 = response.at<float>(0, col);
      const float r_p1 = response.at<float>(0, col + 1);
      const float denom = 2.0f * (r_m1 - (2.0f * r_0) + r_p1);
      if (std::abs(denom) > 1e-5f) {
        refined_x += (r_m1 - r_p1) / denom;  // NCC: higher is better, same parabola formula
      }
    }

    // The template was cut at the rounded left pixel u_L, so refined_x matches u_L, not lx.
    // Carry the left sub-pixel part over; without it the disparity error is ~0.3 px RMS.
    refined_x += lx - static_cast<float>(u_L);
    right_pts[i] = cv::Point2f(refined_x, ly);
    status[i] = 1;
  }

  // 4. Two-dimensional Lucas-Kanade refinement from the ZNCC match, on the full-resolution
  //    images.  It measures v_r, which the row search cannot (a real pair is not exactly
  //    row-aligned: TUM-VI has a 0.25 px offset), and removes the bias of the parabola through
  //    three ZNCC samples.  A refinement that fails or moves more than one pixel keeps the
  //    ZNCC match.
  std::vector<cv::Point2f> l_in;
  std::vector<cv::Point2f> r_in;
  std::vector<std::size_t> which;
  for (std::size_t i = 0; i < left_pts.size(); ++i) {
    if (!status[i]) continue;
    l_in.push_back(left_pts[i]);
    r_in.push_back(right_pts[i]);
    which.push_back(i);
  }
  if (l_in.empty()) return;
  std::vector<cv::Point2f> r_out = r_in;
  std::vector<uchar> ok;
  std::vector<float> err;
  const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, 0.001);
  cv::calcOpticalFlowPyrLK(left, right, l_in, r_out, ok, err, cv::Size(win_size, win_size), 0,
                           criteria, cv::OPTFLOW_USE_INITIAL_FLOW);
  for (std::size_t k = 0; k < which.size(); ++k) {
    const cv::Point2f d = r_out[k] - r_in[k];
    if (ok[k] && std::abs(d.x) < 1.0f && std::abs(d.y) < 1.0f) right_pts[which[k]] = r_out[k];
  }
}

// ---------------------------------------------------------------------------
Eigen::Vector3d StereoTracker::triangulate(double u_l, double v_l, double u_r) const {
  // Stereo triangulation (rectified horizontal stereo):
  const double disp = u_l - u_r;
  const double Z = cam_.fx * cam_.baseline / disp;
  const double X = (u_l - cam_.cx) * Z / cam_.fx;
  const double Y = (v_l - cam_.cy) * Z / cam_.fy;
  return {X, Y, Z};
}

// ---------------------------------------------------------------------------
// Motion prior (frontend stage 1)
// ---------------------------------------------------------------------------
CameraModel StereoTracker::leftCamera(const cv::Size& size) const {
  if (rig_) return rig_->cam0;
  return CameraModel::pinhole(cam_.fx, cam_.fy, cam_.cx, cam_.cy, size.width, size.height);
}

// û = π(R b + λ t) for a point at inverse range λ on the unit ray b of the previous pixel.
// A track without a range uses the median of the others (all ranges unknown: λ = 0, rotation
// only); a prediction that leaves the image falls back to rotation only, then to the
// previous pixel.
StereoTracker::Prediction StereoTracker::predictWithPrior(const CameraModel& cam,
                                                          const Sophus::SE3d& T) const {
  const std::size_t n = prev_pts_.size();
  Prediction out{.px = prev_pts_,
                 .inv_range = std::vector<double>(n, -1.0),
                 .moved_inv_range = std::vector<double>(n, -1.0)};
  auto& [predicted, lambdas, moved] = out;
  std::vector<double> known;
  for (std::size_t i = 0; i < n; ++i) {
    const auto it = inv_range_.find(prev_ids_[i]);
    if (it != inv_range_.end() && it->second > 0.0) {
      lambdas[i] = it->second;
      known.push_back(it->second);
    }
  }
  double median = 0.0;
  if (!known.empty()) {
    const auto mid = known.begin() + static_cast<std::ptrdiff_t>(known.size() / 2);
    std::nth_element(known.begin(), mid, known.end());
    median = *mid;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const bool own_range = lambdas[i] > 0.0;
    if (!own_range) lambdas[i] = median;
    Eigen::Vector3d b;
    if (!cam.unproject(Eigen::Vector2d(prev_pts_[i].x, prev_pts_[i].y), b)) continue;
    b.normalize();
    const Eigen::Vector3d rb = T.so3() * b;
    if (own_range) moved[i] = movedInverseRange(T, b, lambdas[i]);
    Eigen::Vector2d uv;
    if ((cam.project(rb + (lambdas[i] * T.translation()), uv) && cam.inImage(uv, 1.0)) ||
        (cam.project(rb, uv) && cam.inImage(uv, 1.0)))
      predicted[i] = cv::Point2f(static_cast<float>(uv.x()), static_cast<float>(uv.y()));
  }
  return out;
}

// Keep a track if f·d ≤ (gate_px + f (λ σ_t + |ω| σ_td)) / k, d the angle of its new ray from the
// epipolar arc (angleToEpipolarArc), f the focal length and k the edge scale (1/cos²θ, edgeScale:
// down-weights fisheye edge tracks, tighter than RANSAC there, math doc §19): the gate in pixels at
// the image centre, widened by the image motion that a translation error σ_t causes at inverse
// range λ and a time-offset error σ_td at rate |ω|.
int StereoTracker::gateWithPrior(const CameraModel& cam, const Sophus::SE3d& T,
                                 const std::vector<cv::Point2f>& curr,
                                 const std::vector<double>& lambdas,
                                 std::vector<uchar>& status) const {
  EASY_FUNCTION(profiler::colors::Blue);
  const double f = cam.intrinsics()(0);
  const double lambda_max = 1.0 / params_.prior.min_range;
  int passed = 0;
  for (std::size_t i = 0; i < status.size(); ++i) {
    if (!status[i]) continue;
    Eigen::Vector3d b0;
    Eigen::Vector3d b1;
    if (!cam.unproject(Eigen::Vector2d(prev_pts_[i].x, prev_pts_[i].y), b0) ||
        !cam.unproject(Eigen::Vector2d(curr[i].x, curr[i].y), b1)) {
      status[i] = 0;
      continue;
    }
    const double d = angleToEpipolarArc(b0, b1, T, lambda_max);
    const double k = edgeScale(b0, b1);
    // Translation error × inverse range, and the rotation error of a time-offset error
    const double gate =
        (params_.prior.gate_px + (f * ((lambdas[i] * params_.prior.gate_sigma_t) +
                                       (prior_rate_ * params_.prior.gate_sigma_td)))) /
        k;
    if (f * d > gate) {
      status[i] = 0;
    } else {
      ++passed;
    }
  }
  return passed;
}

// ---------------------------------------------------------------------------
void StereoTracker::rejectOutliers(const std::vector<cv::Point2f>& prev,
                                   const std::vector<cv::Point2f>& curr,
                                   std::vector<uchar>& status) const {
  EASY_FUNCTION(profiler::colors::Blue);
  if (rig_) {
    rejectOutliersOnRays(*rig_, prev, curr, status);
    return;
  }
  std::vector<cv::Point2f> p_in;
  std::vector<cv::Point2f> c_in;
  for (size_t i = 0; i < status.size(); ++i) {
    if (status[i]) {
      p_in.push_back(prev[i]);
      c_in.push_back(curr[i]);
    }
  }

  // min 5 pts for finding E
  if (p_in.size() < 5) return;

  const cv::Mat K =
      cv::Mat(cv::Matx33d(cam_.fx, 0.0, cam_.cx, 0.0, cam_.fy, cam_.cy, 0.0, 0.0, 1.0));
  std::vector<uchar> ransac_status;
  cv::findEssentialMat(p_in, c_in, K, cv::RANSAC, 0.99, params_.ransac_thresh_px, ransac_status);

  // Map ransac_status back to full status vector
  int idx = 0;
  for (auto& s : status) {
    if (s) {
      s = ransac_status[idx++];
    }
  }
}

// ---------------------------------------------------------------------------
// Fisheye mode (sensor model, stage 5)
// ---------------------------------------------------------------------------
void StereoTracker::setRig(const StereoRig& rig, const Eigen::Matrix<double, 6, 6>* P_S) {
  const bool first = !rig_;
  rig_ = rig;
  P_S_.reset();
  if (P_S != nullptr) P_S_ = *P_S;
  if (first || circle_mask_.empty()) {
    // Detect only where the ray is within max_detect_theta of the optical axis
    const int w = rig.cam0.width();
    const int h = rig.cam0.height();
    circle_mask_ = cv::Mat::zeros(h, w, CV_8U);
    const double cos_max = std::cos(params_.max_detect_theta);
    for (int v = 0; v < h; ++v) {
      for (int u = 0; u < w; ++u) {
        Eigen::Vector3d r;
        if (rig.cam0.unproject(Eigen::Vector2d(u, v), r) && r.z() / r.norm() >= cos_max)
          circle_mask_.at<uchar>(v, u) = 255;
      }
    }
  }
}

// Essential-matrix RANSAC on normalised rays (x/z, y/z) instead of pixels: the pixel model
// of findEssentialMat is a pinhole, which the fisheye is not.  Rays more than ~78° off the
// axis (z < 0.2 of the unit ray) have no usable normalised coordinates and are kept.
// Known limitation: in x/z a pixel error grows as 1/cos²θ, so the threshold is in effect
// stricter off-axis (on synthetic rays with 0.3 px noise and a 1 px threshold it keeps 85 % of
// the inliers at 45-60° and 52 % at 60-75°).  An angular test (same threshold at every angle)
// was tried: it keeps ~98 % at all angles, but on raw magistrale 2 the extra edge tracks doubled
// the end yaw error (2.3° → 4.5°, ATE 1.37 → 2.22 m).  Edge tracks seem to carry a
// systematic error that this gate happens to filter; fix that first (camera model or
// per-angle noise) before making the gate uniform.
void StereoTracker::rejectOutliersOnRays(const StereoRig& rig, const std::vector<cv::Point2f>& prev,
                                         const std::vector<cv::Point2f>& curr,
                                         std::vector<uchar>& status) const {
  std::vector<cv::Point2f> p_in;
  std::vector<cv::Point2f> c_in;
  std::vector<std::size_t> idx;
  for (std::size_t i = 0; i < status.size(); ++i) {
    if (!status[i]) continue;
    Eigen::Vector3d a;
    Eigen::Vector3d b;
    if (!rig.cam0.unproject(Eigen::Vector2d(prev[i].x, prev[i].y), a) ||
        !rig.cam0.unproject(Eigen::Vector2d(curr[i].x, curr[i].y), b)) {
      status[i] = 0;
      continue;
    }
    if (a.z() < 0.2 || b.z() < 0.2) continue;
    p_in.emplace_back(static_cast<float>(a.x() / a.z()), static_cast<float>(a.y() / a.z()));
    c_in.emplace_back(static_cast<float>(b.x() / b.z()), static_cast<float>(b.y() / b.z()));
    idx.push_back(i);
  }
  if (p_in.size() < 5) return;
  std::vector<uchar> inl;
  const double f = rig.cam0.intrinsics()(0);
  cv::findEssentialMat(p_in, c_in, cv::Mat::eye(3, 3, CV_64F), cv::RANSAC, 0.99,
                       params_.ransac_thresh_px / f, inl);
  if (inl.size() != idx.size()) return;
  for (std::size_t k = 0; k < idx.size(); ++k)
    status[idx[k]] = inl[k];
}

std::vector<Feature> StereoTracker::matchFisheye(const StereoRig& rig, const cv::Mat& left,
                                                 const cv::Mat& right, const LeftPoints& points) {
  EASY_FUNCTION(profiler::colors::Blue);
  const auto& left_pts = points.px;
  const auto& ids = points.ids;
  std::vector<Eigen::Vector2d> px(left_pts.size());
  std::vector<double> seeds(left_pts.size(), -1.0);
  // Which points to match: all with a range seed and all new corners; a tracked point without
  // a range only every stereo_retry_interval frames since its last full search
  std::vector<std::size_t> todo;
  std::vector<Eigen::Vector2d> todo_px;
  std::vector<double> todo_seeds;
  std::vector<uchar> searched(left_pts.size(), 0);
  for (std::size_t i = 0; i < left_pts.size(); ++i) {
    px[i] = Eigen::Vector2d(left_pts[i].x, left_pts[i].y);
    if (ids[i] >= 0) {
      const auto it = inv_range_.find(ids[i]);
      if (it != inv_range_.end()) seeds[i] = it->second;
    }
    if (seeds[i] <= 0.0 && ids[i] >= 0) {
      const auto last = last_search_.find(ids[i]);
      if (last != last_search_.end() &&
          frame_count_ - last->second < params_.stereo_retry_interval) {
        ++stats_.stereo_skipped;
        continue;
      }
    }
    searched[i] = static_cast<uchar>(seeds[i] <= 0.0);
    todo.push_back(i);
    todo_px.push_back(px[i]);
    todo_seeds.push_back(seeds[i]);
  }
  EASY_BLOCK("Right pyramid", profiler::colors::Blue);
  cv::buildOpticalFlowPyramid(right, right_pyramid_,
                              cv::Size(params_.guided.lk_win, params_.guided.lk_win),
                              params_.guided.lk_levels);
  EASY_END_BLOCK;
  const bool left_pyramid_ok =
      static_cast<int>(cur_pyramid_.size()) / 2 > params_.guided.lk_levels &&
      params_.lk_win_size >= params_.guided.lk_win;
  const auto todo_matches = matchLeftToRight(
      left, right, rig, todo_px, todo_seeds, P_S_ ? &*P_S_ : nullptr, params_.guided,
      left_pyramid_ok ? &cur_pyramid_ : nullptr, left_pyramid_ok ? &right_pyramid_ : nullptr);
  std::vector<GuidedMatch> matches(left_pts.size());
  for (std::size_t k = 0; k < todo.size(); ++k)
    matches[todo[k]] = todo_matches[k];
  std::unordered_map<int, int> next_search;
  std::vector<Feature> out;
  std::unordered_map<int, double> next_range;
  constexpr double kDefaultRange = 3.0;  // m, triangulation seed of a left-only feature
  for (std::size_t i = 0; i < left_pts.size(); ++i) {
    Eigen::Vector3d ray;
    if (!rig.cam0.unproject(px[i], ray)) {
      ++stats_.stereo_failed;
      continue;
    }
    Feature f;
    f.id = ids[i] >= 0 ? ids[i] : next_id_++;
    f.u_l = px[i].x();
    f.v_l = px[i].y();
    const GuidedMatch& m = matches[i];
    if (m.ok) {
      f.stereo = true;
      f.u_r = m.uv_r.x();
      f.v_r = m.uv_r.y();
      const double lambda = std::max(m.lambda, 1.0 / 30.0);
      f.p_c = ray / lambda;
      next_range[f.id] = m.lambda > 1.0 / 30.0 ? m.lambda : -1.0;
    } else {
      f.stereo = false;
      f.u_r = f.u_l;
      f.v_r = f.v_l;
      const double lambda = seeds[i] > 0.0 ? seeds[i] : 1.0 / kDefaultRange;
      f.p_c = ray / lambda;
      if (seeds[i] > 0.0) next_range[f.id] = seeds[i];
      ++stats_.mono;
    }
    if (searched[i] != 0) {
      next_search[f.id] = frame_count_;
    } else if (const auto last = last_search_.find(f.id); last != last_search_.end()) {
      next_search[f.id] = last->second;
    }
    record(f.id, left_pts[i], left_pts[i], PointOutcome::kTracked);
    out.push_back(f);
  }
  inv_range_ = std::move(next_range);
  last_search_ = std::move(next_search);
  return out;
}

// only debug code from here so it doesn't count into Code Cov
// ---------------------------------------------------------------------------
// LCOV_EXCL_START
void StereoTracker::saveFlowImage(const cv::Mat& img_left, const std::vector<cv::Point2f>& prev_pts,
                                  const std::vector<cv::Point2f>& curr_pts,
                                  const std::vector<uchar>& status_temporal,
                                  const std::vector<cv::Point2f>& new_pts) const {
  std::filesystem::create_directories(params_.debug_save_dir);

  cv::Mat vis;
  cv::cvtColor(img_left, vis, cv::COLOR_GRAY2BGR);

  // Draw flow arrows: green = tracked features (prev → curr)
  for (size_t i = 0; i < prev_pts.size(); ++i) {
    if (i >= status_temporal.size() || !status_temporal[i]) continue;
    cv::arrowedLine(vis, prev_pts[i], curr_pts[i], cv::Scalar(0, 220, 0), 1, cv::LINE_AA, 0, 0.3);
    cv::circle(vis, curr_pts[i], 3, cv::Scalar(0, 220, 0), -1, cv::LINE_AA);
  }
  // Blue circles: newly detected features
  for (const auto& pt : new_pts)
    cv::circle(vis, pt, 3, cv::Scalar(255, 100, 0), -1, cv::LINE_AA);

  const auto path = std::filesystem::path(params_.debug_save_dir) /
                    std::format("flow_{:04d}.png", frame_count_ - params_.debug_save_start_frame);
  cv::imwrite(path.string(), vis);
  get_logger()->debug("[Tracker] saved flow debug image: {}", path.string());
}

// ---------------------------------------------------------------------------
void StereoTracker::saveStereoImage(const cv::Mat& img_left, const cv::Mat& img_right,
                                    const std::vector<cv::Point2f>& left_pts,
                                    const std::vector<cv::Point2f>& right_pts,
                                    const std::vector<uchar>& status_stereo) const {
  std::filesystem::create_directories(params_.debug_save_dir);

  // Side-by-side canvas
  cv::Mat vis(img_left.rows, img_left.cols + img_right.cols, CV_8UC3);
  cv::Mat left_roi = vis(cv::Rect(0, 0, img_left.cols, img_left.rows));
  cv::Mat right_roi = vis(cv::Rect(img_left.cols, 0, img_right.cols, img_right.rows));
  cv::cvtColor(img_left, left_roi, cv::COLOR_GRAY2BGR);
  cv::cvtColor(img_right, right_roi, cv::COLOR_GRAY2BGR);

  // Divider line
  cv::line(vis, {img_left.cols, 0}, {img_left.cols, vis.rows - 1}, cv::Scalar(60, 60, 60), 1);

  for (size_t i = 0; i < left_pts.size(); ++i) {
    if (!status_stereo[i]) continue;
    const cv::Point2f r_shifted(right_pts[i].x + static_cast<float>(img_left.cols), right_pts[i].y);
    // Connecting line (dim cyan)
    cv::line(vis, left_pts[i], r_shifted, cv::Scalar(120, 120, 40), 1, cv::LINE_AA);
    // Left: green dot; right: orange dot
    cv::circle(vis, left_pts[i], 3, cv::Scalar(0, 220, 0), -1, cv::LINE_AA);
    cv::circle(vis, r_shifted, 3, cv::Scalar(0, 140, 255), -1, cv::LINE_AA);
  }

  const auto path = std::filesystem::path(params_.debug_save_dir) /
                    std::format("stereo_{:04d}.png", frame_count_ - params_.debug_save_start_frame);
  cv::imwrite(path.string(), vis);
  get_logger()->debug("[Tracker] saved stereo debug image: {}", path.string());
}
// LCOV_EXCL_STOP

}  // namespace ekf_vio
