// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/stereo_tracker.hpp"

#include "ekf_vio/logging.hpp"
#include "ekf_vio/motion_prior.hpp"
#include "ekf_vio/patch_aligner.hpp"

#include <spdlog/common.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <filesystem>
#include <format>
#include <utility>

namespace ekf_vio {

namespace {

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
      fast_detector_(cv::FastFeatureDetector::create(p.fast_threshold)),
      grid_detector_(cv::FastFeatureDetector::create(p.grid.fast_threshold)) {}

// ---------------------------------------------------------------------------
std::vector<Feature> StereoTracker::track(const cv::Mat& img_left, const cv::Mat& img_right) {
  std::vector<Feature> features;
  stats_ = TrackStats{};
  diagnostics_.clear();
  const auto record = [this](int id, const cv::Point2f& prev, const cv::Point2f& curr,
                             PointOutcome outcome) {
    if (diagnostics_enabled_)
      diagnostics_.push_back({.id = id, .previous = prev, .current = curr, .outcome = outcome});
  };

  // -----------------------------------------------------------------------
  // 1. Track existing points from previous frame (temporal tracking)
  // -----------------------------------------------------------------------
  std::vector<cv::Point2f> curr_pts;
  std::vector<uchar> status_temporal;
  std::vector<uchar> status_lk;  // optical flow only, before RANSAC

  const int n_prev = static_cast<int>(prev_pts_.size());

  // The pyramid of this image serves the optical flow now and as the previous one next frame
  cv::buildOpticalFlowPyramid(img_left, cur_pyramid_,
                              cv::Size(params_.lk_win_size, params_.lk_win_size),
                              params_.lk_max_level);
  const std::optional<Sophus::SE3d> prior = std::exchange(prior_, std::nullopt);

  // Optical flow may converge to a wrong place, above all when the exposure changes: keep a
  // point only if its patch still matches
  const auto checkPatches = [&](const std::vector<cv::Point2f>& pts, std::vector<uchar>& status) {
    if (params_.min_flow_zncc <= 0.0) return;
    for (std::size_t i = 0; i < pts.size(); ++i) {
      if (status[i] != 0 &&
          patchZncc(prev_pyramid_[0], prev_pts_[i], img_left, pts[i]) < params_.min_flow_zncc)
        status[i] = 0;
    }
  };

  if (!prev_pyramid_.empty() && !prev_pts_.empty()) {
    std::vector<float> err;
    const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
    const CameraModel cam = leftCamera(img_left.size());
    std::vector<double> lambdas;
    std::vector<double> moved_range;  // inverse range in the new frame, for the stereo seeds
    stats_.prior_used = prior.has_value();
    if (prior) {
      // Start at the predicted pixel: a small window and one level above the base reach it
      predictWithPrior(cam, *prior, curr_pts, lambdas, moved_range);
      const int win = params_.prior.lk_win_size;
      if (params_.prior.ecc) {
        // ECC from the predicted pixel: invariant to the exposure change between the frames
        EccParams ep;
        ep.win = win;
        ep.min_score = params_.prior.ecc_min_score;
        status_temporal.assign(prev_pts_.size(), 0);
        // Image levels of the pyramids (built with derivatives: images at even indices), as
        // many as the predicted flow uses
        std::vector<cv::Mat> prev_levels;
        std::vector<cv::Mat> cur_levels;
        const std::size_t n_levels =
            static_cast<std::size_t>(std::min(params_.prior.lk_max_level, params_.lk_max_level)) +
            1;
        for (std::size_t k = 0;
             k < n_levels && (2 * k) < prev_pyramid_.size() && (2 * k) < cur_pyramid_.size(); ++k) {
          prev_levels.push_back(prev_pyramid_[2 * k]);
          cur_levels.push_back(cur_pyramid_[2 * k]);
        }
        for (std::size_t i = 0; i < prev_pts_.size(); ++i) {
          const EccResult r =
              alignEccPyramid(prev_levels, prev_pts_[i], cur_levels, curr_pts[i], ep);
          if (!r.ok) continue;
          curr_pts[i] = r.p;
          status_temporal[i] = 1;
        }
      } else {
        cv::calcOpticalFlowPyrLK(prev_pyramid_, cur_pyramid_, prev_pts_, curr_pts, status_temporal,
                                 err, cv::Size(win, win),
                                 std::min(params_.prior.lk_max_level, params_.lk_max_level),
                                 criteria, cv::OPTFLOW_USE_INITIAL_FLOW);
      }
    } else {
      cv::calcOpticalFlowPyrLK(prev_pyramid_, cur_pyramid_, prev_pts_, curr_pts, status_temporal,
                               err, cv::Size(params_.lk_win_size, params_.lk_win_size),
                               params_.lk_max_level, criteria);
    }
    // A point that left the image is lost, whatever the flow status says
    for (std::size_t i = 0; i < curr_pts.size(); ++i) {
      if (status_temporal[i] != 0 &&
          !cam.inImage(Eigen::Vector2d(curr_pts[i].x, curr_pts[i].y), 1.0))
        status_temporal[i] = 0;
    }

    checkPatches(curr_pts, status_temporal);

    auto n_lk_ok = std::ranges::count_if(status_temporal, [](auto s) { return s > 0; });
    get_logger()->debug("[Tracker] temporal LK: {}/{} tracked{}", n_lk_ok, n_prev,
                        prior ? " (predicted)" : "");
    status_lk = status_temporal;

    // Outliers: the prior's epipolar arc if there is a prior and most tracks pass it,
    // essential-matrix RANSAC otherwise
    bool use_ransac = !prior.has_value() || !params_.prior.gate;
    if (prior && params_.prior.gate) {
      const int passed = gateWithPrior(cam, *prior, curr_pts, lambdas, status_temporal);
      if (n_lk_ok >= 5 && static_cast<double>(passed) <
                              params_.prior.min_inlier_ratio * static_cast<double>(n_lk_ok)) {
        get_logger()->debug("[Tracker] prior gate: {}/{} passed, RANSAC instead", passed, n_lk_ok);
        status_temporal = status_lk;
        stats_.gate_fallback = true;
        use_ransac = true;
      }
    }
    if (use_ransac && curr_pts.size() >= 5) {
      if (rig_) {
        rejectOutliersOnRays(prev_pts_, curr_pts, status_temporal);
      } else {
        rejectOutliers(prev_pts_, curr_pts, status_temporal);
      }
    }
    if (get_logger()->should_log(spdlog::level::debug)) {
      const auto n_in = std::ranges::count_if(status_temporal, [](auto s) { return s > 0; });
      get_logger()->debug("[Tracker] outliers: {}/{} inliers ({} rejected)", n_in, n_lk_ok,
                          n_lk_ok - n_in);
    }

    // From the prediction the flow reaches about win/2 · 2^levels px (15 px window, one level:
    // ~14 px).  A bad prior (filter diverging; ~0.07 rad rotation error at f = 190) starts it
    // outside that reach, where on texture it still converges, to the wrong place, so the flow
    // status alone does not show it: the outlier test does.  If fewer than min_tracked_ratio of
    // the previous points survive, track all points again from their previous pixels with the
    // full window and pyramid, test them with RANSAC, and keep whichever result has more
    // inliers.  The front end then does not depend on the filter's health.  (Frames after an
    // auto-exposure step also lose most tracks; there the flow without the prior does no
    // better, and the prior's result stays.)
    const auto inliers = [](const std::vector<uchar>& st) {
      return std::ranges::count_if(st, [](auto v) { return v > 0; });
    };
    const auto n_kept = inliers(status_temporal);
    if (prior && static_cast<double>(n_kept) <
                     params_.prior.min_tracked_ratio * static_cast<double>(n_prev)) {
      std::vector<cv::Point2f> full_pts;
      std::vector<uchar> full_lk;
      std::vector<float> e;
      cv::calcOpticalFlowPyrLK(prev_pyramid_, cur_pyramid_, prev_pts_, full_pts, full_lk, e,
                               cv::Size(params_.lk_win_size, params_.lk_win_size),
                               params_.lk_max_level, criteria);
      for (std::size_t i = 0; i < full_pts.size(); ++i) {
        if (full_lk[i] != 0 && !cam.inImage(Eigen::Vector2d(full_pts[i].x, full_pts[i].y), 1.0))
          full_lk[i] = 0;
      }
      checkPatches(full_pts, full_lk);
      // Where both flows converged, a sound prior lands where the flow without it does.  If
      // most agree to a pixel, the tracks were lost for another reason (an exposure step) and
      // the prior's result stands, without a second RANSAC.
      int both = 0;
      int agree = 0;
      for (std::size_t i = 0; i < full_pts.size(); ++i) {
        if (full_lk[i] == 0 || status_lk[i] == 0) continue;
        ++both;
        const cv::Point2f d = full_pts[i] - curr_pts[i];
        agree += static_cast<int>((d.x * d.x) + (d.y * d.y) < 1.0f);
      }
      const bool prior_sound = both > 0 && 2 * agree >= both;
      std::vector<uchar> full_in = full_lk;
      if (!prior_sound && full_pts.size() >= 5) {
        if (rig_) {
          rejectOutliersOnRays(prev_pts_, full_pts, full_in);
        } else {
          rejectOutliers(prev_pts_, full_pts, full_in);
        }
      }
      const auto n_full = prior_sound ? 0 : inliers(full_in);
      if (n_full > n_kept) {
        curr_pts = std::move(full_pts);
        status_lk = std::move(full_lk);
        status_temporal = std::move(full_in);
        stats_.lk_fallback = static_cast<int>(n_full);
      }
      get_logger()->debug("[Tracker] {}/{} kept with the prior; flows agree {}/{}; {} without it",
                          n_kept, n_prev, agree, both, n_full);
    }
    // Stereo seeds of the tracked points at their predicted range in this frame
    if (prior && stats_.lk_fallback == 0 && !stats_.gate_fallback) {
      for (std::size_t i = 0; i < moved_range.size(); ++i) {
        if (status_temporal[i] != 0 && moved_range[i] > 0.0)
          inv_range_[prev_ids_[i]] = moved_range[i];
      }
    }
  }

  // -----------------------------------------------------------------------
  // 2. Detect new features if we lost too many
  // -----------------------------------------------------------------------
  auto valid_count = std::ranges::count_if(status_temporal, [](auto s) { return s > 0; });

  std::vector<cv::Point2f> new_pts;
  if (params_.grid.enabled) {
    std::vector<cv::Point2f> tracked;
    tracked.reserve(static_cast<std::size_t>(valid_count));
    for (std::size_t i = 0; i < status_temporal.size(); ++i) {
      if (status_temporal[i] != 0) tracked.push_back(curr_pts[i]);
    }
    detectGrid(img_left, tracked, new_pts);
    get_logger()->debug("[Tracker] grid detect: {} new features (tracked={})", new_pts.size(),
                        valid_count);
  } else if (valid_count < params_.max_features / 2) {
    detectNew(img_left, new_pts);
    get_logger()->debug("[Tracker] detect new: {} new features (tracked={} < threshold={})",
                        new_pts.size(), valid_count, params_.max_features / 2);
  }

  // ── Debug: save temporal flow image ──────────────────────────────────────
  if (!params_.debug_save_dir.empty()) {
    const int rel = frame_count_ - params_.debug_save_start_frame;
    if (rel >= 0 && rel < params_.debug_save_count)
      saveFlowImage(img_left, prev_pts_, curr_pts, status_temporal, new_pts);
  }

  // -----------------------------------------------------------------------
  // 3. Assemble list of left keypoints (tracked + new)
  // -----------------------------------------------------------------------
  std::vector<cv::Point2f> left_pts_all;
  std::vector<int> ids_all;
  std::vector<cv::Point2f> origin_all;  // previous-frame pixel, for diagnostics
  stats_.previous = n_prev;
  stats_.detected = static_cast<int>(new_pts.size());

  // Add successfully tracked points (carry forward persistent IDs)
  for (size_t i = 0; i < prev_pts_.size(); ++i) {
    if (i < status_temporal.size() && status_temporal[i]) {
      left_pts_all.push_back(curr_pts[i]);
      ids_all.push_back(prev_ids_[i]);
      origin_all.push_back(prev_pts_[i]);
    } else if (i < status_lk.size() && status_lk[i]) {
      ++stats_.ransac_rejected;
      record(prev_ids_[i], prev_pts_[i], curr_pts[i], PointOutcome::kRansacOutlier);
    } else {
      ++stats_.lk_lost;
      record(prev_ids_[i], prev_pts_[i], prev_pts_[i], PointOutcome::kLkLost);
    }
  }
  // Add newly detected points
  for (auto& pt : new_pts) {
    left_pts_all.push_back(pt);
    ids_all.push_back(-1);  // new feature, will be assigned below
    origin_all.push_back(pt);
  }

  if (rig_) {
    // Fisheye mode: guided matching, left-only features kept
    std::vector<cv::Point2f> kept;
    features = buildGuidedFeatures(img_left, img_right, left_pts_all, ids_all, kept);
    for (const auto& f : features) {
      record(f.id, cv::Point2f(static_cast<float>(f.u_l), static_cast<float>(f.v_l)),
             cv::Point2f(static_cast<float>(f.u_l), static_cast<float>(f.v_l)),
             PointOutcome::kTracked);
    }
    stats_.output = static_cast<int>(features.size());
    std::swap(prev_pyramid_, cur_pyramid_);
    prev_pts_ = kept;
    prev_ids_.clear();
    for (const auto& f : features)
      prev_ids_.push_back(f.id);
    ++frame_count_;
    return features;
  }

  // -----------------------------------------------------------------------
  // 4. Stereo match: find corresponding right-image points via LK flow
  // -----------------------------------------------------------------------
  std::vector<cv::Point2f> right_pts;
  std::vector<uchar> status_stereo;
  if (params_.use_lk_stereo) {
    stereoMatchUsingOpticalFlowWithInitGuess(img_left, img_right, left_pts_all, right_pts,
                                             status_stereo);
  } else {
    stereoMatchUsingSAD(img_left, img_right, left_pts_all, right_pts, status_stereo);
  }

  // ── Debug: save stereo match image ───────────────────────────────────────
  if (!params_.debug_save_dir.empty()) {
    const int rel = frame_count_ - params_.debug_save_start_frame;
    if (rel >= 0 && rel < params_.debug_save_count)
      saveStereoImage(img_left, img_right, left_pts_all, right_pts, status_stereo);
  }

  // -----------------------------------------------------------------------
  // 5. Triangulate valid stereo matches and build output features
  // -----------------------------------------------------------------------
  std::vector<cv::Point2f> good_left_pts;
  prev_pts_.clear();
  std::unordered_map<int, double> next_range;

  int n_disparity_fail = 0;
  int n_depth_fail = 0;

  for (size_t i = 0; i < left_pts_all.size(); ++i) {
    if (!status_stereo[i]) {
      ++stats_.stereo_failed;
      record(ids_all[i], origin_all[i], left_pts_all[i], PointOutcome::kStereoFailed);
      continue;
    }

    const double u_l = left_pts_all[i].x;
    const double v_l = left_pts_all[i].y;
    const double u_r = right_pts[i].x;
    const double v_r = right_pts[i].y;

    // Disparity check (horizontal stereo: left pixel is to the right of right)
    const double disparity = u_l - u_r;
    if (disparity < params_.min_disparity || disparity > params_.max_disparity) {
      ++n_disparity_fail;
      record(ids_all[i], origin_all[i], left_pts_all[i], PointOutcome::kDisparityFailed);
      continue;
    }

    // Triangulate
    const Eigen::Vector3d p_c = triangulate(u_l, v_l, u_r);
    if (p_c.z() < 0.2 || p_c.z() > 30.0) {
      ++n_depth_fail;
      record(ids_all[i], origin_all[i], left_pts_all[i], PointOutcome::kDepthFailed);
      continue;
    }

    Feature feat;
    feat.id = (ids_all[i] >= 0) ? ids_all[i] : next_id_++;
    feat.u_l = u_l;
    feat.v_l = v_l;
    feat.u_r = u_r;
    feat.v_r = v_r;
    feat.p_c = p_c;
    features.push_back(feat);
    next_range[feat.id] = 1.0 / p_c.norm();
    record(feat.id, origin_all[i], left_pts_all[i],
           ids_all[i] >= 0 ? PointOutcome::kTracked : PointOutcome::kNew);

    good_left_pts.push_back(left_pts_all[i]);
  }

  inv_range_ = std::move(next_range);
  stats_.disparity_failed = n_disparity_fail;
  stats_.depth_failed = n_depth_fail;
  stats_.output = static_cast<int>(features.size());

  get_logger()->debug(
      "[Tracker] triangulate: {} ok  |  disparity_fail={}  depth_fail={}  total_out={}",
      features.size(), n_disparity_fail, n_depth_fail, features.size());

  // -----------------------------------------------------------------------
  // 6. Update state for next iteration
  // -----------------------------------------------------------------------
  // The pyramid of this image is the previous one for the next temporal flow
  std::swap(prev_pyramid_, cur_pyramid_);
  prev_pts_ = good_left_pts;
  prev_ids_.clear();
  for (const auto& f : features)
    prev_ids_.push_back(f.id);

  ++frame_count_;
  return features;
}

// ---------------------------------------------------------------------------
void StereoTracker::detectNew(const cv::Mat& img, std::vector<cv::Point2f>& pts) {
  // Build a mask that suppresses existing feature locations
  cv::Mat mask = circle_mask_.empty() || circle_mask_.size() != img.size()
                     ? cv::Mat(cv::Mat::ones(img.size(), CV_8U) * 255)
                     : circle_mask_.clone();
  for (auto& pt : prev_pts_) {
    cv::circle(mask, pt, 10, 0, -1);
  }

  std::vector<cv::KeyPoint> kps;
  fast_detector_->detect(img, kps, mask);

  // Sort by response, take strongest
  std::ranges::sort(kps, [](auto& a, auto& b) { return a.response > b.response; });
  const int need = params_.max_features - static_cast<int>(prev_pts_.size());
  const int take = std::min(need, static_cast<int>(kps.size()));

  for (int i = 0; i < take; ++i) {
    pts.push_back(kps[i].pt);
  }
}

// ---------------------------------------------------------------------------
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
void StereoTracker::detectGrid(const cv::Mat& img, const std::vector<cv::Point2f>& tracked,
                               std::vector<cv::Point2f>& pts) {
  const auto& gp = params_.grid;
  const auto n_tracked = static_cast<int>(tracked.size());
  if (n_tracked >= params_.max_features || gp.cell <= 0) return;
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
  grid_detector_->detect(img, kps, mask);
  if (gp.shi_tomasi) {
    for (auto& k : kps)
      k.response = minEigenvalue(img, k.pt);
  }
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

  std::vector<uchar> used(kps.size(), 0);
  for (int pass = 0; pass < 2 && pts.size() < need; ++pass) {
    for (std::size_t i = 0; i < kps.size() && pts.size() < need; ++i) {
      if (used[i] != 0 || kps[i].response <= 0.0f) continue;
      int& n = occupied[cellOf(kps[i].pt)];
      if ((pass == 0 && n > 0) || n >= gp.max_per_cell) continue;
      if (!farEnough(kps[i].pt)) continue;
      used[i] = 1;
      ++n;
      pts.push_back(kps[i].pt);
      const auto bx = static_cast<std::size_t>(static_cast<int>(kps[i].pt.x) / bs);
      const auto by = static_cast<std::size_t>(static_cast<int>(kps[i].pt.y) / bs);
      buckets[(by * static_cast<std::size_t>(bw)) + bx].push_back(kps[i].pt);
    }
  }
}

// ---------------------------------------------------------------------------
void StereoTracker::stereoMatchUsingOpticalFlowWithInitGuess(
    const cv::Mat& left, const cv::Mat& right, const std::vector<cv::Point2f>& left_pts,
    std::vector<cv::Point2f>& right_pts, std::vector<uchar>& status) const {
  if (left_pts.empty()) {
    status.clear();
    return;
  }

  // Horizontal stereo: LK flow
  right_pts = left_pts;
  std::vector<float> err;
  const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
  cv::calcOpticalFlowPyrLK(left, right, left_pts, right_pts, status, err,
                           cv::Size(params_.lk_win_size, params_.lk_win_size), params_.lk_max_level,
                           criteria, cv::OPTFLOW_USE_INITIAL_FLOW);

  int n_lk_ok = 0;
  int n_epipolar_fail = 0;
  for (auto s : status)
    n_lk_ok += static_cast<int>(s > 0);

  // Verify epipolar constraint (same row for horizontal stereo)
  for (size_t i = 0; i < left_pts.size(); ++i) {
    if (!status[i]) continue;
    if (std::abs(left_pts[i].y - right_pts[i].y) > params_.epipolar_thresh_px) {
      status[i] = 0;
      ++n_epipolar_fail;
    }
  }

  get_logger()->debug("[Tracker] stereoMatch: lk_ok={}/{}  epipolar_fail={}  final_ok={}", n_lk_ok,
                      left_pts.size(), n_epipolar_fail, n_lk_ok - n_epipolar_fail);
}

void StereoTracker::stereoMatchUsingSAD(const cv::Mat& left, const cv::Mat& right,
                                        const std::vector<cv::Point2f>& left_pts,
                                        std::vector<cv::Point2f>& right_pts,
                                        std::vector<uchar>& status) const {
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

    // 2. 1D search strip: initial guess = same x as left (mirrors stereoMatch's USE_INITIAL_FLOW).
    //    Tight window [u_L - stereo_search_radius, u_L] rather than the full disparity range.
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
void StereoTracker::predictWithPrior(const CameraModel& cam, const Sophus::SE3d& T,
                                     std::vector<cv::Point2f>& predicted,
                                     std::vector<double>& lambdas,
                                     std::vector<double>& moved) const {
  const std::size_t n = prev_pts_.size();
  predicted = prev_pts_;
  lambdas.assign(n, -1.0);
  moved.assign(n, -1.0);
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
}

// Keep a track if f·d ≤ (gate_px + f (λ σ_t + |ω| σ_td)) / k, d the angle of its new ray from the
// epipolar arc (angleToEpipolarArc), f the focal length and k the edge scale (1, or 1/cos²θ with
// gate_plane): the gate in pixels at the image centre, widened by the image motion that a
// translation error σ_t causes at inverse range λ and a time-offset error σ_td at rate |ω|.
int StereoTracker::gateWithPrior(const CameraModel& cam, const Sophus::SE3d& T,
                                 const std::vector<cv::Point2f>& curr,
                                 const std::vector<double>& lambdas,
                                 std::vector<uchar>& status) const {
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
    // With gate_plane the whole threshold shrinks by cos²θ (edgeScale): edge down-weighting,
    // tighter than RANSAC at the fisheye edge (math doc §19)
    const double k = params_.prior.gate_plane ? edgeScale(b0, b1) : 1.0;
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
void StereoTracker::rejectOutliers(std::vector<cv::Point2f>& prev, std::vector<cv::Point2f>& curr,
                                   std::vector<uchar>& status) const {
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
void StereoTracker::rejectOutliersOnRays(const std::vector<cv::Point2f>& prev,
                                         const std::vector<cv::Point2f>& curr,
                                         std::vector<uchar>& status) const {
  if (!rig_.has_value()) return;
  const StereoRig& rig = rig_.value();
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

std::vector<Feature> StereoTracker::buildGuidedFeatures(const cv::Mat& left, const cv::Mat& right,
                                                        const std::vector<cv::Point2f>& left_pts,
                                                        const std::vector<int>& ids,
                                                        std::vector<cv::Point2f>& kept_pts) {
  if (!rig_.has_value()) return {};
  const StereoRig& rig = rig_.value();
  const Eigen::Matrix<double, 6, 6>* P_S = P_S_.has_value() ? &P_S_.value() : nullptr;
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
  cv::buildOpticalFlowPyramid(right, right_pyramid_,
                              cv::Size(params_.guided.lk_win, params_.guided.lk_win),
                              params_.guided.lk_levels);
  const bool left_pyramid_ok =
      static_cast<int>(cur_pyramid_.size()) / 2 > params_.guided.lk_levels &&
      params_.lk_win_size >= params_.guided.lk_win;
  const auto todo_matches = matchLeftToRight(
      left, right, rig, todo_px, todo_seeds, P_S, params_.guided,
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
    out.push_back(f);
    kept_pts.push_back(left_pts[i]);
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
