// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/stereo_tracker.hpp"

#include "ekf_vio/logging.hpp"

#include <spdlog/common.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <utility>

namespace ekf_vio {

// ===================== EXPERIMENT switches (scratch only) =====================
namespace {
double envD(const char* k, double d) {
  const char* v = std::getenv(k);
  return v != nullptr ? std::atof(v) : d;
}
struct Exp {
  int pred = static_cast<int>(envD("EXP_PRED", 0));        // 0 none, 1 rotation, 2 rot+trans
  int lk_levels = static_cast<int>(envD("EXP_LK_LEVELS", -1));
  int lk_win = static_cast<int>(envD("EXP_LK_WIN", -1));
  double fb = envD("EXP_FB", 0.0);                          // forward-backward threshold [px]
  int gate = static_cast<int>(envD("EXP_GATE", 0));         // 0 RANSAC, 1 prior gate, 2 both
  double gate_px = envD("EXP_GATE_PX", 1.0);
  double gate_sig_t = envD("EXP_GATE_SIGT", 0.003);         // m, translation error of the prior
  int grid = static_cast<int>(envD("EXP_GRID", 0));         // cell [px], 0 = shipped detector
  int score = static_cast<int>(envD("EXP_SCORE", 0));       // 0 FAST response, 1 Shi-Tomasi
  double min_dist = envD("EXP_MIN_DIST", 8.0);
  int temp = static_cast<int>(envD("EXP_TEMP", 0));  // 0 LK, 1 ECC, 2 NCC grid, 3 NCC + ECC
  int temp_radius = static_cast<int>(envD("EXP_TEMP_RADIUS", 3));
  double temp_min = envD("EXP_TEMP_MIN", 0.8);
  int cell_cap = static_cast<int>(envD("EXP_CELL_CAP", 2));
  int retry = static_cast<int>(envD("EXP_RETRY", 1));  // left-only tracks: full scan every n-th frame
  int fast_low = static_cast<int>(envD("EXP_FAST_LOW", 0));
  int stereo_pred = static_cast<int>(envD("EXP_STEREO_PRED", 0));  // 1 seed moved, 2 + direct LK
  int neigh = static_cast<int>(envD("EXP_NEIGH", 0));       // depth of new corners from neighbours
  double neigh_win = envD("EXP_NEIGH_WIN", 0.5);
  const char* log = std::getenv("EXP_TRACK_LOG");
  FILE* f_track = nullptr;
  FILE* f_frame = nullptr;
  Exp() {
    if (log != nullptr) {
      f_track = std::fopen((std::string(log) + "/track.csv").c_str(), "w");
      f_frame = std::fopen((std::string(log) + "/frame.csv").c_str(), "w");
      std::fprintf(f_track, "frame,id,px,py,rx,ry,fx,fy,cx,cy,lk,inl,lam,fb\n");
      std::fprintf(f_frame, "frame,prev,lk_ok,inl,detected,out,mono,cells\n");
    }
  }
};
Exp& X() {
  static Exp e;
  return e;
}
// timers [s]: 0 pyramid, 1 temporal LK, 2 fb, 3 outlier, 4 detect, 5 stereo, 6 rest
double g_t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
long g_frames = 0;
double nowS() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

StereoTracker::~StereoTracker() {
  if (g_frames == 0) return;
  const double k = 1e3 / static_cast<double>(g_frames);
  std::fprintf(stderr,
               "EXPTIME frames=%ld pyramid=%.3f lk=%.3f fb=%.3f outlier=%.3f detect=%.3f "
               "stereo=%.3f (scan=%.3f lk=%.3f gate=%.3f samples=%.0f) ms/frame\n",
               g_frames, g_t[0] * k, g_t[1] * k, g_t[2] * k, g_t[3] * k, g_t[4] * k, g_t[5] * k,
               g_match_t[0] * k, g_match_t[1] * k, g_match_t[2] * k,
               g_match_t[3] / static_cast<double>(g_frames));
}

// Reject by the distance of the current ray from the arc that the prior predicts:
//   a(λ) = R b + λ t,  λ ∈ [0, 1/r_min]
void StereoTracker::gateWithPrior(const std::vector<cv::Point2f>& prev,
                                  const std::vector<cv::Point2f>& curr,
                                  const std::vector<double>& lambdas,
                                  std::vector<uchar>& status) const {
  if (!rig_ || !prior_) return;
  const StereoRig& rig = *rig_;
  const Eigen::Matrix3d R = prior_->rotationMatrix();
  const Eigen::Vector3d t = prior_->translation();
  const double f = rig.cam0.intrinsics()(0);
  const double lam_max = 1.0 / params_.guided.min_range;
  for (std::size_t i = 0; i < status.size(); ++i) {
    if (!status[i]) continue;
    Eigen::Vector3d bp;
    Eigen::Vector3d bc;
    if (!rig.cam0.unproject(Eigen::Vector2d(prev[i].x, prev[i].y), bp) ||
        !rig.cam0.unproject(Eigen::Vector2d(curr[i].x, curr[i].y), bc)) {
      status[i] = 0;
      continue;
    }
    bp.normalize();
    bc.normalize();
    const Eigen::Vector3d a0 = R * bp;
    const Eigen::Vector3d a1 = (a0 + lam_max * t).normalized();
    const Eigen::Vector3d n = a0.cross(a1);
    const auto ang = [](const Eigen::Vector3d& u, const Eigen::Vector3d& v) {
      return std::atan2(u.cross(v).norm(), u.dot(v));
    };
    double d = 0.0;
    if (n.norm() < 1e-9) {
      d = ang(bc, a0);
    } else {
      const Eigen::Vector3d nh = n.normalized();
      const Eigen::Vector3d q = bc - (bc.dot(nh) * nh);
      if (a0.cross(q).dot(nh) >= 0.0 && q.cross(a1).dot(nh) >= 0.0) {
        d = std::abs(std::asin(std::clamp(bc.dot(nh), -1.0, 1.0)));
      } else {
        d = std::min(ang(bc, a0), ang(bc, a1));
      }
    }
    const double lam = lambdas[i] > 0.0 ? lambdas[i] : 1.0;
    const double thr = X().gate_px + (f * lam * X().gate_sig_t);
    if (d * f > thr) status[i] = 0;
  }
}

// One corner per empty cell, best score first, at least min_dist from every other point
void StereoTracker::detectGrid(const cv::Mat& img, const std::vector<cv::Point2f>& have,
                               std::vector<cv::Point2f>& pts) {
  const int g = X().grid;
  const int gw = (img.cols + g - 1) / g;
  const int gh = (img.rows + g - 1) / g;
  std::vector<int> occ(static_cast<std::size_t>(gw * gh), 0);
  cv::Mat mask = circle_mask_.empty() || circle_mask_.size() != img.size()
                     ? cv::Mat(cv::Mat::ones(img.size(), CV_8U) * 255)
                     : circle_mask_.clone();
  const int md = static_cast<int>(X().min_dist);
  for (const auto& p : have) {
    const int cx = std::clamp(static_cast<int>(p.x) / g, 0, gw - 1);
    const int cy = std::clamp(static_cast<int>(p.y) / g, 0, gh - 1);
    ++occ[static_cast<std::size_t>((cy * gw) + cx)];
    cv::circle(mask, p, md, 0, -1);
  }
  const int need = params_.max_features - static_cast<int>(have.size());
  if (need <= 0) return;
  std::vector<cv::KeyPoint> kps;
  if (X().fast_low > 0) {
    static cv::Ptr<cv::FastFeatureDetector> low = cv::FastFeatureDetector::create(X().fast_low);
    low->detect(img, kps, mask);
  } else {
    fast_detector_->detect(img, kps, mask);
  }
  if (X().score == 1) {
    // Shi-Tomasi: smaller eigenvalue of the 2×2 gradient matrix over a 7×7 window
    for (auto& k : kps) {
      const int x = static_cast<int>(k.pt.x);
      const int y = static_cast<int>(k.pt.y);
      if (x < 5 || y < 5 || x >= img.cols - 5 || y >= img.rows - 5) {
        k.response = 0;
        continue;
      }
      double a = 0;
      double b = 0;
      double c = 0;
      for (int v = y - 3; v <= y + 3; ++v) {
        const uchar* r0 = img.ptr<uchar>(v - 1);
        const uchar* r1 = img.ptr<uchar>(v);
        const uchar* r2 = img.ptr<uchar>(v + 1);
        for (int u = x - 3; u <= x + 3; ++u) {
          const double ix = 0.5 * (r1[u + 1] - r1[u - 1]);
          const double iy = 0.5 * (r2[u] - r0[u]);
          a += ix * ix;
          b += ix * iy;
          c += iy * iy;
        }
      }
      k.response = static_cast<float>(0.5 * ((a + c) - std::sqrt(((a - c) * (a - c)) + (4 * b * b))));
    }
  }
  std::ranges::sort(kps, [](auto& a, auto& b) { return a.response > b.response; });
  // Pass 1: the best corner of every empty cell.  Pass 2: fill up, best first.
  std::vector<cv::Point2f> chosen;
  const auto far = [&](const cv::Point2f& p) {
    for (const auto& q : chosen) {
      const cv::Point2f d = p - q;
      if ((d.x * d.x) + (d.y * d.y) < X().min_dist * X().min_dist) return false;
    }
    return true;
  };
  std::vector<uchar> used(kps.size(), 0);
  for (int pass = 0; pass < 2 && static_cast<int>(chosen.size()) < need; ++pass) {
    for (std::size_t i = 0; i < kps.size() && static_cast<int>(chosen.size()) < need; ++i) {
      if (used[i]) continue;
      const int cx = std::clamp(static_cast<int>(kps[i].pt.x) / g, 0, gw - 1);
      const int cy = std::clamp(static_cast<int>(kps[i].pt.y) / g, 0, gh - 1);
      int& o = occ[static_cast<std::size_t>((cy * gw) + cx)];
      if (pass == 0 && o > 0) continue;
      if (pass == 1 && (o >= X().cell_cap || kps[i].response < static_cast<float>(params_.fast_threshold) * (X().score == 1 ? 0.0f : 1.0f))) continue;
      if (!far(kps[i].pt)) continue;
      used[i] = 1;
      ++o;
      chosen.push_back(kps[i].pt);
    }
  }
  pts = chosen;
}
// =============================================================================

// ---------------------------------------------------------------------------
StereoTracker::StereoTracker(StereoCamera cam, const Params& p)
    : cam_(std::move(cam)),
      params_(p),
      fast_detector_(cv::FastFeatureDetector::create(p.fast_threshold)) {}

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

  const int lk_levels = X().lk_levels >= 0 ? X().lk_levels : params_.lk_max_level;
  const int lk_win = X().lk_win > 0 ? X().lk_win : params_.lk_win_size;
  const double t_p0 = nowS();
  cv::buildOpticalFlowPyramid(img_left, cur_pyramid_, cv::Size(lk_win, lk_win), lk_levels);
  g_t[0] += nowS() - t_p0;
  ++g_frames;
  std::vector<cv::Point2f> g_rot = prev_pts_;
  std::vector<cv::Point2f> g_full = prev_pts_;
  std::vector<double> lam_prev(prev_pts_.size(), -1.0);
  std::vector<float> fb_err(prev_pts_.size(), -1.0f);
  pred_lambda_.clear();
  if (rig_ && prior_ && !prev_pts_.empty()) {
    const Eigen::Matrix3d R = prior_->rotationMatrix();
    const Eigen::Vector3d t = prior_->translation();
    std::vector<double> known;
    for (std::size_t i = 0; i < prev_pts_.size(); ++i) {
      const auto it = inv_range_.find(prev_ids_[i]);
      if (it != inv_range_.end() && it->second > 0.0) {
        lam_prev[i] = it->second;
        known.push_back(it->second);
      }
    }
    double lam_med = 0.0;
    if (!known.empty()) {
      std::nth_element(known.begin(), known.begin() + static_cast<long>(known.size() / 2),
                       known.end());
      lam_med = known[known.size() / 2];
    }
    for (std::size_t i = 0; i < prev_pts_.size(); ++i) {
      Eigen::Vector3d b;
      if (!rig_->cam0.unproject(Eigen::Vector2d(prev_pts_[i].x, prev_pts_[i].y), b)) continue;
      b.normalize();
      Eigen::Vector2d uv;
      if (rig_->cam0.project(R * b, uv) && rig_->cam0.inImage(uv, 1.0))
        g_rot[i] = cv::Point2f(static_cast<float>(uv.x()), static_cast<float>(uv.y()));
      const double lam = lam_prev[i] > 0.0 ? lam_prev[i] : lam_med;
      const Eigen::Vector3d a = (R * b) + (lam * t);
      if (rig_->cam0.project(a, uv) && rig_->cam0.inImage(uv, 1.0)) {
        g_full[i] = cv::Point2f(static_cast<float>(uv.x()), static_cast<float>(uv.y()));
      } else {
        g_full[i] = g_rot[i];
      }
      if (lam_prev[i] > 0.0) pred_lambda_[prev_ids_[i]] = lam_prev[i] / a.norm();
    }
  }

  if (!prev_pyramid_.empty() && !prev_pts_.empty()) {
    std::vector<float> err;
    const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
    const bool use_pred = X().pred > 0 && rig_ && prior_;
    curr_pts = X().pred == 1 ? g_rot : (X().pred >= 2 ? g_full : prev_pts_);
    const double t_l0 = nowS();
    g_match_ecc = static_cast<int>(envD("EXP_STEREO_ECC", 0));
    if (X().temp > 0 && !prev_img_.empty()) {
      status_temporal.assign(prev_pts_.size(), 0);
      for (std::size_t i = 0; i < prev_pts_.size(); ++i) {
        double sc = 0.0;
        cv::Point2f q = curr_pts[i];
        if (alignPatch(prev_img_, img_left, prev_pts_[i], q, lk_win, X().temp, X().temp_radius,
                       sc) &&
            sc >= X().temp_min) {
          curr_pts[i] = q;
          status_temporal[i] = 1;
        }
      }
    } else {
    cv::calcOpticalFlowPyrLK(prev_pyramid_, cur_pyramid_, prev_pts_, curr_pts, status_temporal, err,
                               cv::Size(lk_win, lk_win), lk_levels, criteria,
                               use_pred ? cv::OPTFLOW_USE_INITIAL_FLOW : 0);
    }
    if (X().temp == 0 && envD("EXP_LK_SCORE", 0.0) > 0.0 && !prev_img_.empty()) {
      const double thr = envD("EXP_LK_SCORE", 0.0);
      for (std::size_t i = 0; i < prev_pts_.size(); ++i) {
        if (!status_temporal[i]) continue;
        double sc = 0.0;
        cv::Point2f q = curr_pts[i];
        if (!alignPatch(prev_img_, img_left, prev_pts_[i], q, lk_win, 4, 0, sc) || sc < thr)
          status_temporal[i] = 0;
      }
    }
    const double t_l1 = nowS();
    g_t[1] += t_l1 - t_l0;
    for (std::size_t i = 0; i < curr_pts.size(); ++i) {
      if (status_temporal[i] && (curr_pts[i].x < 1 || curr_pts[i].y < 1 ||
                                 curr_pts[i].x > img_left.cols - 2 || curr_pts[i].y > img_left.rows - 2))
        status_temporal[i] = 0;
    }
    if (X().fb > 0.0 || X().f_track != nullptr) {
      std::vector<cv::Point2f> back = prev_pts_;
      std::vector<uchar> st_b;
      cv::calcOpticalFlowPyrLK(cur_pyramid_, prev_pyramid_, curr_pts, back, st_b, err,
                               cv::Size(lk_win, lk_win), lk_levels, criteria,
                               cv::OPTFLOW_USE_INITIAL_FLOW);
      for (std::size_t i = 0; i < back.size(); ++i) {
        if (!status_temporal[i]) continue;
        const cv::Point2f d = back[i] - prev_pts_[i];
        fb_err[i] = st_b[i] ? std::sqrt((d.x * d.x) + (d.y * d.y)) : 99.0f;
        if (X().fb > 0.0 && fb_err[i] > X().fb) status_temporal[i] = 0;
      }
      g_t[2] += nowS() - t_l1;
    }

    auto n_lk_ok = std::ranges::count_if(status_temporal, [](auto s) { return s > 0; });
    status_lk = status_temporal;

    const double t_o0 = nowS();
    if (curr_pts.size() >= 5) {
      if (rig_) {
        if (X().gate == 0 || X().gate == 2 || !prior_)
          rejectOutliersOnRays(prev_pts_, curr_pts, status_temporal);
        if (X().gate >= 1) gateWithPrior(prev_pts_, curr_pts, lam_prev, status_temporal);
      } else {
        rejectOutliers(prev_pts_, curr_pts, status_temporal);
      }
    }
    g_t[3] += nowS() - t_o0;
    if (X().f_track != nullptr) {
      for (std::size_t i = 0; i < prev_pts_.size(); ++i) {
        std::fprintf(X().f_track, "%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%.4f,%.3f\n",
                     frame_count_, prev_ids_[i], prev_pts_[i].x, prev_pts_[i].y, g_rot[i].x,
                     g_rot[i].y, g_full[i].x, g_full[i].y, curr_pts[i].x, curr_pts[i].y,
                     static_cast<int>(status_lk[i]), static_cast<int>(status_temporal[i]),
                     lam_prev[i], fb_err[i]);
      }
    }
    (void)n_lk_ok;
  }

  // -----------------------------------------------------------------------
  // 2. Detect new features if we lost too many
  // -----------------------------------------------------------------------
  auto valid_count = std::ranges::count_if(status_temporal, [](auto s) { return s > 0; });

  std::vector<cv::Point2f> new_pts;
  const double t_d0 = nowS();
  if (X().grid > 0) {
    std::vector<cv::Point2f> have;
    for (std::size_t i = 0; i < status_temporal.size(); ++i)
      if (status_temporal[i]) have.push_back(curr_pts[i]);
    detectGrid(img_left, have, new_pts);
  } else if (valid_count < params_.max_features / 2) {
    detectNew(img_left, new_pts);
    get_logger()->debug("[Tracker] detect new: {} new features (tracked={} < threshold={})",
                        new_pts.size(), valid_count, params_.max_features / 2);
  }

  g_t[4] += nowS() - t_d0;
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
    const double t_s0 = nowS();
    features = buildGuidedFeatures(img_left, img_right, left_pts_all, ids_all, kept);
    g_t[5] += nowS() - t_s0;
    if (X().f_frame != nullptr) {
      std::fprintf(X().f_frame, "%d,%d,%d,%d,%d,%d,%d,0\n", frame_count_, n_prev,
                   static_cast<int>(std::ranges::count_if(status_lk, [](auto q) { return q > 0; })),
                   static_cast<int>(valid_count), static_cast<int>(new_pts.size()),
                   static_cast<int>(features.size()), stats_.mono);
    }
    for (const auto& f : features) {
      record(f.id, cv::Point2f(static_cast<float>(f.u_l), static_cast<float>(f.v_l)),
             cv::Point2f(static_cast<float>(f.u_l), static_cast<float>(f.v_l)),
             PointOutcome::kTracked);
    }
    stats_.output = static_cast<int>(features.size());
    std::swap(prev_pyramid_, cur_pyramid_);
    prev_img_ = img_left.clone();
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
    record(feat.id, origin_all[i], left_pts_all[i],
           ids_all[i] >= 0 ? PointOutcome::kTracked : PointOutcome::kNew);

    good_left_pts.push_back(left_pts_all[i]);
  }

  stats_.disparity_failed = n_disparity_fail;
  stats_.depth_failed = n_depth_fail;
  stats_.output = static_cast<int>(features.size());

  get_logger()->debug(
      "[Tracker] triangulate: {} ok  |  disparity_fail={}  depth_fail={}  total_out={}",
      features.size(), n_disparity_fail, n_depth_fail, features.size());

  // -----------------------------------------------------------------------
  // 6. Update state for next iteration
  // -----------------------------------------------------------------------
  // Build and cache the pyramid for img_left so the next temporal LK call
  // can use it directly without rebuilding (saves one pyramid build/frame).
  cv::buildOpticalFlowPyramid(img_left, prev_pyramid_,
                              cv::Size(params_.lk_win_size, params_.lk_win_size),
                              params_.lk_max_level);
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
  for (std::size_t i = 0; i < left_pts.size(); ++i) {
    px[i] = Eigen::Vector2d(left_pts[i].x, left_pts[i].y);
    if (ids[i] >= 0) {
      const auto it = inv_range_.find(ids[i]);
      if (it != inv_range_.end()) seeds[i] = it->second;
      if (X().stereo_pred >= 1) {
        const auto ip = pred_lambda_.find(ids[i]);
        if (ip != pred_lambda_.end()) seeds[i] = ip->second;
      }
    }
  }
  std::vector<GuidedMatch> matches;
  if (X().stereo_pred >= 2 || X().neigh > 0) {
    // Pass 1: seeded features (direct LK from the predicted pixel if stereo_pred = 2)
    GuidedMatchParams gp = params_.guided;
    gp.direct = X().stereo_pred >= 2;
    std::vector<Eigen::Vector2d> px1;
    std::vector<double> s1;
    std::vector<std::size_t> i1;
    for (std::size_t i = 0; i < px.size(); ++i) {
      if (seeds[i] > 0.0) {
        px1.push_back(px[i]);
        s1.push_back(seeds[i]);
        i1.push_back(i);
      }
    }
    matches.assign(px.size(), GuidedMatch{});
    const auto m1 = matchLeftToRight(left, right, rig, px1, s1, P_S, gp);
    for (std::size_t k = 0; k < i1.size(); ++k)
      matches[i1[k]] = m1[k];
    // Pass 2: the rest.  Seeded failures get the shipped seeded search; corners without a
    // seed get the median inverse range of their 5 nearest matched neighbours (neigh = 1).
    std::vector<Eigen::Vector2d> px2;
    std::vector<double> s2;
    std::vector<std::size_t> i2;
    for (std::size_t i = 0; i < px.size(); ++i) {
      if (matches[i].ok) continue;
      double seed = seeds[i];
      if (seed <= 0.0 && X().neigh > 0) {
        std::vector<std::pair<double, double>> nb;
        for (std::size_t k = 0; k < i1.size(); ++k) {
          if (!m1[k].ok || m1[k].lambda <= 0.0) continue;
          nb.emplace_back((px1[k] - px[i]).squaredNorm(), m1[k].lambda);
        }
        if (nb.size() >= 3) {
          const std::size_t kk = std::min<std::size_t>(5, nb.size());
          std::partial_sort(nb.begin(), nb.begin() + static_cast<long>(kk), nb.end());
          std::vector<double> l;
          for (std::size_t q = 0; q < kk; ++q)
            l.push_back(nb[q].second);
          std::ranges::sort(l);
          seed = l[kk / 2];
        }
      }
      if (seeds[i] <= 0.0 && ids[i] >= 0 && X().retry > 1 &&
          (ids[i] + frame_count_) % X().retry != 0)
        continue;
      px2.push_back(px[i]);
      s2.push_back(seed);
      i2.push_back(i);
    }
    GuidedMatchParams gp2 = params_.guided;
    if (X().neigh > 0) gp2.seed_window = X().neigh_win;
    const auto m2 = matchLeftToRight(left, right, rig, px2, s2, P_S, gp2);
    std::vector<Eigen::Vector2d> px3;
    std::vector<double> s3;
    std::vector<std::size_t> i3;
    for (std::size_t k = 0; k < i2.size(); ++k) {
      matches[i2[k]] = m2[k];
      if (!m2[k].ok && s2[k] > 0.0 && seeds[i2[k]] <= 0.0) {  // neighbour seed failed: full scan
        px3.push_back(px2[k]);
        s3.push_back(-1.0);
        i3.push_back(i2[k]);
      }
    }
    if (!px3.empty()) {
      const auto m3 = matchLeftToRight(left, right, rig, px3, s3, P_S, params_.guided);
      for (std::size_t k = 0; k < i3.size(); ++k)
        matches[i3[k]] = m3[k];
    }
  } else {
    matches = matchLeftToRight(left, right, rig, px, seeds, P_S, params_.guided);
  }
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
    out.push_back(f);
    kept_pts.push_back(left_pts[i]);
  }
  inv_range_ = std::move(next_range);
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
