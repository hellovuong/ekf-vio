// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/stereo_tracker.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <unordered_set>

namespace {

ekf_vio::StereoCamera makeCamera() {
  ekf_vio::StereoCamera cam;
  cam.fx = 436.0;
  cam.fy = 436.0;
  cam.cx = 320.0;
  cam.cy = 240.0;
  cam.baseline = 0.11;
  cam.T_cam_imu = Sophus::SE3d();
  return cam;
}

void makeShiftedStereoPair(int w, int h, int disparity_px, cv::Mat& left, cv::Mat& right) {
  left = cv::Mat(h, w, CV_8U);
  cv::RNG rng(7);
  rng.fill(left, cv::RNG::UNIFORM, 0, 255);

  right = cv::Mat::zeros(h, w, CV_8U);
  // right(u, v) = left(u + d, v)  => correspondence: u_r = u_l - d
  left.colRange(disparity_px, w).copyTo(right.colRange(0, w - disparity_px));
}

// Right image shifted both horizontally (disparity) and vertically (row_shift_px).
// Used to exercise epipolar-violation rejection in the LK stereo matcher.
void makeShiftedStereoPairWithRowOffset(int w, int h, int disparity_px, int row_shift_px,
                                        cv::Mat& left, cv::Mat& right) {
  makeShiftedStereoPair(w, h, disparity_px, left, right);
  const cv::Mat M = cv::Mat(cv::Matx23d(1, 0, 0, 0, 1, static_cast<double>(row_shift_px)));
  cv::warpAffine(right, right, M, right.size());
}

double medianDepth(const std::vector<ekf_vio::Feature>& features) {
  std::vector<double> z;
  z.reserve(features.size());
  for (const auto& f : features)
    z.push_back(f.p_c.z());
  std::ranges::sort(z);
  return z[z.size() / 2];
}

}  // namespace

TEST(StereoTrackerTest, TriangulatesExpectedDepthFromKnownDisparity) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker::Params p;
  p.max_features = 300;
  p.fast_threshold = 15;
  p.min_disparity = 2.0;
  p.max_disparity = 120.0;

  ekf_vio::StereoTracker tracker(cam, p);

  cv::Mat left;
  cv::Mat right;
  const int disparity_px = 28;
  makeShiftedStereoPair(640, 480, disparity_px, left, right);

  const auto features = tracker.track(left, right);
  ASSERT_GT(features.size(), 80u);

  const double expected_z = cam.fx * cam.baseline / static_cast<double>(disparity_px);
  const double med_z = medianDepth(features);
  EXPECT_NEAR(med_z, expected_z, 0.25);
}

// ---------------------------------------------------------------------------
// ZNCC-specific tests
// ---------------------------------------------------------------------------

// ZNCC uses zero-mean NCC which subtracts the per-patch mean before
// correlation, making it invariant to uniform brightness scaling between
// the left and right cameras.  Plain SAD would fail this test.
TEST(StereoTrackerZncc, IlluminationInvariantMatch) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker::Params p;
  p.max_features = 300;
  p.fast_threshold = 15;
  p.min_disparity = 2.0;
  p.max_disparity = 120.0;

  ekf_vio::StereoTracker tracker(cam, p);

  cv::Mat left;
  cv::Mat right;
  const int disparity_px = 28;
  makeShiftedStereoPair(640, 480, disparity_px, left, right);

  // Scale right image by 1.5x to simulate different camera gain.
  // ZNCC subtracts the patch mean so this should not affect matching quality.
  cv::Mat right_gained;
  right.convertTo(right_gained, CV_8U, 1.5, 0);

  const auto features = tracker.track(left, right_gained);

  ASSERT_GT(features.size(), 40u);
  const double expected_z = cam.fx * cam.baseline / static_cast<double>(disparity_px);
  EXPECT_NEAR(medianDepth(features), expected_z, 0.5);
}

// A random-noise right image has no structural correlation with the left.
// The NCC acceptance threshold (≥ 0.85) should reject all candidates,
// yielding zero (or near-zero) matched features.
TEST(StereoTrackerZncc, RejectsRandomRightImage) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker::Params p;
  p.max_features = 300;
  p.fast_threshold = 15;
  p.min_disparity = 1.0;
  p.max_disparity = 200.0;

  ekf_vio::StereoTracker tracker(cam, p);

  cv::Mat left;
  cv::Mat dummy;
  makeShiftedStereoPair(640, 480, 20, left, dummy);  // only need left

  cv::Mat right_noise(480, 640, CV_8U);
  cv::RNG rng(42);
  rng.fill(right_noise, cv::RNG::UNIFORM, 0, 255);

  const auto features = tracker.track(left, right_noise);

  EXPECT_LT(features.size(), 5u);
}

// When the true disparity exceeds stereo_search_radius the search strip
// [u_L - search_radius, u_L] never covers the true right-image position,
// so no candidates pass the NCC threshold.
TEST(StereoTrackerZncc, LargeDisparityBeyondSearchRadiusRejected) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker::Params p;
  p.max_features = 300;
  p.fast_threshold = 15;
  p.min_disparity = 1.0;
  p.max_disparity = 200.0;
  p.stereo_search_radius = 20;  // tight window

  ekf_vio::StereoTracker tracker(cam, p);

  cv::Mat left;
  cv::Mat right;
  // True disparity 60 px >> search_radius 20 px → strip misses the match.
  makeShiftedStereoPair(640, 480, 60, left, right);

  const auto features = tracker.track(left, right);

  EXPECT_LT(features.size(), 5u);
}

// Smooth texture moved by a fraction of a pixel: the left points sit at sub-pixel positions after
// the second frame (optical flow), and the right image is the left one shifted by a non-integer
// disparity.  The ZNCC matcher cuts its template at the rounded left pixel, so the right pixel
// must carry the left sub-pixel part; before that fix the error was the rounding of u_l.
TEST(StereoTrackerZncc, KeepsLeftSubPixelPart) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker::Params p;
  p.max_features = 200;
  p.fast_threshold = 10;
  p.min_disparity = 1.0;
  p.max_disparity = 120.0;
  ekf_vio::StereoTracker tracker(cam, p);

  // Sum of Gaussian blobs evaluated exactly at the shifted position (no resampling error)
  struct Blob {
    double u, v, a, s;
  };
  std::vector<Blob> blobs;
  blobs.reserve(6000);
  cv::RNG rng(11);
  for (int k = 0; k < 6000; ++k) {
    // Sequenced draws: the order of the four uniforms fixes the texture
    const double u = rng.uniform(-40.0, 680.0);
    const double v = rng.uniform(-20.0, 500.0);
    const double a = rng.uniform(-1.0, 1.0);
    const double s = rng.uniform(1.5, 4.0);
    blobs.push_back({.u = u, .v = v, .a = a, .s = s});
  }
  // img(u, v) = texture(u + s, v): content moves left by s
  const auto shifted = [&](double s) {
    cv::Mat acc = cv::Mat::zeros(480, 640, CV_64F);
    for (const auto& b : blobs) {
      const int r = static_cast<int>(std::ceil(3.0 * b.s));
      for (int v = std::max(0, static_cast<int>(b.v) - r);
           v <= std::min(479, static_cast<int>(b.v) + r); ++v) {
        for (int u = std::max(0, static_cast<int>(b.u - s) - r);
             u <= std::min(639, static_cast<int>(b.u - s) + r); ++u) {
          const double du = u + s - b.u;
          const double dv = v - b.v;
          acc.at<double>(v, u) += b.a * std::exp(-((du * du) + (dv * dv)) / (2.0 * b.s * b.s));
        }
      }
    }
    cv::Mat out;
    acc.convertTo(out, CV_8U, 60.0, 128.0);
    return out;
  };
  constexpr double kDisparity = 17.3;
  (void)tracker.track(shifted(0.0), shifted(kDisparity));
  const auto features = tracker.track(shifted(0.37), shifted(0.37 + kDisparity));

  double sum2 = 0.0;
  int n = 0;
  int fractional = 0;
  for (const auto& f : features) {
    if (f.u_l < 40.0 || f.u_l > 600.0) continue;
    const double frac = f.u_l - std::round(f.u_l);
    fractional += static_cast<int>(std::abs(frac) > 0.1);
    const double e = (f.u_l - f.u_r) - kDisparity;
    sum2 += e * e;
    ++n;
  }
  ASSERT_GT(n, 50);
  EXPECT_GT(fractional, n / 2);  // the test needs left points off the integer grid
  EXPECT_LT(std::sqrt(sum2 / n), 0.05);
}

// The right image is also a quarter pixel lower: the two-dimensional refinement measures v_r.
TEST(StereoTrackerZncc, MeasuresVerticalOffsetOfTheRightImage) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker::Params p;
  p.max_features = 200;
  p.fast_threshold = 10;
  p.min_disparity = 1.0;
  p.max_disparity = 120.0;
  ekf_vio::StereoTracker tracker(cam, p);

  // Sum of Gaussian blobs evaluated exactly at the shifted position (no resampling error)
  struct Blob {
    double u, v, a, s;
  };
  std::vector<Blob> blobs;
  blobs.reserve(6000);
  cv::RNG rng(11);
  for (int k = 0; k < 6000; ++k) {
    // Sequenced draws: the order of the four uniforms fixes the texture
    const double u = rng.uniform(-40.0, 680.0);
    const double v = rng.uniform(-20.0, 500.0);
    const double a = rng.uniform(-1.0, 1.0);
    const double s = rng.uniform(1.5, 4.0);
    blobs.push_back({.u = u, .v = v, .a = a, .s = s});
  }
  // img(u, v) = texture(u + s, v): content moves left by s
  const auto shifted = [&](double s, double dv = 0.0) {
    cv::Mat acc = cv::Mat::zeros(480, 640, CV_64F);
    for (const auto& b : blobs) {
      const int r = static_cast<int>(std::ceil(3.0 * b.s));
      for (int v = std::max(0, static_cast<int>(b.v) - r);
           v <= std::min(479, static_cast<int>(b.v) + r); ++v) {
        for (int u = std::max(0, static_cast<int>(b.u - s) - r);
             u <= std::min(639, static_cast<int>(b.u - s) + r); ++u) {
          const double du = u + s - b.u;
          const double dv_ = v + dv - b.v;
          acc.at<double>(v, u) += b.a * std::exp(-((du * du) + (dv_ * dv_)) / (2.0 * b.s * b.s));
        }
      }
    }
    cv::Mat out;
    acc.convertTo(out, CV_8U, 60.0, 128.0);
    return out;
  };
  constexpr double kDisparity = 17.3;
  constexpr double kRowOffset = 0.25;  // right content one quarter pixel lower, like TUM-VI
  (void)tracker.track(shifted(0.0), shifted(kDisparity, -kRowOffset));
  const auto features = tracker.track(shifted(0.37), shifted(0.37 + kDisparity, -kRowOffset));

  double sum2 = 0.0;
  double sum2_v = 0.0;
  int n = 0;
  int fractional = 0;
  for (const auto& f : features) {
    if (f.u_l < 40.0 || f.u_l > 600.0) continue;
    const double frac = f.u_l - std::round(f.u_l);
    fractional += static_cast<int>(std::abs(frac) > 0.1);
    const double e = (f.u_l - f.u_r) - kDisparity;
    sum2 += e * e;
    const double ev = (f.v_r - f.v_l) - kRowOffset;
    sum2_v += ev * ev;
    ++n;
  }
  ASSERT_GT(n, 50);
  EXPECT_GT(fractional, n / 2);  // the test needs left points off the integer grid
  EXPECT_LT(std::sqrt(sum2 / n), 0.05);
  EXPECT_LT(std::sqrt(sum2_v / n), 0.05);
}

// ---------------------------------------------------------------------------
// LK optical-flow stereo tests  (params_.use_lk_stereo = true)
// ---------------------------------------------------------------------------

// LK stereo should find correct disparity on a horizontally-shifted synthetic
// pair, producing the expected triangulated depth.
TEST(StereoTrackerLkStereo, MatchesKnownDisparity) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker::Params p;
  p.max_features = 300;
  p.fast_threshold = 15;
  p.min_disparity = 2.0;
  p.max_disparity = 120.0;
  p.use_lk_stereo = true;

  ekf_vio::StereoTracker tracker(cam, p);

  cv::Mat left;
  cv::Mat right;
  const int disparity_px = 28;
  makeShiftedStereoPair(640, 480, disparity_px, left, right);

  const auto features = tracker.track(left, right);

  ASSERT_GT(features.size(), 40u);
  const double expected_z = cam.fx * cam.baseline / static_cast<double>(disparity_px);
  EXPECT_NEAR(medianDepth(features), expected_z, 0.5);
}

// The LK stereo matcher enforces the epipolar constraint: it rejects any match
// where |Δv| > epipolar_thresh_px.  A right image shifted several rows down
// should produce very few surviving features.
TEST(StereoTrackerLkStereo, RejectsEpipolarViolation) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker::Params p;
  p.max_features = 300;
  p.fast_threshold = 15;
  p.min_disparity = 1.0;
  p.max_disparity = 200.0;
  p.epipolar_thresh_px = 2.0;
  p.use_lk_stereo = true;

  ekf_vio::StereoTracker tracker(cam, p);

  cv::Mat left;
  cv::Mat right;
  // Right image shifted 10 rows down — far beyond the 2 px epipolar threshold.
  makeShiftedStereoPairWithRowOffset(640, 480, 20, 10, left, right);

  const auto features = tracker.track(left, right);

  EXPECT_LT(features.size(), 5u);
}

// ---------------------------------------------------------------------------

TEST(StereoTrackerTest, KeepsFeatureIdsAcrossFrames) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker::Params p;
  p.max_features = 300;
  p.fast_threshold = 15;
  p.min_disparity = 2.0;
  p.max_disparity = 120.0;

  ekf_vio::StereoTracker tracker(cam, p);

  cv::Mat left;
  cv::Mat right;
  makeShiftedStereoPair(640, 480, 24, left, right);

  const auto f1 = tracker.track(left, right);
  const auto f2 = tracker.track(left, right);  // same pair -> IDs should persist

  ASSERT_GT(f1.size(), 80u);
  ASSERT_GT(f2.size(), 80u);

  std::unordered_set<int> ids1;
  for (const auto& f : f1)
    ids1.insert(f.id);

  int overlap = 0;
  for (const auto& f : f2) {
    if (ids1.contains(f.id)) ++overlap;
  }

  const int denom = std::min(static_cast<int>(f1.size()), static_cast<int>(f2.size()));
  EXPECT_GT(overlap, static_cast<int>(0.8 * denom));
}

// Every point ends in exactly one bin, the per-point diagnostics agree with
// the counters, and enabling them does not change the output.
TEST(StereoTrackerTest, DiagnosticsAccountForEveryPoint) {
  using Outcome = ekf_vio::StereoTracker::PointOutcome;
  ekf_vio::StereoTracker::Params p;
  p.max_features = 200;
  p.min_disparity = 2.0;
  ekf_vio::StereoTracker plain(makeCamera(), p);
  ekf_vio::StereoTracker traced(makeCamera(), p);
  traced.setDiagnostics(true);

  cv::Mat left;
  cv::Mat right;
  makeShiftedStereoPair(640, 480, 28, left, right);
  cv::GaussianBlur(left, left, {5, 5}, 1.5);
  cv::GaussianBlur(right, right, {5, 5}, 1.5);
  int lost = 0;
  for (int frame = 0; frame < 4; ++frame) {
    // Frame 2 covers part of the scene, so some points cannot be followed
    if (frame == 2) {
      left.rowRange(0, 200).setTo(0);
      right.rowRange(0, 200).setTo(0);
    }
    const auto expected = plain.track(left, right);
    const auto features = traced.track(left, right);
    ASSERT_EQ(features.size(), expected.size());
    for (std::size_t i = 0; i < features.size(); ++i) {
      EXPECT_EQ(features[i].id, expected[i].id);
      EXPECT_EQ(features[i].u_l, expected[i].u_l);
      EXPECT_EQ(features[i].u_r, expected[i].u_r);
    }
    EXPECT_TRUE(plain.lastDiagnostics().empty());

    const auto& s = traced.lastStats();
    const auto& points = traced.lastDiagnostics();
    const auto count = [&](Outcome o) {
      return static_cast<int>(
          std::ranges::count(points, o, &ekf_vio::StereoTracker::PointDiagnostic::outcome));
    };
    EXPECT_EQ(static_cast<int>(points.size()), s.previous + s.detected);
    EXPECT_EQ(count(Outcome::kTracked) + count(Outcome::kNew), s.output);
    EXPECT_EQ(s.output, static_cast<int>(features.size()));
    EXPECT_EQ(count(Outcome::kLkLost), s.lk_lost);
    EXPECT_EQ(count(Outcome::kRansacOutlier), s.ransac_rejected);
    EXPECT_EQ(count(Outcome::kStereoFailed), s.stereo_failed);
    EXPECT_EQ(count(Outcome::kDisparityFailed), s.disparity_failed);
    EXPECT_EQ(count(Outcome::kDepthFailed), s.depth_failed);
    lost += s.previous + s.detected - s.output;
  }
  EXPECT_GT(lost, 0);
}
