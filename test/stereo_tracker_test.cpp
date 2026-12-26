// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/stereo_tracker.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <optional>
#include <unordered_map>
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

// ---------------------------------------------------------------------------
// Motion prior (frontend stage 1)
// ---------------------------------------------------------------------------
namespace {

// A stereo pair of a textured plane 2 m in front of the camera, and the same scene after the
// rig turned by `yaw` about the left camera's y axis.  The new left image is the old one under
// the rotation homography K R K⁻¹, exact for any depth; the right images are the left ones
// shifted by the plane's disparity (approximate after the turn, which does not matter for the
// temporal tracking tested here).
struct TurnedScene {
  cv::Mat left0, right0, left1, right1;
  cv::Matx33d H;  // previous left pixel → new left pixel
  Sophus::SE3d T_c1_c0;
};

TurnedScene makeTurnedScene(const ekf_vio::StereoCamera& cam, double yaw) {
  TurnedScene s;
  constexpr int kDisparity = 24;  // fx · baseline / 2 m
  makeShiftedStereoPair(640, 480, kDisparity, s.left0, s.right0);
  cv::GaussianBlur(s.left0, s.left0, {5, 5}, 1.5);
  cv::GaussianBlur(s.right0, s.right0, {5, 5}, 1.5);
  s.T_c1_c0 = Sophus::SE3d(Sophus::SO3d::rotY(yaw), Eigen::Vector3d::Zero());
  const Eigen::Matrix3d K =
      (Eigen::Matrix3d() << cam.fx, 0.0, cam.cx, 0.0, cam.fy, cam.cy, 0.0, 0.0, 1.0).finished();
  const Eigen::Matrix3d H = K * s.T_c1_c0.rotationMatrix() * K.inverse();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c)
      s.H(r, c) = H(r, c);
  }
  cv::warpPerspective(s.left0, s.left1, cv::Mat(s.H), s.left0.size(), cv::INTER_CUBIC);
  s.right1 = cv::Mat::zeros(s.left1.size(), CV_8U);
  s.left1.colRange(kDisparity, s.left1.cols)
      .copyTo(s.right1.colRange(0, s.left1.cols - kDisparity));
  return s;
}

cv::Point2d apply(const cv::Matx33d& H, double u, double v) {
  const cv::Vec3d q = H * cv::Vec3d(u, v, 1.0);
  return {q[0] / q[2], q[1] / q[2]};
}

ekf_vio::StereoTracker::Params priorTestParams() {
  ekf_vio::StereoTracker::Params p;
  p.max_features = 200;
  p.min_disparity = 2.0;
  return p;
}

}  // namespace

// A 0.12 rad turn moves the image by ~52 px.  With the prior the flow starts at the predicted
// pixel and one pyramid level above the base is enough; the features keep their ids and land
// where the homography puts them, with RANSAC (default) and with the gate.
namespace {
class StereoTrackerPriorGate : public ::testing::TestWithParam<bool> {};
}  // namespace

TEST_P(StereoTrackerPriorGate, TracksALargeTurnFromThePrediction) {
  const auto cam = makeCamera();
  const TurnedScene sc = makeTurnedScene(cam, 0.12);
  auto params = priorTestParams();
  params.prior.gate = GetParam();
  ekf_vio::StereoTracker tracker(cam, params);
  const auto f0 = tracker.track(sc.left0, sc.right0);
  ASSERT_GT(f0.size(), 100u);
  tracker.setMotionPrior(sc.T_c1_c0);
  const auto f1 = tracker.track(sc.left1, sc.right1);
  const auto& st = tracker.lastStats();
  EXPECT_TRUE(st.prior_used);
  EXPECT_FALSE(st.gate_fallback);

  std::unordered_map<int, cv::Point2d> before;
  for (const auto& f : f0)
    before[f.id] = {f.u_l, f.v_l};
  int expected = 0;  // features whose new position is inside the image
  for (const auto& f : f0) {
    const cv::Point2d q = apply(sc.H, f.u_l, f.v_l);
    if (q.x > 20 && q.y > 20 && q.x < 620 && q.y < 460) ++expected;
  }
  int kept = 0;
  int wrong = 0;  // more than 0.5 px from the true position
  double err2 = 0.0;
  for (const auto& f : f1) {
    const auto it = before.find(f.id);
    if (it == before.end()) continue;
    const cv::Point2d q = apply(sc.H, it->second.x, it->second.y);
    const double e2 = ((f.u_l - q.x) * (f.u_l - q.x)) + ((f.v_l - q.y) * (f.v_l - q.y));
    ++kept;
    if (e2 > 0.25) {
      ++wrong;
      continue;
    }
    err2 += e2;
  }
  ASSERT_GT(kept, wrong);
  EXPECT_GT(kept - wrong, static_cast<int>(0.9 * expected));
  EXPECT_LT(std::sqrt(err2 / (kept - wrong)), 0.25);  // px RMS, mostly image interpolation
  // Under a pure rotation the essential matrix is degenerate, so RANSAC passes a few tracks that
  // optical flow got wrong (here ~4 %, near the border); the gate rejects them all.
  if (GetParam()) {
    EXPECT_EQ(wrong, 0);
  } else {
    EXPECT_LT(wrong, kept / 10);
  }
}

INSTANTIATE_TEST_SUITE_P(RansacAndGate, StereoTrackerPriorGate, ::testing::Bool());

// With the gate on, a prior that is off by 0.012 rad (~5 px) still lets the flow converge, but
// the true tracks are off its arc: the gate would reject most of them, so the frame falls back
// to RANSAC and the tracks survive.
TEST(StereoTrackerPrior, WrongPriorFallsBackToRansac) {
  const auto cam = makeCamera();
  const TurnedScene sc = makeTurnedScene(cam, 0.05);
  auto params = priorTestParams();
  params.prior.gate = true;
  ekf_vio::StereoTracker tracker(cam, params);
  const auto f0 = tracker.track(sc.left0, sc.right0);
  ASSERT_GT(f0.size(), 100u);
  tracker.setMotionPrior(Sophus::SE3d(Sophus::SO3d::rotY(0.05 + 0.012), Eigen::Vector3d::Zero()));
  const auto f1 = tracker.track(sc.left1, sc.right1);
  EXPECT_TRUE(tracker.lastStats().gate_fallback);
  std::unordered_set<int> ids0;
  for (const auto& f : f0)
    ids0.insert(f.id);
  const auto kept = std::ranges::count_if(f1, [&](const auto& f) { return ids0.contains(f.id); });
  EXPECT_GT(kept, static_cast<long>(0.8 * static_cast<double>(f0.size())));
}

// The prior applies to one call only: the next call without one tracks as before.
TEST(StereoTrackerPrior, PriorIsUsedOnce) {
  const auto cam = makeCamera();
  ekf_vio::StereoTracker tracker(cam, priorTestParams());
  cv::Mat left;
  cv::Mat right;
  makeShiftedStereoPair(640, 480, 24, left, right);
  tracker.track(left, right);
  tracker.setMotionPrior(Sophus::SE3d());
  tracker.track(left, right);
  EXPECT_TRUE(tracker.lastStats().prior_used);
  tracker.track(left, right);
  EXPECT_FALSE(tracker.lastStats().prior_used);
}

// An exposure step breaks the constant brightness that optical flow assumes, and points land on
// wrong places that the outlier test may pass.  The patch check removes those whose patch does
// not match and keeps the right ones; without a step it removes next to nothing.
TEST(StereoTrackerPrior, PatchCheckRemovesWrongFlowAfterAnExposureStep) {
  const auto cam = makeCamera();
  const TurnedScene sc = makeTurnedScene(cam, 0.02);
  struct Count {
    int right = 0;
    int wrong = 0;
  };
  const auto run = [&](double min_zncc, double gain, double offset) {
    auto params = priorTestParams();
    params.min_flow_zncc = min_zncc;
    params.ransac_thresh_px = 1e3;  // only the patch check rejects
    ekf_vio::StereoTracker tracker(cam, params);
    const auto f0 = tracker.track(sc.left0, sc.right0);
    std::unordered_map<int, cv::Point2d> before;
    for (const auto& f : f0)
      before[f.id] = {f.u_l, f.v_l};
    cv::Mat left;
    cv::Mat right;
    sc.left1.convertTo(left, CV_8U, gain, offset);
    sc.right1.convertTo(right, CV_8U, gain, offset);
    tracker.setMotionPrior(sc.T_c1_c0);
    Count n;
    for (const auto& f : tracker.track(left, right)) {
      const auto it = before.find(f.id);
      if (it == before.end()) continue;
      const cv::Point2d q = apply(sc.H, it->second.x, it->second.y);
      const double e = std::hypot(f.u_l - q.x, f.v_l - q.y);
      n.right += static_cast<int>(e < 1.0);
      n.wrong += static_cast<int>(e > 3.0);
    }
    return n;
  };
  const Count off = run(0.0, 0.45, 40.0);
  const Count on = run(0.5, 0.45, 40.0);
  ASSERT_GT(off.wrong, 10);
  EXPECT_LT(on.wrong, 0.2 * off.wrong);
  EXPECT_GE(on.right, 0.95 * off.right);
  const Count same_off = run(0.0, 1.0, 0.0);
  const Count same_on = run(0.5, 1.0, 0.0);
  ASSERT_GT(same_off.right, 100);
  EXPECT_GE(same_on.right, 0.98 * same_off.right);
}

// A prior that is off by 0.1 rad (~44 px here) starts the flow outside its reach, where it
// converges to wrong places: the outlier test rejects most of them, so all points are tracked
// again from their previous pixels with the full window and pyramid.  The frame keeps as many
// correct tracks as a tracker without a prior.
TEST(StereoTrackerPrior, BadPriorFallsBackToTheFullFlow) {
  const auto cam = makeCamera();
  const TurnedScene sc = makeTurnedScene(cam, 0.05);
  const auto correctTracks = [&](const std::optional<Sophus::SE3d>& prior, int* fallback) {
    ekf_vio::StereoTracker tracker(cam, priorTestParams());
    const auto f0 = tracker.track(sc.left0, sc.right0);
    if (prior) tracker.setMotionPrior(*prior);
    const auto f1 = tracker.track(sc.left1, sc.right1);
    *fallback = tracker.lastStats().lk_fallback;
    std::unordered_map<int, cv::Point2d> before;
    for (const auto& f : f0)
      before[f.id] = {f.u_l, f.v_l};
    int good = 0;
    for (const auto& f : f1) {
      const auto it = before.find(f.id);
      if (it == before.end()) continue;
      const cv::Point2d q = apply(sc.H, it->second.x, it->second.y);
      good += static_cast<int>(std::hypot(f.u_l - q.x, f.v_l - q.y) < 0.5);
    }
    return good;
  };
  int fallback = 0;
  const int reference = correctTracks(std::nullopt, &fallback);
  ASSERT_GT(reference, 100);
  EXPECT_EQ(fallback, 0);
  const int good = correctTracks(
      Sophus::SE3d(Sophus::SO3d::rotY(0.05 + 0.1), Eigen::Vector3d::Zero()), &fallback);
  EXPECT_GT(fallback, 0);
  EXPECT_GE(good, reference - 2);
}

// ---------------------------------------------------------------------------
// Grid detection: features spread over weak texture instead of bunching on strong texture
// ---------------------------------------------------------------------------
namespace {

// Blurred noise; full contrast in the top-left quadrant, 1/8 of it elsewhere, so FAST at 20
// fires almost only in the quadrant and FAST at 7 everywhere.
void makeUnevenTexture(int w, int h, int disparity_px, cv::Mat& left, cv::Mat& right) {
  cv::Mat noise(h, w, CV_8U);
  cv::RNG rng(11);
  rng.fill(noise, cv::RNG::UNIFORM, 0, 255);
  cv::Mat f;
  cv::GaussianBlur(noise, f, cv::Size(0, 0), 1.0);
  f.convertTo(f, CV_32F);
  const cv::Mat gain(h, w, CV_32F, cv::Scalar(0.125f));
  gain(cv::Rect(0, 0, w / 2, h / 2)).setTo(1.0f);
  const cv::Mat out = 128.0f + (f - 128.0f).mul(gain) * 2.0f;
  out.convertTo(left, CV_8U);
  right = cv::Mat(h, w, CV_8U, cv::Scalar(128));
  left.colRange(disparity_px, w).copyTo(right.colRange(0, w - disparity_px));
}

struct Spread {
  double cells_used;  // fraction of 24 px cells (right of the disparity strip) with a feature
  double min_dist;    // smallest distance between two features [px]
};

Spread spreadOf(const std::vector<ekf_vio::Feature>& features, int w, int h, int x0) {
  constexpr int kCell = 24;
  const int gw = (w - x0) / kCell;
  const int gh = h / kCell;
  std::vector<int> n(static_cast<std::size_t>(gw) * static_cast<std::size_t>(gh), 0);
  double dmin = 1e9;
  for (std::size_t i = 0; i < features.size(); ++i) {
    const int cx = (static_cast<int>(features[i].u_l) - x0) / kCell;
    const int cy = static_cast<int>(features[i].v_l) / kCell;
    if (cx >= 0 && cy >= 0 && cx < gw && cy < gh) {
      ++n[(static_cast<std::size_t>(cy) * static_cast<std::size_t>(gw)) +
          static_cast<std::size_t>(cx)];
    }
    for (std::size_t j = 0; j < i; ++j) {
      dmin = std::min(
          dmin, std::hypot(features[i].u_l - features[j].u_l, features[i].v_l - features[j].v_l));
    }
  }
  const auto used = std::ranges::count_if(n, [](int c) { return c > 0; });
  return {.cells_used = static_cast<double>(used) / static_cast<double>(n.size()),
          .min_dist = dmin};
}

}  // namespace

TEST(StereoTrackerGrid, SpreadsFeaturesOverWeakTexture) {
  constexpr int kW = 640;
  constexpr int kH = 480;
  constexpr int kDisparity = 12;
  cv::Mat left;
  cv::Mat right;
  makeUnevenTexture(kW, kH, kDisparity, left, right);

  ekf_vio::StereoTracker::Params p;
  p.max_features = 600;  // more than the 26 × 20 cells
  p.use_lk_stereo = true;

  ekf_vio::StereoTracker strongest(makeCamera(), p);
  const Spread before = spreadOf(strongest.track(left, right), kW, kH, 2 * kDisparity);

  p.grid.enabled = true;
  ekf_vio::StereoTracker grid(makeCamera(), p);
  const auto features = grid.track(left, right);
  const Spread after = spreadOf(features, kW, kH, 2 * kDisparity);

  EXPECT_LT(before.cells_used, 0.4);  // strongest corners: mostly the bright quadrant
  EXPECT_GT(after.cells_used, 0.9);
  EXPECT_GE(after.min_dist, p.grid.min_distance - 1e-3);
}

TEST(StereoTrackerGrid, RefillsEveryFrameOnlyWhereFeaturesAreMissing) {
  constexpr int kW = 640;
  constexpr int kH = 480;
  cv::Mat left;
  cv::Mat right;
  makeUnevenTexture(kW, kH, 12, left, right);

  ekf_vio::StereoTracker::Params p;
  p.max_features = 600;
  p.use_lk_stereo = true;
  p.grid.enabled = true;
  ekf_vio::StereoTracker tracker(makeCamera(), p);
  const auto first = tracker.track(left, right);
  const auto second = tracker.track(left, right);  // same image: everything is tracked

  std::unordered_set<int> first_ids;
  for (const auto& f : first)
    first_ids.insert(f.id);
  const auto kept =
      std::ranges::count_if(second, [&](const auto& f) { return first_ids.contains(f.id); });
  EXPECT_GT(static_cast<double>(kept), 0.95 * static_cast<double>(first.size()));
  // A static image has no new free cells: the second frame adds little
  EXPECT_LT(tracker.lastStats().detected, static_cast<int>(first.size()) / 10);
  EXPECT_GE(spreadOf(second, kW, kH, 24).min_dist, p.grid.min_distance - 1e-3);
}
