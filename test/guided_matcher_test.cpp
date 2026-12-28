// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

// Left-to-right matching along the epipolar curve of the raw pair.

#include "ekf_vio/guided_matcher.hpp"

#include "ekf_vio/stereo_tracker.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <vector>

namespace {

using ekf_vio::CameraModel;
using ekf_vio::StereoRig;

// The TUM-VI 512×512 pair (dso/camchain.yaml): equidistant fisheye, 10.1 cm baseline and a
// 2.7° rotation about the baseline between the two cameras.
StereoRig tumviRig() {
  CameraModel::Intrinsics x0;
  x0 << 190.97847715128717, 190.9733070521226, 254.93170605935475, 256.8974428996504,
      0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202, 0.00020293673591811182;
  CameraModel::Intrinsics x1;
  x1 << 190.44236969414825, 190.4344384721956, 252.59949716835982, 254.91723064636983,
      0.0034003170790442797, 0.001766278153469831, -0.00266312569781606, 0.0003299517423931039;
  StereoRig rig;
  rig.cam0 = CameraModel(CameraModel::Type::kEquidistant, x0, 512, 512);
  rig.cam1 = CameraModel(CameraModel::Type::kEquidistant, x1, 512, 512);
  Eigen::Matrix3d R;
  R << 0.9999994457734953, -0.0008233639921576076, -0.0006561436136444361, 0.0007916877528168117,
      0.9988994619156757, -0.04689603624058988, 0.0006940340102242531, 0.04689549078870055,
      0.9988995601463054;
  Eigen::Quaterniond q(R);
  q.normalize();
  rig.T_c1_c0 = Sophus::SE3d(
      q, Eigen::Vector3d(-0.10106110275180535, -0.0019764575873431013, -0.0011756424802046581));
  return rig;
}

// The EuRoC 752×480 pair (config/euroc.yaml): radtan, 11 cm baseline
StereoRig eurocRig() {
  CameraModel::Intrinsics x0;
  x0 << 458.654, 457.296, 367.215, 248.375, -0.28340811, 0.07395907, 0.00019359, 1.76187114e-05;
  CameraModel::Intrinsics x1;
  x1 << 457.587, 456.134, 379.999, 255.238, -0.28368365, 0.07451284, -0.00010473, -3.55590700e-05;
  StereoRig rig;
  rig.cam0 = CameraModel(CameraModel::Type::kRadtan, x0, 752, 480);
  rig.cam1 = CameraModel(CameraModel::Type::kRadtan, x1, 752, 480);
  rig.T_c1_c0 = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(-0.014091, 0.000360, -0.002315)),
                             Eigen::Vector3d(-0.110074, 0.000399, -0.000854));
  return rig;
}

// A textured plane z = Z (left camera frame) rendered through both cameras.  The texture is
// smooth noise on a 2 mm grid (blurred over ~12 mm, about 1.5 px at 1.5 m), sampled
// bilinearly, so each camera sees the same continuous surface.
struct PlaneScene {
  double Z = 1.5;
  double cell = 0.002;  // m per texture cell
  int half = 1600;      // texture covers ±3.2 m
  cv::Mat tex;          // CV_32F
  cv::Mat left;
  cv::Mat right;

  explicit PlaneScene(const StereoRig& rig) {
    cv::Mat noise(2 * half, 2 * half, CV_32F);
    cv::RNG rng(5);
    rng.fill(noise, cv::RNG::NORMAL, 0.0, 1.0);
    cv::GaussianBlur(noise, tex, cv::Size(0, 0), 6.0);
    cv::normalize(tex, tex, 30.0, 225.0, cv::NORM_MINMAX);
    left = render(rig, 0);
    right = render(rig, 1);
  }

  // Plane point seen by pixel uv of camera i (left-camera frame); false if not on the plane
  [[nodiscard]] bool hit(const StereoRig& rig, int i, const Eigen::Vector2d& uv,
                         Eigen::Vector3d& P) const {
    Eigen::Vector3d r;
    if (!rig.camera(i).unproject(uv, r)) return false;
    Eigen::Vector3d o = Eigen::Vector3d::Zero();
    if (i == 1) {
      const Sophus::SE3d T = rig.T_c1_c0.inverse();
      o = T.translation();
      r = T.so3() * r;
    }
    if (r.z() < 0.3) return false;  // within ~72° of the axis
    P = o + ((Z - o.z()) / r.z()) * r;
    return true;
  }

  [[nodiscard]] cv::Mat render(const StereoRig& rig, int i) const {
    const CameraModel& cam = rig.camera(i);
    cv::Mat mx(cam.height(), cam.width(), CV_32F, cv::Scalar(-1));
    cv::Mat my(cam.height(), cam.width(), CV_32F, cv::Scalar(-1));
    for (int v = 0; v < cam.height(); ++v) {
      for (int u = 0; u < cam.width(); ++u) {
        Eigen::Vector3d P;
        if (!hit(rig, i, Eigen::Vector2d(u, v), P)) continue;
        mx.at<float>(v, u) = static_cast<float>((P.x() / cell) + half);
        my.at<float>(v, u) = static_cast<float>((P.y() / cell) + half);
      }
    }
    cv::Mat out;
    cv::remap(tex, out, mx, my, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
    out.convertTo(out, CV_8U);
    return out;
  }
};

}  // namespace

// The true right pixel of a point at any range lies on the sampled curve.
TEST(GuidedMatcherTest, CurvePassesThroughTheTrueMatch) {
  const StereoRig rig = tumviRig();
  std::mt19937 gen(3);
  std::uniform_real_distribution<double> px(60.0, 450.0);
  std::uniform_real_distribution<double> inv_range(1.0 / 30.0, 1.0 / 0.3);
  int tested = 0;
  double worst = 0.0;
  while (tested < 100) {
    const Eigen::Vector2d uv_l(px(gen), px(gen));
    Eigen::Vector3d b;
    if (!rig.cam0.unproject(uv_l, b)) continue;
    const double lambda = inv_range(gen);
    Eigen::Vector2d uv_r;
    if (!rig.cam1.project(rig.T_c1_c0 * (b / lambda), uv_r)) continue;
    const auto curve = ekf_vio::sampleEpipolarCurve(rig, b, 0.0, 1.0 / 0.3, 0.5);
    double d = 1e9;
    for (std::size_t j = 0; j + 1 < curve.size(); ++j) {
      const Eigen::Vector2d a = curve[j].second;
      const Eigen::Vector2d s = curve[j + 1].second - a;
      const double t = std::clamp((uv_r - a).dot(s) / s.squaredNorm(), 0.0, 1.0);
      d = std::min(d, (uv_r - (a + t * s)).norm());
    }
    worst = std::max(worst, d);
    ++tested;
  }
  RecordProperty("worst_px", std::to_string(worst));
  EXPECT_LT(worst, 0.01);
}

// Matches on a textured plane rendered through both cameras of a pair are within 0.1 px (RMS) of
// the true right pixel; with and without a range seed, for either camera model.
namespace {
class GuidedMatcherRigs : public ::testing::TestWithParam<CameraModel::Type> {};
}  // namespace

INSTANTIATE_TEST_SUITE_P(FisheyeAndRadtan, GuidedMatcherRigs,
                         ::testing::Values(CameraModel::Type::kEquidistant,
                                           CameraModel::Type::kRadtan));

TEST_P(GuidedMatcherRigs, MatchesTexturedPlane) {
  const StereoRig rig = GetParam() == CameraModel::Type::kRadtan ? eurocRig() : tumviRig();
  const PlaneScene scene(rig);
  std::vector<Eigen::Vector2d> left_px;
  std::vector<Eigen::Vector2d> truth;
  std::vector<double> seeds;
  for (int v = 120; v <= 390; v += 18) {
    for (int u = 120; u <= 390; u += 18) {
      const Eigen::Vector2d uv(u + 0.37, v + 0.61);  // off the integer grid
      Eigen::Vector3d P;
      Eigen::Vector2d uv_r;
      if (!scene.hit(rig, 0, uv, P) || !rig.cam1.project(rig.T_c1_c0 * P, uv_r)) continue;
      left_px.push_back(uv);
      truth.push_back(uv_r);
      seeds.push_back(1.0 / P.norm());
    }
  }
  ASSERT_GT(left_px.size(), 150U);
  const Eigen::Matrix<double, 6, 6> P_S = Eigen::Matrix<double, 6, 6>::Identity() * 1e-8;
  for (const bool seeded : {false, true}) {
    const auto matches = ekf_vio::matchLeftToRight(scene.left, scene.right, rig, left_px,
                                                   seeded ? seeds : std::vector<double>{}, &P_S);
    double sum2 = 0.0;
    int ok = 0;
    for (std::size_t i = 0; i < matches.size(); ++i) {
      if (!matches[i].ok) continue;
      sum2 += (matches[i].uv_r - truth[i]).squaredNorm();
      ++ok;
    }
    const double rms = std::sqrt(sum2 / std::max(ok, 1));
    RecordProperty(std::string(seeded ? "seeded" : "searched") + "_rms_px", std::to_string(rms));
    RecordProperty(std::string(seeded ? "seeded" : "searched") + "_accepted",
                   std::to_string(ok) + "/" + std::to_string(matches.size()));
    EXPECT_GT(ok, static_cast<int>(0.9 * static_cast<double>(matches.size()))) << seeded;
    EXPECT_LT(rms, 0.1) << seeded;
  }
}

// Direct seeding (no ZNCC search) from a seed 10 % off, with the pyramids built once outside
// the call: as accurate as the search.  A seed far off (×3) lands outside the refinement's
// reach: those matches fail the checks instead of being accepted at the wrong pixel.
TEST(GuidedMatcherTest, DirectSeedFromSharedPyramids) {
  const StereoRig rig = tumviRig();
  const PlaneScene scene(rig);
  std::vector<Eigen::Vector2d> left_px;
  std::vector<Eigen::Vector2d> truth;
  std::vector<double> seeds;
  for (int v = 120; v <= 390; v += 18) {
    for (int u = 120; u <= 390; u += 18) {
      const Eigen::Vector2d uv(u + 0.37, v + 0.61);
      Eigen::Vector3d P;
      Eigen::Vector2d uv_r;
      if (!scene.hit(rig, 0, uv, P) || !rig.cam1.project(rig.T_c1_c0 * P, uv_r)) continue;
      left_px.push_back(uv);
      truth.push_back(uv_r);
      seeds.push_back((left_px.size() % 2 == 0 ? 1.1 : 0.9) / P.norm());
    }
  }
  ASSERT_GT(left_px.size(), 150U);
  const ekf_vio::GuidedMatchParams params;
  std::vector<cv::Mat> lp;
  std::vector<cv::Mat> rp;
  cv::buildOpticalFlowPyramid(scene.left, lp, cv::Size(21, 21), 3);
  cv::buildOpticalFlowPyramid(scene.right, rp, cv::Size(params.lk_win, params.lk_win),
                              params.lk_levels);
  const Eigen::Matrix<double, 6, 6> P_S = Eigen::Matrix<double, 6, 6>::Identity() * 1e-8;
  const auto near = ekf_vio::matchLeftToRight(scene.left, scene.right, rig, left_px, seeds, &P_S,
                                              params, &lp, &rp);
  double sum2 = 0.0;
  int ok = 0;
  for (std::size_t i = 0; i < near.size(); ++i) {
    if (!near[i].ok) continue;
    sum2 += (near[i].uv_r - truth[i]).squaredNorm();
    ++ok;
  }
  EXPECT_GT(ok, static_cast<int>(0.9 * static_cast<double>(near.size())));
  EXPECT_LT(std::sqrt(sum2 / std::max(ok, 1)), 0.1);

  for (auto& s : seeds)
    s *= 3.0;
  const auto far = ekf_vio::matchLeftToRight(scene.left, scene.right, rig, left_px, seeds, &P_S,
                                             params, &lp, &rp);
  int far_ok = 0;
  for (std::size_t i = 0; i < far.size(); ++i) {
    if (far[i].ok) {
      ++far_ok;
      EXPECT_LT((far[i].uv_r - truth[i]).norm(), 0.5);
    }
  }
  // The seed window around a 3× seed misses the true range: a direct start that fails stays
  // unmatched (a handful converge from 25 px)
  EXPECT_LT(far_ok, static_cast<int>(far.size() / 10));
}

// A direct seed whose refinement fails searches its seed window instead, so
// seeds 3× off still match when the window reaches the true range.
TEST(GuidedMatcherTest, FailedDirectSeedSearchesTheWindow) {
  const StereoRig rig = tumviRig();
  const PlaneScene scene(rig);
  std::vector<Eigen::Vector2d> left_px;
  std::vector<double> seeds;
  for (int v = 120; v <= 390; v += 18) {
    for (int u = 120; u <= 390; u += 18) {
      const Eigen::Vector2d uv(u + 0.37, v + 0.61);
      Eigen::Vector3d P;
      Eigen::Vector2d uv_r;
      if (!scene.hit(rig, 0, uv, P) || !rig.cam1.project(rig.T_c1_c0 * P, uv_r)) continue;
      left_px.push_back(uv);
      seeds.push_back(3.0 / P.norm());  // 25 px from the match on the curve
    }
  }
  ekf_vio::GuidedMatchParams params;
  params.seed_window = 0.8;  // reaches the true range, a third of the seed
  const Eigen::Matrix<double, 6, 6> P_S = Eigen::Matrix<double, 6, 6>::Identity() * 1e-8;
  const auto matches =
      ekf_vio::matchLeftToRight(scene.left, scene.right, rig, left_px, seeds, &P_S, params);
  const auto ok = std::ranges::count_if(matches, &ekf_vio::GuidedMatch::ok);
  EXPECT_GT(ok, static_cast<int>(0.9 * static_cast<double>(matches.size())));
}

// A wrong left-right transform with a tight covariance must not lose every match: the gate
// never drops below 1 px, and a confidently wrong rotation of 0.4 px is still matched.
TEST(GuidedMatcherTest, GateNeverBelowOnePixel) {
  const StereoRig truth = tumviRig();
  const PlaneScene scene(truth);
  StereoRig wrong = truth;
  wrong.T_c1_c0.so3() = truth.T_c1_c0.so3() * Sophus::SO3d::exp(Eigen::Vector3d(0.002, 0, 0));
  std::vector<Eigen::Vector2d> left_px;
  for (int v = 160; v <= 350; v += 20) {
    for (int u = 160; u <= 350; u += 20) {
      left_px.emplace_back(u, v);
    }
  }
  const Eigen::Matrix<double, 6, 6> P_S = Eigen::Matrix<double, 6, 6>::Identity() * 1e-14;
  const auto m = ekf_vio::matchLeftToRight(scene.left, scene.right, wrong, left_px, {}, &P_S);
  int ok = 0;
  for (const auto& g : m) {
    if (g.ok) {
      EXPECT_GE(g.gate, 1.0);
    }
    ok += static_cast<int>(g.ok);
  }
  EXPECT_GT(ok, static_cast<int>(left_px.size()) / 2);
}

// Near the edge of the fisheye domain the curve can jump (the projection leaves the model's
// domain); sampling must accept the gap and stop, not refine the step without end (this hung
// the runner on magistrale 2).
TEST(GuidedMatcherTest, SamplingStopsAtCurveJumps) {
  StereoRig rig = tumviRig();
  rig.cam1.setMaxTheta(1.2);  // a narrow right domain: most far-off-axis rays leave it
  int jumps = 0;
  for (int v = 0; v < 512; v += 64) {
    for (int u = 0; u < 512; u += 64) {
      Eigen::Vector3d b;
      if (!rig.cam0.unproject(Eigen::Vector2d(u, v), b)) continue;
      const auto curve = ekf_vio::sampleEpipolarCurve(rig, b, 0.0, 1.0 / 0.3, 0.5);
      EXPECT_LT(curve.size(), 20001U);
      for (std::size_t j = 0; j + 1 < curve.size(); ++j)
        jumps += static_cast<int>((curve[j + 1].second - curve[j].second).norm() > 0.5);
    }
  }
  RecordProperty("jumps", std::to_string(jumps));
}

// A tracked feature without a range searches the whole curve every stereo_retry_interval frames
// and stays left-only in between; new corners always search.
TEST(StereoTrackerRetry, RangelessTracksSearchEveryNthFrame) {
  const StereoRig rig = tumviRig();
  const PlaneScene scene(rig);
  const cv::Mat blank(scene.right.size(), CV_8U, cv::Scalar(0));  // nothing to match
  ekf_vio::StereoTracker::Params p;
  p.stereo_retry_interval = 5;
  ekf_vio::StereoTracker tracker(rig, p);
  std::vector<int> skipped;
  std::vector<int> mono;
  for (int k = 0; k < 7; ++k) {
    const auto features = tracker.track(scene.left, blank);
    skipped.push_back(tracker.lastStats().stereo_skipped);
    mono.push_back(tracker.lastStats().mono);
    ASSERT_FALSE(features.empty());
  }
  // Frame 0 searches its new corners; frames 1 to 4 skip them; frame 5 searches them again
  EXPECT_EQ(skipped[0], 0);
  for (int k = 1; k <= 4; ++k) {
    EXPECT_GT(skipped[k], 0) << k;
    EXPECT_GE(skipped[k], mono[k] * 9 / 10) << k;  // nearly every left-only track waited
  }
  EXPECT_LT(skipped[5], skipped[4] / 10);
  EXPECT_GT(skipped[6], 0);
}
