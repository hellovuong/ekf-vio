// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

// Warped-patch alignment and the tracker's reference patches (math doc §21).

#include "ekf_vio/patch_aligner.hpp"

#include "ekf_vio/stereo_tracker.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using ekf_vio::CameraModel;
using ekf_vio::PatchTemplate;

// Smooth noise, correlated over about `blur` pixels
cv::Mat texture(int size, double blur, int seed) {
  cv::Mat noise(size, size, CV_32F);
  cv::RNG rng(static_cast<uint64_t>(seed));
  rng.fill(noise, cv::RNG::NORMAL, 0.0, 1.0);
  cv::GaussianBlur(noise, noise, cv::Size(0, 0), blur);
  cv::normalize(noise, noise, 20.0, 140.0, cv::NORM_MINMAX);
  return noise;
}

CameraModel fisheye() {
  CameraModel::Intrinsics xi;
  xi << 190.978, 190.973, 254.932, 256.897, 0.00348, 0.000715, -0.002053, 0.000203;
  return {CameraModel::Type::kEquidistant, xi, 512, 512};
}

}  // namespace

// The known map between two images is undone by the warp, and the shift that is left is found
// although gain and offset differ.
TEST(PatchAlignerTest, RecoversTheShiftUnderWarpGainAndOffset) {
  const cv::Mat tex = texture(400, 2.0, 1);
  cv::Mat source;
  tex.convertTo(source, CV_8U);
  // target(x) = 1.6 · source(A⁻¹ (x − c_t) + c_s) + 12
  const double a = 0.3;
  Eigen::Matrix2d A;
  A << 1.15 * std::cos(a), -std::sin(a), std::sin(a), 0.9 * std::cos(a);
  const Eigen::Vector2d c_s(200.3, 190.7);
  const Eigen::Vector2d c_t(180.45, 210.8);
  const Eigen::Matrix2d B = A.inverse();
  const Eigen::Vector2d t = c_s - (B * c_t);
  const cv::Matx23d M(B(0, 0), B(0, 1), t.x(), B(1, 0), B(1, 1), t.y());
  cv::Mat target;
  cv::warpAffine(tex, target, M, tex.size(), cv::INTER_CUBIC | cv::WARP_INVERSE_MAP);
  target.convertTo(target, CV_8U, 1.6, 12.0);

  PatchTemplate patch;
  ASSERT_TRUE(ekf_vio::makeTemplate(source, c_s, B, patch));
  for (const Eigen::Vector2d& start : {Eigen::Vector2d(1.2, -0.8), Eigen::Vector2d(-1.0, 1.4)}) {
    Eigen::Vector2d px = c_t + start;
    const auto fit = ekf_vio::alignPatch(patch, target, px);
    EXPECT_TRUE(fit.converged);
    EXPECT_GT(fit.zncc, 0.98);
    EXPECT_LT((px - c_t).norm(), 0.05);
  }
}

TEST(PatchAlignerTest, RefusesFlatPatchesEdgesAndTheImageBorder) {
  PatchTemplate patch;
  const Eigen::Matrix2d I = Eigen::Matrix2d::Identity();
  EXPECT_FALSE(
      ekf_vio::makeTemplate(cv::Mat(64, 64, CV_8U, cv::Scalar(90)), {32.0, 32.0}, I, patch));
  const cv::Mat edge(64, 64, CV_8U, cv::Scalar(40));
  edge.colRange(32, 64).setTo(200);
  EXPECT_FALSE(ekf_vio::makeTemplate(edge, {32.0, 32.0}, I, patch));  // free to slide along it
  cv::Mat tex;
  texture(64, 1.5, 2).convertTo(tex, CV_8U);
  EXPECT_FALSE(ekf_vio::makeTemplate(tex, {5.0, 32.0}, I, patch));
  ASSERT_TRUE(ekf_vio::makeTemplate(tex, {32.0, 32.0}, I, patch));
  Eigen::Vector2d px(4.0, 32.0);
  EXPECT_FALSE(ekf_vio::alignPatch(patch, tex, px).converged);
}

TEST(PatchAlignerTest, ZnccIsOneAtTheSamePatchAndIgnoresGain) {
  cv::Mat tex;
  texture(64, 1.5, 3).convertTo(tex, CV_8U);
  cv::Mat unit;
  cv::getRectSubPix(tex, cv::Size(11, 11), cv::Point2f(30.4F, 31.7F), unit, CV_32F);
  unit -= cv::mean(unit)[0];
  unit /= cv::norm(unit);
  const Eigen::Vector2d px(30.4, 31.7);
  EXPECT_NEAR(ekf_vio::znccAt(unit.ptr<float>(), 11, tex, px), 1.0, 1e-3);
  cv::Mat darker;
  tex.convertTo(darker, CV_8U, 0.5, 30.0);
  EXPECT_NEAR(ekf_vio::znccAt(unit.ptr<float>(), 11, darker, px), 1.0, 1e-2);
  EXPECT_DOUBLE_EQ(ekf_vio::znccAt(unit.ptr<float>(), 11, tex, {3.0, 30.0}), -1.0);
}

// The warp is the derivative of the projection of the point seen at a pixel
TEST(PatchAlignerTest, WarpIsTheIdentityWithoutMotionAndRotatesWithTheCamera) {
  const CameraModel cam = fisheye();
  const Eigen::Vector2d px(300.0, 220.0);
  Eigen::Matrix2d A;
  ASSERT_TRUE(ekf_vio::patchWarp(cam, cam, Sophus::SE3d(), px, 0.5, A));
  EXPECT_LT((A - Eigen::Matrix2d::Identity()).norm(), 1e-6);
  // A roll about the optical axis turns the patch by the same angle
  const Sophus::SE3d roll(Sophus::SO3d::rotZ(0.2), Eigen::Vector3d::Zero());
  ASSERT_TRUE(ekf_vio::patchWarp(cam, cam, roll, px, 0.0, A));
  EXPECT_NEAR(std::atan2(A(1, 0) - A(0, 1), A(0, 0) + A(1, 1)), 0.2, 1e-3);
  // Half the distance: twice the size, more than a patch may change
  const Sophus::SE3d closer(Sophus::SO3d(), Eigen::Vector3d(0.0, 0.0, -1.0));
  EXPECT_FALSE(ekf_vio::patchWarp(cam, cam, closer, {255.0, 257.0}, 0.5, A));
}

// A rolling, moving camera in front of a textured wall, with exposure steps.  Every track is
// compared with the true pixel of the wall point it started on: the error of frame-to-frame flow
// adds up, that of the reference patches does not.
TEST(StereoTrackerReference, TracksDoNotDriftOverAMovingSequence) {
  const CameraModel cam = fisheye();
  constexpr int kFrames = 25;
  constexpr double kDepth = 1.5;
  constexpr double kCell = 0.0025;  // m per texture cell
  const cv::Mat tex = texture(2400, 5.0, 4);
  const auto pose = [](int k) {  // wall ← camera
    return Sophus::SE3d(Sophus::SO3d::rotZ(0.02 * k),
                        Eigen::Vector3d(0.012 * k, 0.004 * k, 0.006 * k));
  };
  const auto wallPoint = [&](int k, const Eigen::Vector2d& uv, Eigen::Vector3d& P) {
    Eigen::Vector3d r;
    if (!cam.unproject(uv, r)) return false;
    r = pose(k).so3() * r;
    if (r.z() < 0.35) return false;
    const Eigen::Vector3d o = pose(k).translation();
    P = o + (((kDepth - o.z()) / r.z()) * r);
    return true;
  };
  std::vector<cv::Mat> frames;
  for (int k = 0; k < kFrames; ++k) {
    cv::Mat mx(512, 512, CV_32F, cv::Scalar(-1));
    cv::Mat my(512, 512, CV_32F, cv::Scalar(-1));
    for (int v = 0; v < 512; ++v) {
      for (int u = 0; u < 512; ++u) {
        Eigen::Vector3d P;
        if (!wallPoint(k, Eigen::Vector2d(u, v), P)) continue;
        mx.at<float>(v, u) = static_cast<float>((P.x() / kCell) + 1200.0);
        my.at<float>(v, u) = static_cast<float>((P.y() / kCell) + 1200.0);
      }
    }
    cv::Mat img;
    cv::remap(tex, img, mx, my, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::Mat noise(img.size(), CV_32F);
    cv::RNG rng(static_cast<uint64_t>(100 + k));
    rng.fill(noise, cv::RNG::NORMAL, 0.0, 2.0);
    img = ((k / 8) % 2 == 1 ? 1.5 : 1.0) * img + noise;  // exposure steps at frames 8, 16, 24
    img.convertTo(img, CV_8U);
    frames.push_back(img);
  }

  ekf_vio::StereoRig rig;
  rig.cam0 = cam;
  rig.cam1 = cam;
  rig.T_c1_c0 = Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(-0.1, 0.0, 0.0));
  const cv::Mat blank(512, 512, CV_8U, cv::Scalar(0));
  struct Result {
    double median = 0.0;
    int count = 0;
  };
  const auto run = [&](bool reference) {
    ekf_vio::StereoTracker::Params p;
    p.reference.enabled = reference;
    p.prior.gate = true;
    p.stereo_retry_interval = 100;
    ekf_vio::StereoTracker tracker({.fx = 190.978,
                                    .fy = 190.973,
                                    .cx = 254.932,
                                    .cy = 256.897,
                                    .baseline = 0.1,
                                    .T_cam_imu = Sophus::SE3d()},
                                   p);
    std::unordered_map<int, Eigen::Vector3d> start;
    std::vector<double> errors;
    for (int k = 0; k < kFrames; ++k) {
      tracker.setRig(rig, nullptr);
      if (k > 0) tracker.setMotionPrior(pose(k).inverse() * pose(k - 1), 0.05);
      for (const auto& f : tracker.track(frames[static_cast<std::size_t>(k)], blank)) {
        Eigen::Vector3d P;
        if (k == 0 && wallPoint(0, {f.u_l, f.v_l}, P)) start[f.id] = P;
        const auto it = start.find(f.id);
        Eigen::Vector2d uv;
        if (k == kFrames - 1 && it != start.end() &&
            cam.project(pose(k).inverse() * it->second, uv))
          errors.push_back((uv - Eigen::Vector2d(f.u_l, f.v_l)).norm());
      }
    }
    Result out{.median = 1e9, .count = static_cast<int>(errors.size())};
    if (errors.empty()) return out;
    const auto mid = errors.begin() + static_cast<std::ptrdiff_t>(errors.size() / 2);
    std::ranges::nth_element(errors, mid);
    out.median = *mid;
    return out;
  };
  const Result flow = run(false);
  const Result reference = run(true);
  RecordProperty("flow_px", std::to_string(flow.median));
  RecordProperty("reference_px", std::to_string(reference.median));
  EXPECT_LT(reference.median, 0.5 * flow.median);
  EXPECT_LT(reference.median, 0.25);  // image noise, and no range: the right image is blank
  EXPECT_GE(reference.count, flow.count);
}
