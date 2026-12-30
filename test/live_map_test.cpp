// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

// The live map on rendered images (math doc §24).

#include "ekf_vio/live_map.hpp"

#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/stereo_tracker.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using ekf_vio::CameraModel;
using ekf_vio::CameraRig;
using ekf_vio::LiveMap;
using ekf_vio::SchmidtMsckf;
using ekf_vio::StereoRig;
using ekf_vio::StereoTracker;

constexpr int kSize = 400;         // px
constexpr double kWall = 2.0;      // m, the wall is the plane z = kWall
constexpr double kCell = 0.004;    // m per texture cell
constexpr double kSpeed = 0.6;     // m/s along x
constexpr double kFrameDt = 0.05;  // s
constexpr int kImuPerFrame = 10;

CameraModel fisheye() {
  CameraModel::Intrinsics xi;
  xi << 160.0, 160.0, 199.5, 199.5, 0.0035, 0.0007, -0.002, 0.0002;
  return {CameraModel::Type::kEquidistant, xi, kSize, kSize};
}

// Two cameras that look at the wall, 0.3 m apart and turned by 15° against each other.  The body
// moves along x with its axes along those of the world; gravity is along −y of the camera images.
CameraRig twoCameras() {
  const Sophus::SE3d left(Sophus::SO3d(), Eigen::Vector3d::Zero());
  const Sophus::SE3d right(Sophus::SO3d::rotY(0.26), Eigen::Vector3d(-0.3, 0.0, 0.0));
  return CameraRig({StereoRig::single(fisheye(), left), StereoRig::single(fisheye(), right)});
}

Sophus::SE3d bodyAt(double t) {
  return {Sophus::SO3d(), Eigen::Vector3d(kSpeed * t, 0.0, 0.0)};
}

bool wallPoint(const StereoRig& unit, const Sophus::SE3d& T_wb, const Eigen::Vector2d& px,
               Eigen::Vector3d& P) {
  Eigen::Vector3d ray;
  if (!unit.cam0.unproject(px, ray)) return false;
  const Sophus::SE3d T_wc = T_wb * unit.T_c0_i.inverse();
  ray = T_wc.so3() * ray;
  if (ray.z() < 0.2) return false;
  P = T_wc.translation() + (((kWall - T_wc.translation().z()) / ray.z()) * ray);
  return true;
}

cv::Mat texture() {
  cv::Mat noise(3000, 5000, CV_32F);
  cv::RNG rng(7);
  rng.fill(noise, cv::RNG::NORMAL, 0.0, 1.0);
  cv::GaussianBlur(noise, noise, cv::Size(0, 0), 4.0);
  cv::normalize(noise, noise, 20.0, 230.0, cv::NORM_MINMAX);
  return noise;
}

cv::Mat render(const cv::Mat& tex, const StereoRig& unit, const Sophus::SE3d& T_wb) {
  cv::Mat mx(kSize, kSize, CV_32F, cv::Scalar(-1));
  cv::Mat my(kSize, kSize, CV_32F, cv::Scalar(-1));
  for (int v = 0; v < kSize; ++v) {
    for (int u = 0; u < kSize; ++u) {
      Eigen::Vector3d P;
      if (!wallPoint(unit, T_wb, Eigen::Vector2d(u, v), P)) continue;
      mx.at<float>(v, u) = static_cast<float>((P.x() / kCell) + 2500.0);
      my.at<float>(v, u) = static_cast<float>((P.y() / kCell) + 1500.0);
    }
  }
  cv::Mat img;
  cv::remap(tex, img, mx, my, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
  img.convertTo(img, CV_8U);
  return img;
}

// Filter, trackers and map on the moving rig, with noise-free IMU readings
struct Scene {
  CameraRig rig = twoCameras();
  cv::Mat tex = texture();
  SchmidtMsckf filter;
  std::vector<StereoTracker> trackers;
  LiveMap map;
  double t = 0.0;
  std::vector<cv::Mat> images;

  static SchmidtMsckf::Params filterParams() {
    SchmidtMsckf::Params p;
    p.sigma_pixel = 1.0;
    p.max_landmarks = 0;
    p.map.max_points = 60;
    p.map.min_parallax = 0.1;
    return p;
  }

  explicit Scene(const LiveMap::Params& params) : filter(rig, filterParams()), map(params) {
    StereoTracker::Params p;
    p.max_features = 80;
    for (int i = 0; i < rig.size(); ++i)
      trackers.emplace_back(rig.unit(i), p, i, rig.size());
    ekf_vio::ImuState x0;
    x0.T_wb = bodyAt(0.0);
    x0.v = Eigen::Vector3d(kSpeed, 0.0, 0.0);
    filter.initialize(x0, ekf_vio::ImuMat::Identity() * 1e-6);
  }

  void predict() {
    constexpr double dt = kFrameDt / kImuPerFrame;
    for (int i = 0; i < kImuPerFrame; ++i) {
      t += dt;
      filter.predict({.timestamp = t,
                      .gyro = Eigen::Vector3d::Zero(),
                      .accel = Eigen::Vector3d(0.0, 0.0, ekf_vio::GRAVITY)},
                     dt);
    }
    images.clear();
    for (const auto& unit : rig.units)
      images.push_back(render(tex, unit, bodyAt(t)));
  }

  // One frame; the matches of the map
  SchmidtMsckf::MapMatches frame() {
    predict();
    std::vector<ekf_vio::Feature> features;
    std::vector<LiveMap::References> references;
    for (int i = 0; i < rig.size(); ++i) {
      auto& tracker = trackers[static_cast<std::size_t>(i)];
      const Sophus::SE3d& T_c_i = rig.unit(i).T_c0_i;
      tracker.setMotionPrior(T_c_i * bodyAt(t).inverse() * bodyAt(t - kFrameDt) * T_c_i.inverse(),
                             kFrameDt);
      const auto out = tracker.track(images[static_cast<std::size_t>(i)], cv::Mat());
      features.insert(features.end(), out.begin(), out.end());
      references.push_back(tracker.references());
    }
    auto matches = map.find(filter, images, {});
    filter.update(features, {}, matches);
    map.update(filter, references);
    return matches;
  }
};

double median(std::vector<double> v) {
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::ranges::nth_element(v, mid);
  return *mid;
}

}  // namespace

// After a second without looking, the points are found where they are, in both cameras
TEST(LiveMapTest, FindsPointsAfterABreakAndInTheOtherCamera) {
  Scene run(LiveMap::Params{});
  for (int k = 0; k < 36; ++k)
    (void)run.frame();
  ASSERT_GT(run.filter.numLandmarks(), 15);
  EXPECT_GT(run.map.stats().other_camera, 0);
  for (int k = 0; k < 8; ++k)
    run.predict();  // the cameras are covered
  const auto matches = run.map.find(run.filter, run.images, {});
  std::map<int, Eigen::Vector3d> points;
  for (int j = 0; j < run.filter.numLandmarks(); ++j)
    points[run.filter.landmarkFeature(j)] = run.filter.landmarkPosition(j);
  std::map<int, std::map<int, Eigen::Vector2d>> seen;  // feature id → unit → pixel
  for (const auto& o : matches.found)
    seen[o.feature_id][o.unit] = o.px;
  EXPECT_GT(seen.size(), 10u);
  // Both cameras show the same place of the wall, and it is where the filter has the point
  std::vector<double> between;
  std::vector<double> to_point;
  for (const auto& [id, views] : seen) {
    std::vector<Eigen::Vector3d> P(views.size());
    std::size_t i = 0;
    for (const auto& [unit, px] : views)
      ASSERT_TRUE(wallPoint(run.rig.unit(unit), bodyAt(run.t), px, P[i++]));
    if (P.size() == 2) between.push_back((P[0] - P[1]).norm());
    to_point.push_back((P[0] - points.at(id)).norm());
  }
  ASSERT_GT(between.size(), 3u);
  RecordProperty("between_mm", std::to_string(1e3 * median(between)));
  RecordProperty("to_point_mm", std::to_string(1e3 * median(to_point)));
  EXPECT_LT(median(between), 0.004);  // 0.3 px at 2 m
  EXPECT_LT(median(to_point), 0.03);
}

// A point in view that no longer looks like its patch is tried less and less often, then forgotten
TEST(LiveMapTest, ForgetsPointsThatAreInViewButNotFound) {
  LiveMap::Params params;
  params.max_misses = 20;
  Scene run(params);
  std::set<int> fresh;  // points matched in the last frame: they have no misses yet
  for (int k = 0; k < 36; ++k) {
    fresh.clear();
    for (const auto& o : run.frame().found)
      fresh.insert(o.feature_id);
  }
  ASSERT_GT(fresh.size(), 10u);
  const int points = run.filter.numLandmarks();
  ASSERT_GT(points, 15);
  const std::vector<cv::Mat> dark(2, cv::Mat(kSize, kSize, CV_8U, cv::Scalar(30)));
  const long tried = run.map.stats().tried;
  std::size_t lost = 0;
  for (int k = 0; k <= params.max_misses; ++k) {
    const auto matches = run.map.find(run.filter, dark, {});
    EXPECT_TRUE(matches.found.empty());
    if (k < params.max_misses) {
      EXPECT_TRUE(std::ranges::none_of(matches.lost, [&](int id) { return fresh.contains(id); }));
    }
    lost = matches.lost.size();
  }
  EXPECT_GT(lost, static_cast<std::size_t>(points / 2));
  // Without the pauses each point would be tried in every frame and camera
  EXPECT_LT(run.map.stats().tried - tried, 20L * points);
}
