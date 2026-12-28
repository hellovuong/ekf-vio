// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

// Choice of new corners by information on the camera motion (math doc §22).

#include "ekf_vio/feature_selector.hpp"

#include <gtest/gtest.h>
#include <vector>

namespace {

using ekf_vio::CameraModel;
using ekf_vio::FeatureSelector;

CameraModel fisheye() {
  CameraModel::Intrinsics xi;
  xi << 190.978, 190.973, 254.932, 256.897, 0.00348, 0.000715, -0.002053, 0.000203;
  return {CameraModel::Type::kEquidistant, xi, 512, 512};
}

bool acceptAll(const cv::Point2f& /*px*/) {
  return true;
}

}  // namespace

// All tracks on one side: the corner on the empty side says more about the motion.
TEST(FeatureSelectorTest, PrefersTheSideWithoutFeatures) {
  const CameraModel cam = fisheye();
  std::vector<FeatureSelector::Known> tracked;
  tracked.reserve(20);
  for (int i = 0; i < 20; ++i) {
    tracked.push_back(
        {.px = cv::Point2f(100.0F + static_cast<float>(i), 256.0F), .inv_range = 0.5});
  }
  FeatureSelector selector(cam, tracked);
  std::vector<int> occupied(2, 0);
  const std::vector<FeatureSelector::Corner> corners{
      {.px = {120.0F, 240.0F}, .score = 5000.0F, .cell = 0},
      {.px = {400.0F, 256.0F}, .score = 500.0F, .cell = 1}};
  EXPECT_EQ(selector.select(corners, 1, occupied, acceptAll), std::vector<std::size_t>{1});
  EXPECT_EQ(occupied, (std::vector<int>{0, 1}));
}

// Mirrored places, far tracks around the one and near tracks around the other: only near points
// measure the translation.
TEST(FeatureSelectorTest, PrefersNearPointsWhenTheTranslationIsWeak) {
  const CameraModel cam = fisheye();
  std::vector<FeatureSelector::Known> tracked{{.px = {400.0F, 230.0F}, .inv_range = 1.0}};
  for (int i = 0; i < 30; ++i) {
    tracked.push_back(
        {.px = cv::Point2f(100.0F + static_cast<float>(10 * i), 330.0F), .inv_range = 0.02});
  }
  tracked.push_back({.px = {110.0F, 230.0F}, .inv_range = 0.02});
  FeatureSelector selector(cam, tracked);
  std::vector<int> occupied(2, 0);
  const std::vector<FeatureSelector::Corner> corners{
      {.px = {110.0F, 220.0F}, .score = 1000.0F, .cell = 0},
      {.px = {400.0F, 220.0F}, .score = 1000.0F, .cell = 1}};
  EXPECT_EQ(selector.select(corners, 1, occupied, acceptAll), std::vector<std::size_t>{1});
}

TEST(FeatureSelectorTest, KeepsTheCountAndAsksBeforeEachChoice) {
  const CameraModel cam = fisheye();
  std::vector<FeatureSelector::Corner> corners;
  corners.reserve(13);
  for (int i = 0; i < 12; ++i) {
    corners.push_back({.px = cv::Point2f(80.0F + static_cast<float>(30 * i), 200.0F),
                       .score = 800.0F,
                       .cell = static_cast<std::size_t>(i)});
  }
  corners.push_back({.px = {250.0F, 300.0F}, .score = 0.0F, .cell = 12});  // no texture
  std::vector<int> occupied(13, 0);
  FeatureSelector selector(cam, {});
  EXPECT_EQ(selector.select(corners, 5, occupied, acceptAll).size(), 5U);

  occupied.assign(13, 0);
  const auto left_half = [](const cv::Point2f& px) { return px.x < 256.0F; };
  FeatureSelector fresh(cam, {});
  const auto chosen = fresh.select(corners, 100, occupied, left_half);
  EXPECT_EQ(chosen.size(), 6U);
  for (const std::size_t i : chosen)
    EXPECT_LT(corners[i].px.x, 256.0F);
}

// The strongest corners of a cell often crowd one spot.  When the distance test refuses all but
// one, weaker corners elsewhere in the cell still fill the count.
TEST(FeatureSelectorTest, FillsTheCountPastACrowdedSpot) {
  const CameraModel cam = fisheye();
  std::vector<FeatureSelector::Corner> corners;
  corners.reserve(8);
  for (int i = 0; i < 6; ++i)
    corners.push_back({.px = cv::Point2f(200.0F + static_cast<float>(i), 200.0F), .score = 900.0F});
  corners.push_back({.px = {200.0F, 230.0F}, .score = 300.0F});
  corners.push_back({.px = {230.0F, 200.0F}, .score = 200.0F});
  std::vector<cv::Point2f> taken;
  const auto apart = [&](const cv::Point2f& px) {
    for (const auto& q : taken)
      if (cv::norm(px - q) < 8.0) return false;
    taken.push_back(px);
    return true;
  };
  std::vector<int> occupied(1, 0);
  FeatureSelector selector(cam, {});
  EXPECT_EQ(selector.select(corners, 3, occupied, apart).size(), 3U);
}
