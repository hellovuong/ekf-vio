// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/feature_selector.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace ekf_vio {

namespace {
constexpr double kTrackedScore = 1000.0;  // a tracked feature has proven its texture
}  // namespace

FeatureSelector::FeatureSelector(const CameraModel& cam, std::span<const Known> tracked)
    : cam_(cam) {
  for (const Known& k : tracked) {
    if (k.inv_range > 0.0)
      ranges_.push_back({.px = k.px, .inv_range = std::max(k.inv_range, kMinInvRange)});
  }
  // A weak prior, 0.1 rad and 0.1 m, keeps C finite without tracked features
  Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Identity() * 1e2;
  Row H;
  for (const Known& k : tracked) {
    if (jacobian(k.px, kTrackedScore, H)) information += H.transpose() * H;
  }
  C_ = information.inverse();
}

// Mean of the known inverse ranges, weighted by about the distance to the power −4 beyond 10 px
double FeatureSelector::inverseRangeAt(const cv::Point2f& px) const {
  constexpr double kDefault = 0.3;  // 1/m, without any known range
  double weights = 1e-9;
  double sum = weights * kDefault;
  for (const Known& k : ranges_) {
    const double dx = px.x - k.px.x;
    const double dy = px.y - k.px.y;
    const double d2 = (dx * dx) + (dy * dy);
    const double w = 1.0 / (100.0 + (d2 * d2 / 100.0));
    weights += w;
    sum += w * k.inv_range;
  }
  return sum / weights;
}

bool FeatureSelector::jacobian(const cv::Point2f& px, double score, Row& H) const {
  // Matching error: a floor from what the patch model misses, and the image noise σ_n² / λ_min
  constexpr double kFloor = 0.3;      // px
  constexpr double kNoiseVar = 25.0;  // grey levels²
  constexpr double kMinCos = 0.2;
  Eigen::Vector3d b;
  if (!cam_.unproject(Eigen::Vector2d(px.x, px.y), b)) return false;
  b.normalize();
  const Eigen::Vector3d u = b.unitOrthogonal();
  Eigen::Matrix<double, 2, 3> P;
  P << u.transpose(), b.cross(u).transpose();
  const double sigma = std::sqrt((kFloor * kFloor) + (kNoiseVar / std::max(score, 1.0)));
  const double w = cam_.intrinsics()(0) * std::max(b.z(), kMinCos) / sigma;
  H.leftCols<3>() = w * P * Sophus::SO3d::hat(b);
  H.rightCols<3>() = w * inverseRangeAt(px) * P;
  return true;
}

std::vector<std::size_t> FeatureSelector::select(
    std::span<const Corner> corners, std::size_t count, std::vector<int>& occupied,
    const std::function<bool(const cv::Point2f&)>& accept) {
  // `corners` comes sorted by score.  Each round takes the next few of every cell: usually the
  // first round is enough, and more follow only while corners fail `accept`.
  constexpr int kPerCell = 3;
  struct Candidate {
    std::size_t index;
    Row H;
    double gain = 0.0;
  };
  std::vector<std::size_t> waiting(corners.size());
  for (std::size_t i = 0; i < waiting.size(); ++i)
    waiting[i] = i;
  std::vector<std::size_t> chosen;
  while (chosen.size() < count && !waiting.empty()) {
    std::vector<Candidate> candidates;
    std::vector<std::size_t> later;
    std::vector<int> per_cell(occupied.size(), 0);
    for (const std::size_t i : waiting) {
      if (corners[i].score <= 0.0f) continue;
      int& n = per_cell[corners[i].cell];
      if (n >= kPerCell) {
        later.push_back(i);
        continue;
      }
      Candidate c{.index = i, .H = {}};
      if (!jacobian(corners[i].px, corners[i].score, c.H)) continue;
      ++n;
      candidates.push_back(c);
    }
    waiting = std::move(later);

    // Every choice lowers the gain of the others or leaves it: C shrinks and the cells fill up.  So
    // an old gain is an upper bound, and the largest one that is still right when computed again is
    // the best of all.  That leaves most gains untouched in each step.
    const auto gain = [&](const Candidate& c) {
      const Eigen::Matrix2d S = Eigen::Matrix2d::Identity() + (c.H * C_ * c.H.transpose());
      return S.determinant() / (1.0 + occupied[corners[c.index].cell]);
    };
    for (Candidate& c : candidates)
      c.gain = gain(c);
    std::ranges::make_heap(candidates, {}, &Candidate::gain);
    while (chosen.size() < count && !candidates.empty()) {
      std::ranges::pop_heap(candidates, {}, &Candidate::gain);
      Candidate& c = candidates.back();
      c.gain = gain(c);
      if (candidates.size() > 1 && c.gain < candidates.front().gain) {
        std::ranges::push_heap(candidates, {}, &Candidate::gain);
        continue;
      }
      if (accept(corners[c.index].px)) {
        ++occupied[corners[c.index].cell];
        chosen.push_back(c.index);
        const Eigen::Matrix2d S = Eigen::Matrix2d::Identity() + (c.H * C_ * c.H.transpose());
        const Eigen::Matrix<double, 6, 2> K = C_ * c.H.transpose() * S.inverse();
        C_ -= K * c.H * C_;
      }
      candidates.pop_back();
    }
  }
  return chosen;
}

}  // namespace ekf_vio
