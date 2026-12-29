// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <sophus/se3.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <utility>
#include <vector>

namespace ekf_vio {

// Motion of a frame (body or camera) while the rows of one image are exposed: the pose at τ seconds
// from the middle row, relative to the pose at the middle row, T_mid⁻¹ T(τ).  It is sampled at the
// IMU readings and interpolated between them, with an error of a·dt²/8 and ω̇·dt²/8 for a spacing dt
// (5 ms: 16 µm at 5 m/s², 0.03 mrad at 10 rad/s²).
class RowMotion {
 public:
  struct Sample {
    double tau;  // s
    Sophus::SE3d pose;
  };

  RowMotion() = default;
  explicit RowMotion(std::vector<Sample> samples) : samples_(std::move(samples)) {
    std::ranges::sort(samples_, {}, &Sample::tau);
  }

  [[nodiscard]] bool empty() const { return samples_.empty(); }

  // Outside the samples the first or last one is held; the identity without samples
  [[nodiscard]] Sophus::SE3d at(double tau) const {
    if (samples_.empty()) return {};
    const auto next = std::ranges::lower_bound(samples_, tau, {}, &Sample::tau);
    if (next == samples_.begin()) return next->pose;
    if (next == samples_.end()) return samples_.back().pose;
    const Sample& a = *std::prev(next);
    const Sample& b = *next;
    const double s = (tau - a.tau) / (b.tau - a.tau);
    return {a.pose.so3() * Sophus::SO3d::exp(s * (a.pose.so3().inverse() * b.pose.so3()).log()),
            a.pose.translation() + (s * (b.pose.translation() - a.pose.translation()))};
  }

  // The same motion for a frame fixed to this one, T_other_this: T M(τ) T⁻¹
  [[nodiscard]] RowMotion of(const Sophus::SE3d& T_other_this) const {
    RowMotion out = *this;
    const Sophus::SE3d inverse = T_other_this.inverse();
    for (Sample& s : out.samples_)
      s.pose = T_other_this * s.pose * inverse;
    return out;
  }

 private:
  std::vector<Sample> samples_;  // by τ
};

}  // namespace ekf_vio
