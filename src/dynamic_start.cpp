// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/dynamic_start.hpp"

#include "ekf_vio/profiler.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace ekf_vio {

DynamicStart::DynamicStart(const Params& params, StereoRig rig, ImuState prior)
    : params_(params), rig_(std::move(rig)), prior_(std::move(prior)) {}

std::optional<DynamicStart::Attempt> DynamicStart::addImu(const ImuData& imu) {
  if (!imu_.empty() && imu.timestamp <= imu_.back().timestamp) return std::nullopt;
  imu_.push_back(imu);
  if (!due_ || imu.timestamp < frames_.back().stamp) return std::nullopt;
  due_ = false;
  return attempt();
}

void DynamicStart::addFrame(double stamp, const std::vector<Feature>& features) {
  if (!frames_.empty() && stamp - frames_.back().stamp > params_.max_frame_gap) {
    frames_.clear();
    since_attempt_ = 0;
  }
  due_ = false;
  frames_.push_back({.stamp = stamp, .features = features});
  // Keep `window` seconds (half a frame of slack) and the readings from one before its start
  const double slack = 0.5 * params_.max_frame_gap;
  while (frames_.size() > 2 && stamp - frames_[1].stamp >= params_.window - slack)
    frames_.pop_front();
  const double t_first = frames_.front().stamp;
  const auto first_needed =
      std::ranges::upper_bound(imu_, t_first, {}, &ImuData::timestamp) - imu_.begin();
  if (first_needed > 1) imu_.erase(imu_.begin(), imu_.begin() + (first_needed - 1));

  if (stamp - t_first < params_.window - slack) return;
  due_ = since_attempt_++ % std::max(params_.retry_every, 1) == 0;
}

DynamicStart::Attempt DynamicStart::attempt() const {
  EASY_BLOCK("Dynamic start", profiler::colors::Purple);
  Attempt out;
  out.stamp = frames_.back().stamp;
  out.frames = static_cast<int>(frames_.size());
  const std::vector<StereoWindow::Frame> frames(frames_.begin(), frames_.end());
  out.vision = StereoWindow(params_.vision).solve(frames, rig_);
  out.vision_ok = out.vision.ok;
  if (!out.vision_ok) return out;
  const StereoWindow::BodyPoses body = StereoWindow::toBody(out.vision, rig_);

  std::vector<DynamicInitializer::Keyframe> keyframes;
  std::vector<ImuPreintegration> pre;
  ImuPreintegrator integrator(params_.noise, prior_);
  for (std::size_t i = 0; i < frames.size(); ++i) {
    keyframes.push_back({.stamp = frames[i].stamp, .T_b0_b = body.T_b0_b[i]});
    if (i + 1 == frames.size()) break;
    const auto p = integrator.between(imu_, frames[i].stamp, frames[i + 1].stamp);
    if (!p) return out;
    pre.push_back(*p);
  }
  out.imu_ok = true;
  out.init = DynamicInitializer(params_.solver, prior_).solve(keyframes, pre, &body.cov);
  using Start = DynamicInitializer::Status;
  out.start_ok = out.init.status == Start::kAccepted || out.init.status == Start::kPoorFit ||
                 out.init.status == Start::kWeakExcitation ||
                 out.init.status == Start::kNotConverged;
  if (!out.start_ok || out.init.velocities_b0.empty()) {
    out.start_ok = false;
    return out;
  }
  VisualInertialWindow::Params jp = params_.joint;
  jp.pixel_sigma = params_.pixel_sigma_scale *
                   std::max(params_.min_pixel_sigma,
                            params_.vision.pixel_sigma * std::sqrt(out.vision.variance_factor));
  std::vector<double> stamps;
  stamps.reserve(frames.size());
  for (const auto& f : frames)
    stamps.push_back(f.stamp);
  out.joint = VisualInertialWindow(jp, prior_).solve(stamps, out.vision, rig_, pre, out.init);
  return out;
}

}  // namespace ekf_vio
