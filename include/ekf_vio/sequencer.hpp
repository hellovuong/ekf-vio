// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// ===========================================================================
//  Sequencer — feeds IMU samples and camera frames to the estimator in the
//  order of their *exposure* time, which is the image stamp plus the
//  estimated camera-IMU time offset t̂_d.
//
//  An image stamped t was exposed at IMU time t + t_d.  The filter must clone
//  the pose at that time, so the IMU is propagated to t + t̂_d (the reading
//  linearly interpolated between the two samples around it), the frame is
//  processed, and propagation continues to the next sample.  t̂_d changes
//  while the filter runs, so events are held back by a short lag (default
//  30 ms, much more than any plausible offset) and ordered when they leave.
//
//  A frame whose exposure time falls before the last processed IMU sample
//  (an offset more negative than the lag) is processed at once, at the
//  current time; such frames are counted in lateFrames().
//
//  A gap between IMU samples longer than kMaxImuGap is not integrated: the
//  state jumps over it unchanged, and the gap is counted in skippedGaps().
// ===========================================================================

#include "ekf_vio/types.hpp"

#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <utility>

namespace ekf_vio {

template <typename Frame>
class Sequencer {
 public:
  struct Callbacks {
    std::function<double()> time_offset;                  // current t̂_d [s]
    std::function<void(const ImuData&, double)> predict;  // reading at the step end, dt
    // Called at the exposure time, after propagating to it
    std::function<void(Frame&&, double exposure_time)> update;
  };

  Sequencer(Callbacks cb, double lag = 0.03) : cb_(std::move(cb)), lag_(lag) {}

  // Start at time t0 (the filter state is at t0): IMU samples up to t0 are dropped.
  // `reading` is the IMU reading used for the first step if no earlier sample is known.
  void start(double t0, const ImuData& reading) {
    last_ = reading;
    last_.timestamp = t0;
    started_ = true;
    while (!imu_.empty() && imu_.front().timestamp <= t0)
      imu_.pop_front();
  }
  [[nodiscard]] bool started() const { return started_; }

  void pushImu(const ImuData& m) {
    imu_.push_back(m);
    newest_ = m.timestamp;
    if (started_) process(newest_ - lag_);
  }
  void pushFrame(double stamp, Frame frame) {
    frames_.emplace_back(stamp, std::move(frame));
    if (started_) process(newest_ - lag_);
  }
  // Process everything that is queued.
  void finish() {
    if (started_) process(std::numeric_limits<double>::infinity());
  }

  [[nodiscard]] int lateFrames() const { return late_; }
  [[nodiscard]] int skippedGaps() const { return gaps_; }
  static constexpr double kMaxImuGap = 0.5;  // s
  [[nodiscard]] std::size_t queuedFrames() const { return frames_.size(); }

 private:
  void process(double t_limit) {
    while (true) {
      if (!frames_.empty()) {
        const double te = frames_.front().first + cb_.time_offset();
        if (te <= last_.timestamp) {
          ++late_;
          emit(last_.timestamp);
          continue;
        }
        if (te <= t_limit && (imu_.empty() || te <= imu_.front().timestamp)) {
          if (imu_.empty() && !std::isinf(t_limit)) break;  // wait for the sample after te
          ImuData at = last_;
          if (!imu_.empty()) {
            const ImuData& b = imu_.front();
            const double a = (te - last_.timestamp) / (b.timestamp - last_.timestamp);
            at.gyro = last_.gyro + (a * (b.gyro - last_.gyro));
            at.accel = last_.accel + (a * (b.accel - last_.accel));
            at.temperature = last_.temperature + (a * (b.temperature - last_.temperature));
          }
          at.timestamp = te;
          step(at);
          emit(te);
          continue;
        }
      }
      if (!imu_.empty() && imu_.front().timestamp <= t_limit) {
        const ImuData m = imu_.front();
        imu_.pop_front();
        step(m);
        continue;
      }
      break;
    }
  }
  void step(const ImuData& m) {
    const double dt = m.timestamp - last_.timestamp;
    if (dt > kMaxImuGap) {
      ++gaps_;
    } else if (dt > 0.0) {
      cb_.predict(m, dt);
    }
    last_ = m;
  }
  void emit(double t) {
    Frame f = std::move(frames_.front().second);
    frames_.pop_front();
    cb_.update(std::move(f), t);
  }

  Callbacks cb_;
  double lag_;
  bool started_ = false;
  ImuData last_{};
  double newest_ = -std::numeric_limits<double>::infinity();
  std::deque<ImuData> imu_;
  std::deque<std::pair<double, Frame>> frames_;
  int late_ = 0;
  int gaps_ = 0;
};

}  // namespace ekf_vio
