// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/sequencer.hpp"

#include <gtest/gtest.h>
#include <vector>

namespace {

using ekf_vio::ImuData;
using Seq = ekf_vio::Sequencer<int>;

ImuData sample(double t) {
  ImuData m;
  m.timestamp = t;
  m.gyro = Eigen::Vector3d(t, 2.0 * t, 0.0);  // linear in t: interpolation is exact
  m.accel = Eigen::Vector3d(0.0, 0.0, 9.81 + t);
  return m;
}

// Everything the callbacks saw, in order
struct Log {
  struct Step {
    double t;
    double dt;
    Eigen::Vector3d gyro;
  };
  std::vector<Step> steps;
  std::vector<std::pair<int, double>> frames;  // (frame, exposure time)
  double td = 0.0;

  Seq make() {
    return Seq({.time_offset = [this] { return td; },
                .predict =
                    [this](const ImuData& m, double dt) {
                      steps.push_back({.t = m.timestamp, .dt = dt, .gyro = m.gyro});
                    },
                .update = [this](int&& f, double te) { frames.emplace_back(f, te); }});
  }
  // Time integrated by the steps
  [[nodiscard]] double integrated() const {
    double s = 0.0;
    for (const auto& st : steps)
      s += st.dt;
    return s;
  }
};

constexpr double kDt = 0.01;  // 100 Hz IMU

// A frame between two IMU samples is processed at stamp + t̂_d, after a step to that time with
// the interpolated reading; integration then resumes to the next sample with the remainder.
TEST(SequencerTest, ProcessesFrameAtExposureTimeWithInterpolatedReading) {
  Log log;
  log.td = 0.003;
  Seq seq = log.make();
  seq.start(0.0, sample(0.0));
  for (int k = 1; k <= 10; ++k) {
    seq.pushImu(sample(k * kDt));
    if (k == 1) seq.pushFrame(0.015, 7);  // exposed at 0.018
  }
  seq.finish();
  ASSERT_EQ(log.frames.size(), 1U);
  EXPECT_EQ(log.frames[0].first, 7);
  EXPECT_NEAR(log.frames[0].second, 0.018, 1e-12);
  // Steps: 0.01, then 0.018 (interpolated), then 0.02
  ASSERT_GE(log.steps.size(), 3U);
  EXPECT_NEAR(log.steps[1].t, 0.018, 1e-12);
  EXPECT_NEAR(log.steps[1].dt, 0.008, 1e-12);
  EXPECT_TRUE(log.steps[1].gyro.isApprox(sample(0.018).gyro, 1e-12));
  EXPECT_NEAR(log.steps[2].t, 0.02, 1e-12);
  EXPECT_NEAR(log.steps[2].dt, 0.002, 1e-12);
  EXPECT_NEAR(log.integrated(), 0.1, 1e-12);
  EXPECT_EQ(seq.lateFrames(), 0);
}

// A frame is held until the IMU has passed its exposure time by the lag.
TEST(SequencerTest, HoldsFramesForTheLag) {
  Log log;
  Seq seq = log.make();
  seq.start(0.0, sample(0.0));
  seq.pushFrame(0.015, 1);
  for (int k = 1; k <= 4; ++k)
    seq.pushImu(sample(k * kDt));  // newest 0.04: 0.04 − 0.03 < 0.015
  EXPECT_TRUE(log.frames.empty());
  seq.pushImu(sample(0.05));  // 0.05 − 0.03 ≥ 0.015
  EXPECT_EQ(log.frames.size(), 1U);
}

// A frame exactly on an IMU stamp is processed once, with no zero-length step.
TEST(SequencerTest, FrameOnAnImuStampAddsNoZeroStep) {
  Log log;
  Seq seq = log.make();
  seq.start(0.0, sample(0.0));
  seq.pushFrame(0.03, 3);
  for (int k = 1; k <= 10; ++k)
    seq.pushImu(sample(k * kDt));
  seq.finish();
  ASSERT_EQ(log.frames.size(), 1U);
  EXPECT_NEAR(log.frames[0].second, 0.03, 1e-12);
  for (const auto& st : log.steps)
    EXPECT_GT(st.dt, 0.0);
  EXPECT_EQ(log.steps.size(), 10U);
  EXPECT_NEAR(log.integrated(), 0.1, 1e-12);
}

// A frame exposed before the last integrated sample (offset more negative than the lag) is
// processed at once, at the current time, and counted.
TEST(SequencerTest, LateFrameIsProcessedNowAndCounted) {
  Log log;
  Seq seq = log.make();
  seq.start(0.0, sample(0.0));
  for (int k = 1; k <= 10; ++k)
    seq.pushImu(sample(k * kDt));  // integrated to 0.07 (lag 0.03)
  log.td = -0.05;
  seq.pushFrame(0.06, 4);  // exposed at 0.01, long integrated
  ASSERT_EQ(log.frames.size(), 1U);
  EXPECT_NEAR(log.frames[0].second, 0.07, 1e-12);
  EXPECT_EQ(seq.lateFrames(), 1);
}

// A gap longer than kMaxImuGap is not integrated, and it is counted.
TEST(SequencerTest, LongImuGapIsSkippedAndCounted) {
  Log log;
  Seq seq = log.make();
  seq.start(0.0, sample(0.0));
  seq.pushImu(sample(0.01));
  seq.pushImu(sample(0.01 + Seq::kMaxImuGap + 0.1));
  seq.pushImu(sample(0.02 + Seq::kMaxImuGap + 0.1));
  seq.finish();
  EXPECT_EQ(seq.skippedGaps(), 1);
  ASSERT_EQ(log.steps.size(), 2U);
  EXPECT_NEAR(log.integrated(), 0.02, 1e-12);
}

// Samples up to the start time are dropped.
TEST(SequencerTest, DropsSamplesBeforeStart) {
  Log log;
  Seq seq = log.make();
  seq.pushImu(sample(0.00));
  seq.pushImu(sample(0.01));
  seq.pushImu(sample(0.02));
  seq.start(0.01, sample(0.01));
  seq.finish();
  ASSERT_EQ(log.steps.size(), 1U);
  EXPECT_NEAR(log.steps[0].t, 0.02, 1e-12);
  EXPECT_NEAR(log.steps[0].dt, 0.01, 1e-12);
}

}  // namespace
