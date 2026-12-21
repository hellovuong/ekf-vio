// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/stereo_window.hpp"

#include "ekf_vio/dynamic_initializer.hpp"
#include "ekf_vio/dynamic_start.hpp"
#include "ekf_vio/imu_preintegration.hpp"
#include "ekf_vio/math_utils.hpp"
#include "ekf_vio/vi_window.hpp"

#include "handheld_motion.hpp"

#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>
#include <numbers>
#include <optional>
#include <random>
#include <vector>

namespace {

using ekf_vio::DynamicInitializer;
using ekf_vio::Feature;
using ekf_vio::ImuData;
using ekf_vio::ImuPreintegration;
using ekf_vio::ImuPreintegrator;
using ekf_vio::ImuPropagator;
using ekf_vio::ImuState;
using ekf_vio::StereoRig;
using ekf_vio::StereoWindow;
using ekf_vio::test::HandheldMotion;

constexpr double kFrameRate = 20.0;
constexpr double kImuRate = 200.0;

// A 512 × 512 pinhole pair with a 10 cm baseline (the size of the TUM-VI rig), the camera
// looking along body x
StereoRig rig() {
  Eigen::Matrix3d R_ci;  // camera z = body x, camera x = −body y, camera y = −body z
  R_ci << 0, -1, 0, 0, 0, -1, 1, 0, 0;
  const Sophus::SE3d T_c_i(Sophus::SO3d(R_ci), Eigen::Vector3d(0.02, -0.01, 0.03));
  return StereoRig::rectified(190.0, 190.0, 255.5, 255.5, 0.10, T_c_i, 512, 512);
}

// Points on the walls of a 6 × 6 × 3 m room around the origin
std::vector<Eigen::Vector3d> room(std::mt19937& rng, int n) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<Eigen::Vector3d> pts;
  for (int i = 0; i < n; ++i) {
    Eigen::Vector3d p(3.0 * u(rng), 3.0 * u(rng), 1.5 * u(rng));
    const int wall = i % 4;
    if (wall == 0) p.x() = 3.0;
    if (wall == 1) p.x() = -3.0;
    if (wall == 2) p.y() = 3.0;
    if (wall == 3) p.y() = -3.0;
    pts.push_back(p);
  }
  return pts;
}

// The frames a tracker would deliver: pixels with noise, and the stereo triangulation
std::vector<StereoWindow::Frame> observe(const HandheldMotion& m, const StereoRig& r,
                                         const std::vector<Eigen::Vector3d>& pts, double t0,
                                         double duration, double pixel_noise, std::mt19937& rng) {
  std::normal_distribution<double> n(0.0, pixel_noise);
  std::vector<StereoWindow::Frame> frames;
  const int n_frames = static_cast<int>(std::lround(duration * kFrameRate)) + 1;
  for (int f = 0; f < n_frames; ++f) {
    StereoWindow::Frame frame;
    frame.stamp = t0 + (f / kFrameRate);
    const Sophus::SE3d T_c_w = r.T_c0_i * m.pose(frame.stamp).inverse();
    for (std::size_t i = 0; i < pts.size(); ++i) {
      const Eigen::Vector3d p0 = T_c_w * pts[i];
      const Eigen::Vector3d p1 = r.T_c1_c0 * p0;
      Eigen::Vector2d uv0;
      Eigen::Vector2d uv1;
      if (p0.z() < 0.3 || !r.cam0.project(p0, uv0) || !r.cam0.inImage(uv0, 5.0)) continue;
      Feature ft{};
      ft.id = static_cast<int>(i);
      ft.u_l = uv0.x() + n(rng);
      ft.v_l = uv0.y() + n(rng);
      ft.stereo = p1.z() > 0.3 && r.cam1.project(p1, uv1) && r.cam1.inImage(uv1, 5.0);
      ft.p_c.setZero();
      if (ft.stereo) {
        ft.u_r = uv1.x() + n(rng);
        ft.v_r = uv1.y() + n(rng);
        // Rectified triangulation from the noisy pixels
        const double fx = r.cam0.intrinsics()[0];
        const double b = -r.T_c1_c0.translation().x();
        const double d = std::max(ft.u_l - ft.u_r, 0.2);
        const double z = fx * b / d;
        ft.p_c = Eigen::Vector3d((ft.u_l - r.cam0.intrinsics()[2]) * z / fx,
                                 (ft.v_l - r.cam0.intrinsics()[3]) * z / fx, z);
      }
      frame.features.push_back(ft);
    }
    frames.push_back(std::move(frame));
  }
  return frames;
}

double deg(double rad) {
  return rad * 180.0 / std::numbers::pi;
}

// ---------------------------------------------------------------------------
TEST(StereoWindowTest, ExactWithoutNoise) {
  HandheldMotion m;
  m.R0 = Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.7));
  std::mt19937 rng(1);
  const StereoRig r = rig();
  const auto frames = observe(m, r, room(rng, 400), 0.2, 1.0, 0.0, rng);
  const auto res = StereoWindow(StereoWindow::Params{}).solve(frames, r);
  ASSERT_TRUE(res.ok);
  EXPECT_GT(res.landmarks, 50);
  EXPECT_LT(res.rms_px, 1e-6);
  const auto body = StereoWindow::toBody(res, r);
  const Sophus::SE3d T0 = m.pose(0.2);
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const Sophus::SE3d truth = T0.inverse() * m.pose(frames[i].stamp);
    EXPECT_LT((truth.so3().inverse() * body.T_b0_b[i].so3()).log().norm(), 1e-7);
    EXPECT_LT((truth.translation() - body.T_b0_b[i].translation()).norm(), 1e-7);
  }
}

// The pose covariance against the errors over random scenes (body poses, the solver's order)
TEST(StereoWindowTest, CovarianceMatchesErrors) {
  const StereoRig r = rig();
  std::mt19937 rng(2);
  const int runs = 40;
  const double pixel_noise = 0.3;
  double nees_last = 0.0;
  double nees_all = 0.0;
  double vf = 0.0;
  double sq_rot = 0.0;
  double sq_pos = 0.0;
  int n_all = 0;
  for (int k = 0; k < runs; ++k) {
    HandheldMotion m;
    m.randomize(rng);
    const auto frames = observe(m, r, room(rng, 400), 0.0, 1.0, pixel_noise, rng);
    const auto res = StereoWindow(StereoWindow::Params{}).solve(frames, r);
    ASSERT_TRUE(res.ok);
    vf += res.variance_factor;
    const auto body = StereoWindow::toBody(res, r);
    const Sophus::SE3d T0 = m.pose(0.0);
    const auto n = static_cast<Eigen::Index>(frames.size());
    Eigen::VectorXd e(6 * (n - 1));
    for (Eigen::Index i = 1; i < n; ++i) {
      const auto si = static_cast<std::size_t>(i);
      const Sophus::SE3d truth = T0.inverse() * m.pose(frames[si].stamp);
      // R̃ = R Exp(ε), p̃ = p + η
      e.segment<3>(6 * (i - 1)) = (truth.so3().inverse() * body.T_b0_b[si].so3()).log();
      e.segment<3>((6 * (i - 1)) + 3) = body.T_b0_b[si].translation() - truth.translation();
    }
    const Eigen::Matrix<double, 6, 1> last = e.tail<6>();
    nees_last += last.dot(body.cov.bottomRightCorner<6, 6>().ldlt().solve(last)) / 6.0;
    nees_all += e.dot(body.cov.ldlt().solve(e)) / static_cast<double>(e.size());
    sq_rot += last.head<3>().squaredNorm();
    sq_pos += last.tail<3>().squaredNorm();
    ++n_all;
  }
  std::printf("last pose after 1 s: rotation RMS %.3f mrad, position RMS %.2f mm\n",
              1e3 * std::sqrt(sq_rot / n_all), 1e3 * std::sqrt(sq_pos / n_all));
  std::printf("variance factor %.3f (expected %.3f), NEES/dof last pose %.2f, all poses %.2f\n",
              vf / n_all, (pixel_noise / 0.5) * (pixel_noise / 0.5), nees_last / n_all,
              nees_all / n_all);
  EXPECT_NEAR(vf / n_all, 0.36, 0.04);
  EXPECT_NEAR(nees_last / n_all, 1.0, 0.3);
  EXPECT_NEAR(nees_all / n_all, 1.0, 0.2);
}

// Yaw-free errors of a start state against the motion and their NEES per degree of freedom
// (as in dynamic_initializer_test)
struct Score {
  int n = 0;
  double nees_tilt = 0, nees_v = 0, nees_bg = 0, nees_ba = 0, sq_tilt = 0, sq_v = 0;
  void add(const ImuState& x0, const ekf_vio::ImuMat& P0, double stamp, const HandheldMotion& m) {
    const Sophus::SO3d R_true = m.rotation(stamp);
    const Sophus::SO3d& R = x0.T_wb.so3();
    const Eigen::Vector3d z = R.inverse() * Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d tilt =
        -ekf_vio::math::skew(z) * ((R_true.inverse() * Eigen::Vector3d::UnitZ()) - z);
    Eigen::Matrix<double, 3, 2> B;
    B.col(0) = z.unitOrthogonal();
    B.col(1) = z.cross(B.col(0));
    const Eigen::Vector2d t2 = B.transpose() * tilt;
    nees_tilt += t2.dot((B.transpose() * P0.block<3, 3>(6, 6) * B).ldlt().solve(t2)) / 2.0;
    const Eigen::Vector3d vb = R.inverse() * x0.v;
    const Eigen::Vector3d ev = (R_true.inverse() * m.velocity(stamp)) - vb;
    Eigen::Matrix<double, 3, 6> A;
    A << R.matrix().transpose(), ekf_vio::math::skew(vb);
    nees_v += ev.dot((A * P0.block<6, 6>(3, 3) * A.transpose()).ldlt().solve(ev)) / 3.0;
    const Eigen::Vector3d ebg = m.b_g - x0.b_g;
    nees_bg += ebg.dot(P0.block<3, 3>(9, 9).ldlt().solve(ebg)) / 3.0;
    const Eigen::Vector3d eba = m.b_a - x0.b_a;
    nees_ba += eba.dot(P0.block<3, 3>(12, 12).ldlt().solve(eba)) / 3.0;
    sq_tilt += tilt.squaredNorm();
    sq_v += ev.squaredNorm();
    ++n;
  }
  void print(const char* label) const {
    std::printf(
        "%-28s n %d, tilt RMS %.3f deg, v RMS %.4f m/s, NEES/dof tilt %.2f v %.2f "
        "b_g %.2f b_a %.2f\n",
        label, n, deg(std::sqrt(sq_tilt / n)), std::sqrt(sq_v / n), nees_tilt / n, nees_v / n,
        nees_bg / n, nees_ba / n);
  }
};

// The whole chain on simulated data: tracks → poses and their covariance → start values →
// joint adjustment of vision and IMU
TEST(StereoWindowTest, ChainToTheInitialState) {
  const StereoRig r = rig();
  std::mt19937 rng(3);
  std::normal_distribution<double> nd(0.0, 1.0);
  const ImuPropagator::NoiseParams noise;
  const DynamicInitializer init(DynamicInitializer::Params{});
  const double pixel_noise = 0.3;
  ekf_vio::VisualInertialWindow::Params jp;
  jp.pixel_sigma = pixel_noise;
  const ekf_vio::VisualInertialWindow joint(jp, ImuState{});
  const int runs = 60;
  double chi2 = 0.0;
  double imu_chi2 = 0.0;
  double fit = 0.0;
  double fit_max = 0.0;
  Score loose;
  Score tight;
  for (int k = 0; k < runs; ++k) {
    HandheldMotion m;
    m.randomize(rng);
    m.b_g = 0.02 * Eigen::Vector3d(nd(rng), nd(rng), nd(rng));
    m.b_a = 0.1 * Eigen::Vector3d(nd(rng), nd(rng), nd(rng));
    const auto frames = observe(m, r, room(rng, 400), 0.0, 2.0, pixel_noise, rng);
    const auto res = StereoWindow(StereoWindow::Params{}).solve(frames, r);
    ASSERT_TRUE(res.ok);
    const auto body = StereoWindow::toBody(res, r);

    std::vector<ImuData> imu;
    for (int i = -2; i <= static_cast<int>(2.0 * kImuRate) + 2; ++i)
      imu.push_back(m.imu(i / kImuRate, noise.sigma_gyro, noise.sigma_accel, kImuRate, rng));
    std::vector<DynamicInitializer::Keyframe> kfs;
    std::vector<ImuPreintegration> pre;
    std::vector<double> stamps;
    ImuPreintegrator integrator(noise, ImuState{});
    for (std::size_t i = 0; i < frames.size(); ++i) {
      stamps.push_back(frames[i].stamp);
      kfs.push_back({.stamp = frames[i].stamp, .T_b0_b = body.T_b0_b[i]});
      if (i + 1 < frames.size()) {
        const auto p = integrator.between(imu, frames[i].stamp, frames[i + 1].stamp);
        if (!p.has_value()) {
          FAIL() << "readings do not cover the interval";
          return;
        }
        pre.push_back(*p);
      }
    }
    const auto out = init.solve(kfs, pre, &body.cov);
    chi2 += out.chi2_per_dof;
    ASSERT_EQ(out.status, DynamicInitializer::Status::kAccepted);
    loose.add(out.x0, out.P0, out.stamp, m);

    const auto j = joint.solve(stamps, res, r, pre, out);
    ASSERT_EQ(j.status, ekf_vio::VisualInertialWindow::Status::kAccepted);
    imu_chi2 += j.imu_chi2_per_dof;
    fit += j.fit_per_dof;
    fit_max = std::max(fit_max, j.fit_per_dof);
    EXPECT_LT(j.decrement, 0.01);
    EXPECT_NEAR(j.pixel_rms, pixel_noise, 0.05);
    tight.add(j.x0, j.P0, j.stamp, m);

    if (k == 0) {
      // Readings that contradict the pictures: a gyro offset of 0.1 rad/s in the second half
      // (0.1 rad over the window, against poses good to a few mrad).  The biases can absorb
      // the mean only, so the IMU must add far more cost than its degrees of freedom.
      std::vector<ImuData> bad_imu = imu;
      for (std::size_t i = bad_imu.size() / 2; i < bad_imu.size(); ++i)
        bad_imu[i].gyro.x() += 0.1;
      std::vector<ImuPreintegration> bad;
      for (std::size_t i = 0; i + 1 < frames.size(); ++i) {
        const auto p = integrator.between(bad_imu, frames[i].stamp, frames[i + 1].stamp);
        if (!p.has_value()) {
          FAIL() << "readings do not cover the interval";
          return;
        }
        bad.push_back(*p);
      }
      const auto jb = joint.solve(stamps, res, r, bad, out);
      EXPECT_GT(jb.fit_per_dof, jp.max_fit_per_dof);
      EXPECT_NE(jb.status, ekf_vio::VisualInertialWindow::Status::kAccepted);

      // An adjustment stopped after one step is not at a minimum and must not pass as one
      ekf_vio::VisualInertialWindow::Params one = jp;
      one.iterations = 1;
      DynamicInitializer::Result far = out;
      for (auto& v : far.velocities_b0)
        v += Eigen::Vector3d(0.5, -0.5, 0.5);
      const auto js =
          ekf_vio::VisualInertialWindow(one, ImuState{}).solve(stamps, res, r, pre, far);
      EXPECT_GT(js.decrement, one.max_decrement);
      EXPECT_EQ(js.status, ekf_vio::VisualInertialWindow::Status::kNotConverged);
      StereoWindow::Params sp;
      sp.iterations = 1;
      sp.trim_rounds = 0;
      EXPECT_FALSE(StereoWindow(sp).solve(frames, r).ok);
    }
  }
  std::printf(
      "chi2/dof of the start solve %.2f, IMU chi2/dof of the joint solve %.2f, "
      "fit per dof of the joint solve: mean %.2f, largest %.2f\n",
      chi2 / runs, imu_chi2 / runs, fit / runs, fit_max);
  loose.print("poses from vision, then IMU");
  tight.print("joint");
  EXPECT_NEAR(chi2 / runs, 1.0, 0.15);
  // The cost the IMU adds is χ²(6N − 11) / (6N − 11): mean 1, σ 0.09 for one window.  (The
  // start is the optimum of the pixels under StereoWindow's weights, not exactly under the
  // joint ones, which makes the mean read a few percent low.)
  EXPECT_NEAR(fit / runs, 1.0, 0.15);
  EXPECT_LT(fit_max, 1.5);
  EXPECT_LT(deg(std::sqrt(tight.sq_tilt / tight.n)), 0.8);
  for (const Score* s : {&loose, &tight}) {
    for (const double v :
         {s->nees_tilt / s->n, s->nees_v / s->n, s->nees_bg / s->n, s->nees_ba / s->n}) {
      EXPECT_GT(v, 0.6);
      EXPECT_LT(v, 1.5);
    }
  }
}

// DynamicStart as the runner drives it: frames and readings in time order, an attempt once the
// window is full and the readings have reached the newest frame
TEST(StereoWindowTest, DynamicStartFromAStream) {
  const StereoRig r = rig();
  std::mt19937 rng(4);
  HandheldMotion m;
  m.randomize(rng);
  m.b_g = Eigen::Vector3d(0.01, -0.02, 0.015);
  m.b_a = Eigen::Vector3d(0.05, -0.08, 0.03);
  const ImuPropagator::NoiseParams noise;
  ekf_vio::DynamicStart::Params params;
  params.noise = noise;
  params.pixel_sigma_scale = 1.0;  // the simulated pixel noise is white
  ekf_vio::DynamicStart start(params, r, ImuState{});
  const auto frames = observe(m, r, room(rng, 400), 0.0, 3.0, 0.3, rng);

  std::size_t next_frame = 0;
  int attempts = 0;
  std::optional<ekf_vio::DynamicStart::Attempt> first;
  for (int i = 0; i <= static_cast<int>(3.0 * kImuRate) + 2 && !first; ++i) {
    const double t = (i - 1) / kImuRate;
    // A frame stamped t arrives before the reading stamped t
    while (next_frame < frames.size() && frames[next_frame].stamp <= t + 1e-9) {
      start.addFrame(frames[next_frame].stamp, frames[next_frame].features);
      ++next_frame;
    }
    const auto a = start.addImu(m.imu(t, noise.sigma_gyro, noise.sigma_accel, kImuRate, rng));
    if (!a) continue;
    ++attempts;
    EXPECT_GE(t, a->stamp);  // not before the readings cover the frame
    if (a->accepted()) first = a;
  }
  if (!first.has_value()) {
    FAIL() << "no window accepted";
    return;
  }
  const ekf_vio::DynamicStart::Attempt& got = *first;
  EXPECT_EQ(attempts, 1);
  EXPECT_NEAR(got.stamp, 1.95, 1e-6);  // the first window of 2 s (40 frames)
  EXPECT_EQ(got.frames, 40);
  Score s;
  s.add(got.joint.x0, got.joint.P0, got.joint.stamp, m);
  EXPECT_LT(deg(std::sqrt(s.sq_tilt)), 1.0);
  EXPECT_LT(std::sqrt(s.sq_v), 0.02);
  EXPECT_LT((got.joint.x0.b_g - m.b_g).norm(), 3e-3);

  // A gap in the frames empties the window: no attempt until it is full again
  ekf_vio::DynamicStart gap(params, r, ImuState{});
  int gap_attempts = 0;
  for (int i = 0; i <= static_cast<int>(3.0 * kImuRate); ++i) {
    const double t = i / kImuRate;
    for (const auto& f : frames) {
      const bool dropped = f.stamp > 0.99 && f.stamp < 1.21;  // 0.25 s without frames
      if (!dropped && std::abs(f.stamp - t) < 1e-9) gap.addFrame(f.stamp, f.features);
    }
    if (gap.addImu(m.imu(t)).has_value()) ++gap_attempts;
  }
  // 0.95 s before the gap and 1.75 s after it: never a full window
  EXPECT_EQ(gap_attempts, 0);
}

}  // namespace
