// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/types.hpp"

#include <array>
#include <cmath>
#include <random>

namespace ekf_vio::test {

// A smooth handheld-like motion with closed-form position, velocity and acceleration, and
// the IMU readings it produces.  World z is up; gravity is (0, 0, −gravity).
//
//   p(t)  = Σ_k A_k sin(2π f_k t + φ_k)                 per axis, two tones
//   R(t)  = R_0 Exp(θ(t)),  θ(t) = Σ_k B_k sin(2π h_k t + ψ_k)
//   ω(t)  = Log(R(t−h)ᵀ R(t+h)) / 2h                    body rate, central difference (h = 1e-5 s,
//                                                       error ~ h² ω‴ ≈ 1e-8 rad/s)
//   a_m   = R(t)ᵀ (p̈(t) + g e_z) + b_a,   ω_m = ω(t) + b_g
struct HandheldMotion {
  Sophus::SO3d R0;
  double pos_scale = 1.0;  // scales A_k: 1 ≈ 0.5 m/s, 2.8 m/s² peaks per axis
  double rot_scale = 1.0;  // scales B_k: 1 ≈ ±8°, 0.6 rad/s peaks per axis
  std::array<Eigen::Vector3d, 2> phase_p{Eigen::Vector3d(0.0, 1.3, 2.1),
                                         Eigen::Vector3d(0.7, 2.9, 4.0)};
  std::array<Eigen::Vector3d, 2> phase_r{Eigen::Vector3d(0.4, 1.9, 3.3),
                                         Eigen::Vector3d(2.2, 0.1, 5.0)};
  Eigen::Vector3d b_g = Eigen::Vector3d::Zero();
  Eigen::Vector3d b_a = Eigen::Vector3d::Zero();
  double gravity = GRAVITY;

  static constexpr std::array<double, 2> kFp{0.6, 1.7};     // Hz
  static constexpr std::array<double, 2> kAp{0.10, 0.012};  // m
  static constexpr std::array<double, 2> kFr{0.5, 1.3};     // Hz
  static constexpr std::array<double, 2> kAr{0.12, 0.03};   // rad

  void randomize(std::mt19937& rng) {
    std::uniform_real_distribution<double> u(0.0, 2.0 * M_PI);
    for (auto& ph : phase_p)
      ph = Eigen::Vector3d(u(rng), u(rng), u(rng));
    for (auto& ph : phase_r)
      ph = Eigen::Vector3d(u(rng), u(rng), u(rng));
    std::uniform_real_distribution<double> a(-1.0, 1.0);
    R0 = Sophus::SO3d::exp(Eigen::Vector3d(0, 0, M_PI * a(rng))) *
         Sophus::SO3d::exp(Eigen::Vector3d(0.6 * a(rng), 0.6 * a(rng), 0.0));
  }

  // n-th time derivative of the position (n = 0, 1, 2)
  [[nodiscard]] Eigen::Vector3d position(double t, int n = 0) const {
    Eigen::Vector3d out = Eigen::Vector3d::Zero();
    for (std::size_t k = 0; k < 2; ++k) {
      const double w = 2.0 * M_PI * kFp[k];
      const double amp = pos_scale * kAp[k] * std::pow(w, n);
      for (int ax = 0; ax < 3; ++ax)
        out[ax] += amp * std::sin((w * t) + phase_p[k][ax] + (0.5 * M_PI * n));
    }
    return out;
  }
  [[nodiscard]] Sophus::SO3d rotation(double t) const {
    Eigen::Vector3d th = Eigen::Vector3d::Zero();
    for (std::size_t k = 0; k < 2; ++k)
      for (int ax = 0; ax < 3; ++ax)
        th[ax] += rot_scale * kAr[k] * std::sin((2.0 * M_PI * kFr[k] * t) + phase_r[k][ax]);
    return R0 * Sophus::SO3d::exp(th);
  }
  [[nodiscard]] Sophus::SE3d pose(double t) const { return {rotation(t), position(t)}; }
  [[nodiscard]] Eigen::Vector3d velocity(double t) const { return position(t, 1); }
  [[nodiscard]] Eigen::Vector3d bodyRate(double t) const {
    const double h = 1e-5;
    return (rotation(t - h).inverse() * rotation(t + h)).log() / (2.0 * h);
  }

  // Reading at time t without noise
  [[nodiscard]] ImuData imu(double t) const {
    ImuData m;
    m.timestamp = t;
    m.gyro = bodyRate(t) + b_g;
    m.accel = (rotation(t).inverse() * (position(t, 2) + Eigen::Vector3d(0, 0, gravity))) + b_a;
    return m;
  }
  // Reading with white noise of densities sigma_g, sigma_a sampled at `rate`
  [[nodiscard]] ImuData imu(double t, double sigma_g, double sigma_a, double rate,
                            std::mt19937& rng) const {
    std::normal_distribution<double> n(0.0, 1.0);
    const double sd = std::sqrt(rate);
    ImuData m = imu(t);
    m.gyro += sigma_g * sd * Eigen::Vector3d(n(rng), n(rng), n(rng));
    m.accel += sigma_a * sd * Eigen::Vector3d(n(rng), n(rng), n(rng));
    return m;
  }
};

}  // namespace ekf_vio::test
