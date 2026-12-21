// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/imu_preintegration.hpp"

#include <utility>

namespace ekf_vio {

namespace {
ImuPropagator::NoiseParams withoutGravity(ImuPropagator::NoiseParams noise) {
  noise.gravity = 0.0;
  return noise;
}
}  // namespace

ImuPreintegration::Deltas ImuPreintegration::corrected(const Eigen::Vector3d& bg,
                                                       const Eigen::Vector3d& ba) const {
  Eigen::Matrix<double, 6, 1> db;
  db << bg - b_g, ba - b_a;
  const Eigen::Matrix<double, 9, 1> d = J * db;
  return {.dR = dR * Sophus::SO3d::exp(d.segment<3>(6)),
          .dv = dv + d.segment<3>(3),
          .dp = dp + d.segment<3>(0)};
}

ImuPreintegrator::ImuPreintegrator(const ImuPropagator::NoiseParams& noise, ImuState bias)
    : propagator_(withoutGravity(noise)), bias_(std::move(bias)) {
  bias_.T_wb = Sophus::SE3d();
  bias_.v.setZero();
  x_ = bias_;
  Phi_.setIdentity();
  Q_.setZero();
  out_.b_g = bias_.b_g;
  out_.b_a = bias_.b_a;
}

void ImuPreintegrator::start(const ImuData& first) {
  x_ = bias_;
  Phi_.setIdentity();
  Q_.setZero();
  last_t_ = first.timestamp;
  propagator_.setPreviousReading(first);
  out_ = ImuPreintegration{};
  out_.b_g = bias_.b_g;
  out_.b_a = bias_.b_a;
}

void ImuPreintegrator::add(const ImuData& imu) {
  const double dt = imu.timestamp - last_t_;
  if (dt <= 0.0) return;
  const ImuPropagator::Transition tr = propagator_.propagate(x_, imu, dt);
  Phi_ = tr.Phi * Phi_;
  Q_ = tr.Phi * Q_ * tr.Phi.transpose() + tr.Q_d;
  last_t_ = imu.timestamp;

  out_.dt += dt;
  out_.dR = x_.T_wb.so3();
  out_.dv = x_.v;
  out_.dp = x_.T_wb.translation();
  out_.J = Phi_.block<9, 6>(0, 9);
  out_.cov = Q_.topLeftCorner<9, 9>();
}

ImuData ImuPreintegrator::interpolate(const ImuData& a, const ImuData& b, double t) {
  const double span = b.timestamp - a.timestamp;
  const double w = span > 0.0 ? (t - a.timestamp) / span : 0.0;
  return {.timestamp = t,
          .gyro = ((1.0 - w) * a.gyro) + (w * b.gyro),
          .accel = ((1.0 - w) * a.accel) + (w * b.accel)};
}

}  // namespace ekf_vio
