// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/motion_prior.hpp"

#include "ekf_vio/imu_propagator.hpp"

#include <algorithm>
#include <cmath>

namespace ekf_vio {

void ImuMeanPredictor::addImu(const ImuData& m) {
  if (!buf_.empty() && m.timestamp <= buf_.back().timestamp) return;
  buf_.push_back(m);
  while (buf_.front().timestamp < m.timestamp - kKeep)
    buf_.pop_front();
}

namespace {
ImuData lerp(const ImuData& a, const ImuData& b, double t) {
  const double s = (t - a.timestamp) / (b.timestamp - a.timestamp);
  return {.timestamp = t,
          .gyro = a.gyro + (s * (b.gyro - a.gyro)),
          .accel = a.accel + (s * (b.accel - a.accel))};
}
}  // namespace

bool ImuMeanPredictor::predict(ImuState& x, double t0, double t1) const {
  if (t1 < t0 || buf_.empty() || buf_.front().timestamp > t0) return false;
  if (t1 - buf_.back().timestamp > kMaxHold) return false;
  // First reading after t0
  auto it = std::ranges::upper_bound(buf_, t0, {}, &ImuData::timestamp);
  if (it != buf_.end() && it->timestamp - std::prev(it)->timestamp > kMaxGap) return false;
  ImuData last = it == buf_.end() ? buf_.back() : lerp(*std::prev(it), *it, t0);
  last.timestamp = t0;
  if (t1 == t0) return true;

  ImuPropagator::NoiseParams np;
  np.gravity = gravity_;
  ImuPropagator prop(np);
  prop.setPreviousReading(last);
  ImuState y = x;
  for (; it != buf_.end() && last.timestamp < t1; ++it) {
    if (it->timestamp - last.timestamp > kMaxGap) return false;
    const ImuData m = it->timestamp > t1 ? lerp(last, *it, t1) : *it;
    prop.propagate(y, m, m.timestamp - last.timestamp);
    last = m;
  }
  if (last.timestamp < t1) {  // after the newest reading: hold it
    ImuData m = last;
    m.timestamp = t1;
    prop.propagate(y, m, t1 - last.timestamp);
  }
  x = y;
  return true;
}

double angleToEpipolarArc(const Eigen::Vector3d& b0, const Eigen::Vector3d& b1,
                          const Sophus::SE3d& T_10, double lambda_max) {
  const auto angle = [](const Eigen::Vector3d& u, const Eigen::Vector3d& v) {
    return std::atan2(u.cross(v).norm(), u.dot(v));
  };
  const Eigen::Vector3d u = b1.normalized();
  const Eigen::Vector3d a0 = (T_10.so3() * b0).normalized();
  const Eigen::Vector3d a1 = (a0 + (lambda_max * T_10.translation())).normalized();
  const Eigen::Vector3d n = a0.cross(a1);
  if (n.norm() < 1e-12) return angle(u, a0);  // no translation across the ray: a point
  const Eigen::Vector3d nh = n.normalized();
  const Eigen::Vector3d q = u - (u.dot(nh) * nh);  // projection onto the arc's plane
  if (a0.cross(q).dot(nh) >= 0.0 && q.cross(a1).dot(nh) >= 0.0)
    return std::abs(std::asin(std::clamp(u.dot(nh), -1.0, 1.0)));
  return std::min(angle(u, a0), angle(u, a1));
}

}  // namespace ekf_vio
