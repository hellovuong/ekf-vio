// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/motion_prior.hpp"

#include "ekf_vio/imu_propagator.hpp"
#include "ekf_vio/profiler.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <utility>
#include <vector>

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
          .accel = a.accel + (s * (b.accel - a.accel)),
          .temperature = a.temperature + (s * (b.temperature - a.temperature))};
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
  prop.setTemperatureReference(temp_ref_);
  prop.setPreviousReading(last);
  ImuState y = x;
  for (; it != buf_.end() && last.timestamp < t1; ++it) {
    if (it->timestamp - last.timestamp > kMaxGap) return false;
    const ImuData m = it->timestamp > t1 ? lerp(last, *it, t1) : *it;
    prop.propagateMean(y, m, m.timestamp - last.timestamp);
    last = m;
  }
  if (last.timestamp < t1) {  // after the newest reading: hold it
    ImuData m = last;
    m.timestamp = t1;
    prop.propagateMean(y, m, t1 - last.timestamp);
  }
  x = y;
  return true;
}

std::optional<RowMotion> ImuMeanPredictor::rowMotion(const ImuState& x, double t_x, double t,
                                                     double half_span) const {
  if (buf_.empty()) return std::nullopt;
  const double begin = std::min(t_x, t - half_span);
  const double end = std::max(t_x, t + half_span);
  if (buf_.front().timestamp > begin || end - buf_.back().timestamp > kMaxHold + half_span)
    return std::nullopt;
  const auto first = std::prev(std::ranges::upper_bound(buf_, begin, {}, &ImuData::timestamp));
  for (auto it = std::next(first); it != buf_.end() && std::prev(it)->timestamp < end; ++it) {
    if (it->timestamp - std::prev(it)->timestamp > kMaxGap) return std::nullopt;
  }

  // Rate and acceleration at time s, from the corrected reading interpolated to s
  const Eigen::Matrix3d Tg = Eigen::Matrix3d::Identity() + ImuPropagator::gyroMatrix(x.s_g, x.m_g);
  const Eigen::Matrix3d Ta = Eigen::Matrix3d::Identity() + ImuPropagator::accelMatrix(x.d_a);
  const Eigen::Vector3d g(0.0, 0.0, -gravity_);
  struct Reading {
    Eigen::Vector3d omega;
    Eigen::Vector3d accel;
  };
  const auto reading = [&](double s) -> Reading {
    const auto next = std::ranges::upper_bound(buf_, s, {}, &ImuData::timestamp);
    const ImuData m = next == buf_.end() ? buf_.back() : lerp(*std::prev(next), *next, s);
    const double dT = m.temperature - temp_ref_;
    const Eigen::Vector3d drift =
        std::isfinite(dT) ? Eigen::Vector3d(dT * x.k_a) : Eigen::Vector3d::Zero();
    return {.omega = Tg * (m.gyro - x.b_g), .accel = Ta * (m.accel - x.b_a - drift)};
  };
  // One step of any sign between two times without a reading in between
  struct State {
    double t;
    Sophus::SE3d T_wb;
    Eigen::Vector3d v;
  };
  const auto step = [&](State& s, double to) {
    const double dt = to - s.t;
    if (dt == 0.0) return;
    const Reading r0 = reading(s.t);
    const Reading r1 = reading(to);
    const Sophus::SO3d R1 = s.T_wb.so3() * Sophus::SO3d::exp(0.5 * dt * (r0.omega + r1.omega));
    const Eigen::Vector3d a0 = (s.T_wb.so3() * r0.accel) + g;
    const Eigen::Vector3d a1 = (R1 * r1.accel) + g;
    s.T_wb =
        Sophus::SE3d(R1, s.T_wb.translation() + (dt * s.v) + ((dt * dt / 6.0) * ((2.0 * a0) + a1)));
    s.v += 0.5 * dt * (a0 + a1);
    s.t = to;
  };
  // From s.t to `to` over the readings in between, with a sample at each
  const auto run = [&](State s, double to, const auto& sample) {
    if (to >= s.t) {
      for (auto it = std::ranges::upper_bound(buf_, s.t, {}, &ImuData::timestamp);
           it != buf_.end() && it->timestamp < to; ++it) {
        step(s, it->timestamp);
        sample(s);
      }
    } else {
      const auto end = std::ranges::lower_bound(buf_, s.t, {}, &ImuData::timestamp);
      for (auto it = std::make_reverse_iterator(end); it != buf_.rend() && it->timestamp > to;
           ++it) {
        step(s, it->timestamp);
        sample(s);
      }
    }
    step(s, to);
    sample(s);
    return s;
  };

  const State middle = run({.t = t_x, .T_wb = x.T_wb, .v = x.v}, t, [](const State&) {});
  const Sophus::SE3d T_bw = middle.T_wb.inverse();
  std::vector<RowMotion::Sample> samples = {{.tau = 0.0, .pose = Sophus::SE3d()}};
  const auto add = [&](const State& s) {
    samples.push_back({.tau = s.t - t, .pose = T_bw * s.T_wb});
  };
  run(middle, t - half_span, add);
  run(middle, t + half_span, add);
  return RowMotion(std::move(samples));
}

void MotionPriorSource::onUpdate(double stamp, double exposure_time, const Sophus::SE3d& T_wb) {
  filter_time_ = exposure_time;
  updated_stamp_ = stamp;
  updated_T_wb_ = T_wb;
}

std::optional<MotionPriorSource::Prior> MotionPriorSource::prior(double stamp, const ImuState& x,
                                                                 double td,
                                                                 const Sophus::SE3d& T_ci,
                                                                 double half_span) const {
  EASY_BLOCK("Predict camera motion", profiler::colors::Amber);
  if (tracked_stamp_ < 0.0 || filter_time_ < 0.0 || stamp <= tracked_stamp_) return std::nullopt;
  const double te0 = tracked_stamp_ + td;
  const double te1 = stamp + td;
  ImuState y = x;
  double t = filter_time_;
  Sophus::SE3d T_wb0;
  if (updated_stamp_ == tracked_stamp_ && filter_time_ >= te0) {
    // The filter has updated with the previous frame: its pose there, and the current state
    // (at or after te0) for the rest
    T_wb0 = updated_T_wb_;
  } else if (filter_time_ <= te0 && predictor_.predict(y, filter_time_, te0)) {
    T_wb0 = y.T_wb;  // the filter has not reached the previous frame yet
    t = te0;
  } else {
    return std::nullopt;  // e.g. the previous frame was dropped after the filter passed it
  }
  if (!predictor_.predict(y, t, te1)) return std::nullopt;
  Prior out{
      .T_c1_c0 = cameraMotion(T_wb0, y.T_wb, T_ci), .dt = te1 - te0, .rows0 = {}, .rows1 = {}};
  if (half_span > 0.0) {
    const auto rows0 = predictor_.rowMotion(x, filter_time_, te0, half_span);
    const auto rows1 = predictor_.rowMotion(y, te1, te1, half_span);
    if (rows0 && rows1) {
      out.rows0 = rows0->of(T_ci);
      out.rows1 = rows1->of(T_ci);
    }
  }
  return out;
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

double edgeScale(const Eigen::Vector3d& b0, const Eigen::Vector3d& b1, double c_min) {
  const double c = std::max(std::min(b0.z() / b0.norm(), b1.z() / b1.norm()), c_min);
  return 1.0 / (c * c);
}

}  // namespace ekf_vio
