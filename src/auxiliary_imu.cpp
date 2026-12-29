// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/auxiliary_imu.hpp"

#include <algorithm>

namespace ekf_vio {

AuxiliaryResidual auxiliaryResidual(const AuxiliaryEnd& i, const AuxiliaryEnd& j,
                                    const AuxiliaryImuState& aux, const AuxiliaryInterval& interval,
                                    const Eigen::Vector3d& gravity) {
  using L = AuxiliaryLayout;
  const auto hat = [](const Eigen::Vector3d& v) { return Sophus::SO3d::hat(v); };
  const ImuPreintegration& d = interval.delta;
  const double T = d.dt;
  const Eigen::Vector3d l = aux.T_base_aux.translation();
  const Eigen::Matrix3d Rxt = aux.T_base_aux.rotationMatrix().transpose();
  const Eigen::Vector3d li = i.omega.cross(l);  // velocity of the lever arm, body frame
  const Eigen::Vector3d lj = j.omega.cross(l);
  // R_iᵀ times the differences of position and velocity of the auxiliary IMU, without the parts of
  // end i that do not turn with R_i
  const auto dp = [&](const ImuState& a, const ImuState& b) -> Eigen::Vector3d {
    return a.T_wb.so3().inverse() * (b.T_wb.translation() + (b.T_wb.so3() * l) -
                                     a.T_wb.translation() - (T * a.v) - (0.5 * T * T * gravity));
  };
  const auto dv = [&](const ImuState& a, const ImuState& b) -> Eigen::Vector3d {
    return a.T_wb.so3().inverse() * (b.v + (b.T_wb.so3() * lj) - a.v - (T * gravity));
  };

  AuxiliaryResidual out;
  // Innovation at the current estimates
  const Sophus::SO3d R_ij = i.value.T_wb.so3().inverse() * j.value.T_wb.so3();
  const Sophus::SO3d Rx = aux.T_base_aux.so3();
  const Eigen::Vector3d up = Rxt * (dp(i.value, j.value) - l - (T * li));
  const Eigen::Vector3d uv = Rxt * (dv(i.value, j.value) - li);
  const Sophus::SO3d dR = Rx.inverse() * R_ij * Rx;
  out.r << d.dp - up, d.dv - uv, (dR.inverse() * d.dR).log();

  // Jacobians of the prediction; those on p, v, θ at the first estimates
  const Eigen::Matrix3d A = Rxt * i.first.T_wb.rotationMatrix().transpose();
  const Eigen::Matrix3d Rij = (i.first.T_wb.so3().inverse() * j.first.T_wb.so3()).matrix();
  out.H_i.setZero();
  out.H_i.block<3, 3>(0, 0) = -A;
  out.H_i.block<3, 3>(0, 3) = -T * A;
  out.H_i.block<3, 3>(0, 6) = Rxt * hat(dp(i.first, j.first));
  out.H_i.block<3, 3>(3, 3) = -A;
  out.H_i.block<3, 3>(3, 6) = Rxt * hat(dv(i.first, j.first));
  out.H_i.block<3, 3>(6, 6) = -Rxt * Rij.transpose();
  out.H_j.setZero();
  out.H_j.block<3, 3>(0, 0) = A;
  out.H_j.block<3, 3>(0, 6) = -Rxt * Rij * hat(l);
  out.H_j.block<3, 3>(3, 3) = A;
  out.H_j.block<3, 3>(3, 6) = -Rxt * Rij * hat(lj);
  out.H_j.block<3, 3>(6, 6) = Rxt;
  out.H_wi.setZero();
  out.H_wi.middleRows<3>(0) = T * Rxt * hat(l);
  out.H_wi.middleRows<3>(3) = Rxt * hat(l);
  out.H_wj.setZero();
  out.H_wj.middleRows<3>(3) = -Rxt * Rij * hat(l);

  // Rates for the lever arm columns.  In Δp they appear as R_ij − I − T [ω_i]×, a difference that
  // is of the order of the change of the rate, so ω_i has to agree with R_ij to that order:
  //   T ω_i = Log(R_ij) − ½ T (ω_j − ω_i)   for a constant angular acceleration
  const Eigen::Vector3d change = j.omega_past - i.omega_past;
  const Eigen::Vector3d w_i = (Sophus::SO3d::fitToSO3(Rij).log() / T) - (0.5 * change);
  const Eigen::Vector3d w_j = w_i + change;

  // The states of the auxiliary IMU: extrinsics in the prediction, the rest in the measurement,
  // which moves to the other side with a minus sign
  out.H_aux.setZero();
  out.H_aux.block<9, 6>(0, L::kGyroBias) = -d.J;
  out.H_aux.block<9, 3>(0, L::kGyroScale) = -d.J_s;
  out.H_aux.block<3, 3>(0, L::kTheta) = hat(up);
  out.H_aux.block<3, 3>(3, L::kTheta) = hat(uv);
  out.H_aux.block<3, 3>(6, L::kTheta) = Eigen::Matrix3d::Identity() - dR.inverse().matrix();
  out.H_aux.block<3, 3>(0, L::kP) = Rxt * (Rij - Eigen::Matrix3d::Identity() - (T * hat(w_i)));
  out.H_aux.block<3, 3>(3, L::kP) = Rxt * ((Rij * hat(w_j)) - hat(w_i));
  out.H_aux.col(L::kTimeOffset) = -interval.d_time_offset;
  return out;
}

void AuxiliaryImuBuffer::add(const ImuData& imu) {
  if (readings_.empty() || imu.timestamp > readings_.back().timestamp) readings_.push_back(imu);
}

std::optional<AuxiliaryInterval> AuxiliaryImuBuffer::between(double t0, double t1,
                                                             const AuxiliaryImuState& state) const {
  ImuState bias;
  bias.b_g = state.b_g;
  bias.b_a = state.b_a;
  bias.s_g = state.s_g;
  ImuPreintegrator preintegrator(noise_, bias);
  // stamp + t_a = base time
  const auto shifted = [&](double shift) {
    return preintegrator.between(readings_, t0 - state.time_offset + shift,
                                 t1 - state.time_offset + shift);
  };
  const auto delta = shifted(0.0);
  const auto before = shifted(-kShift);
  const auto after = shifted(kShift);
  if (!delta || !before || !after) return std::nullopt;
  AuxiliaryInterval out{.delta = *delta};
  // A larger t_a reads the stamps earlier
  out.d_time_offset << before->dp - after->dp, before->dv - after->dv,
      (delta->dR.inverse() * before->dR).log() - (delta->dR.inverse() * after->dR).log();
  out.d_time_offset /= 2.0 * kShift;
  return out;
}

void AuxiliaryImuBuffer::dropBefore(double t0, const AuxiliaryImuState& state) {
  // Keep a margin for a later change of the time offset, and one reading before it
  constexpr double kMargin = 0.05;
  const auto keep = std::ranges::lower_bound(readings_, t0 - state.time_offset - kMargin, {},
                                             &ImuData::timestamp);
  if (keep - readings_.begin() > 1) readings_.erase(readings_.begin(), keep - 1);
}

}  // namespace ekf_vio
