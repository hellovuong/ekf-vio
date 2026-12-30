// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/schmidt_msckf.hpp"

#include "ekf_vio/logging.hpp"
#include "ekf_vio/profiler.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace ekf_vio {

namespace {
constexpr Eigen::Index kImuDim = ERR_DIM;
constexpr Eigen::Index kCloneDim = 6;
// Readings left out of SchmidtMsckf::pastRate: one interpolated to the time of a frame has the
// noise of the reading before it too
constexpr int kNewestReadings = 2;
constexpr Eigen::Index kLandmarkDim = 3;
constexpr double kMinDepth = 0.1;  // [m] for the parallax of a point

// M without the rows [pos, pos + size)
Eigen::MatrixXd withoutRows(const Eigen::MatrixXd& M, Eigen::Index pos, Eigen::Index size) {
  Eigen::MatrixXd out(M.rows() - size, M.cols());
  out.topRows(pos) = M.topRows(pos);
  out.bottomRows(M.rows() - pos - size) = M.bottomRows(M.rows() - pos - size);
  return out;
}

// Share of the features of `a` that `b` also sees
template <typename PointMap>
double overlap(const PointMap& a, const PointMap& b) {
  if (a.empty()) return 0.0;
  const auto common =
      std::ranges::count_if(a, [&](const auto& kv) { return b.contains(kv.first); });
  return static_cast<double>(common) / static_cast<double>(a.size());
}
}  // namespace

SchmidtMsckf::SchmidtMsckf(CameraRig rig, const Params& params)
    : rig_(std::move(rig)), layout_(rig_), params_(params), propagator_(params.imu) {
  if (rig_.units.empty()) throw std::invalid_argument("SchmidtMsckf: the rig has no camera");
  for (const StereoRig& unit : rig_.units) {
    if (unit.readout != 0.0 && (unit.has_right || unit.cam0.height() <= 0)) {
      throw std::invalid_argument(
          "SchmidtMsckf: a rolling shutter needs a single camera and the image height");
    }
    half_readout_ = std::max(half_readout_, 0.5 * std::abs(unit.readout));
  }
  // A track of k observations gives 4k − 3 rows (stereo) after the nullspace projection;
  // k = 1 of a left-only feature gives none, so a track needs two observations.
  if (params_.min_track_length < 2) {
    throw std::invalid_argument("SchmidtMsckf: min_track_length must be >= 2, got " +
                                std::to_string(params_.min_track_length));
  }
  if (params_.max_keyframes < 1) {
    throw std::invalid_argument("SchmidtMsckf: max_keyframes must be >= 1, got " +
                                std::to_string(params_.max_keyframes));
  }
  if (!(std::abs(params_.keyframe_min_overlap - 0.5) <= 0.5)) {  // also rejects NaN
    throw std::invalid_argument("SchmidtMsckf: keyframe_min_overlap must be in [0, 1]");
  }
  if (!(params_.keyframe_min_parallax > 0.0) || !(params_.keyframe_max_interval > 0.0)) {
    throw std::invalid_argument(
        "SchmidtMsckf: keyframe_min_parallax and keyframe_max_interval must be > 0");
  }
  if (params_.max_landmarks < 0) {
    throw std::invalid_argument("SchmidtMsckf: max_landmarks must be >= 0, got " +
                                std::to_string(params_.max_landmarks));
  }
  if (!(params_.sigma_pixel > 0.0)) {
    throw std::invalid_argument("SchmidtMsckf: sigma_pixel must be > 0");
  }
  if (!(params_.gate_rms_px >= 0.0)) {
    throw std::invalid_argument("SchmidtMsckf: gate_rms_px must be >= 0");
  }
  if (!(params_.shift_gate_min_range >= 0.0)) {
    throw std::invalid_argument("SchmidtMsckf: shift_gate_min_range must be >= 0");
  }
  if (!(params_.shift_gate_sigmas > 0.0) || !(params_.shift_gate_noise_px > 0.0)) {
    throw std::invalid_argument(
        "SchmidtMsckf: shift_gate_sigmas and shift_gate_noise_px must be > 0");
  }
  if (params_.min_update_tracks < 0) {
    throw std::invalid_argument("SchmidtMsckf: min_update_tracks must be >= 0, got " +
                                std::to_string(params_.min_update_tracks));
  }
  if (params_.map.max_points < 0) {
    throw std::invalid_argument("SchmidtMsckf: map.max_points must be >= 0");
  }
  if (mapEnabled()) {
    const MapParams& m = params_.map;
    if (params_.max_landmarks > 0) {
      throw std::invalid_argument("SchmidtMsckf: use either max_landmarks or the map");
    }
    if (std::ranges::any_of(rig_.units, &StereoRig::has_right)) {
      throw std::invalid_argument("SchmidtMsckf: the map needs a rig of single cameras");
    }
    if (m.observed_points < 1 || m.max_new_points < 1 || m.max_new_points > m.max_points ||
        m.min_track_length < params_.min_track_length || !(m.min_parallax >= 0.0) ||
        !(m.sigma_pixel > 0.0) || !(m.gate_px > 0.0)) {
      throw std::invalid_argument("SchmidtMsckf: map parameter out of range");
    }
  }
  rig0_ = rig_;
  td_ = params_.calibration.initial_time_offset;
  if (params_.calibration.imu_intrinsics != CalibMode::kFixed) {
    imu_intr_dim_ = IMU_INTRINSICS_DIM;
    imu_intr_active_ = params_.calibration.imu_intrinsics == CalibMode::kEstimate;
    calib_consider_ = !imu_intr_active_;
  }
  aux_start_ = kImuDim + imu_intr_dim_;
  if (!params_.auxiliary_imus.empty()) {
    aux_dim_ = kAuxReferenceDim +
               (AuxiliaryLayout::kDim * static_cast<Eigen::Index>(params_.auxiliary_imus.size()));
  }
  calib_start_ = aux_start_ + aux_dim_;
  fixed_dim_ = calib_start_;
  if (params_.calibration.any()) {
    calib_dim_ = layout_.dim;
    fixed_dim_ = calib_start_ + calib_dim_;
    const auto& c = params_.calibration;
    calib_active_.assign(static_cast<std::size_t>(calib_dim_), false);
    const auto mark = [&](int start, int size, CalibMode mode) {
      if (start < 0) return;  // no right camera
      for (int i = start; i < start + size; ++i)
        calib_active_[i] = mode == CalibMode::kEstimate;
      calib_consider_ = calib_consider_ || mode == CalibMode::kConsider;
    };
    mark(layout_.td, 1, c.time_offset);
    for (const auto& u : layout_.units) {
      mark(u.theta_ci, 3, c.imu_extrinsics);
      mark(u.p_ci, 3, c.imu_extrinsics);
      mark(u.theta_s, 3, c.stereo_extrinsics);
      mark(u.p_s, 3, c.stereo_extrinsics);
      for (const int xi : {u.xi0, u.xi1}) {
        if (xi < 0) continue;
        mark(xi, 4, c.intrinsics);
        mark(xi + 4, 4, c.distortion);
      }
    }
  }
  P_ = Eigen::MatrixXd::Identity(fixed_dim_, fixed_dim_) * 1e-6;
}

void SchmidtMsckf::initialize(const ImuState& x0, const ImuMat& P0) {
  imu_ = {.value = x0, .first = x0};
  imu_lin_ = ImuPropagator::LinPoint::of(x0);
  rig_ = rig0_;
  td_ = params_.calibration.initial_time_offset;
  omega_.setZero();
  omega_hist_.clear();
  omega_sum_.setZero();
  omega_span_ = 0.0;
  pending_.resize(kImuDim, 0);
  P_ = Eigen::MatrixXd::Zero(fixed_dim_, fixed_dim_);
  P_.topLeftCorner<kImuDim, kImuDim>() = P0;
  if (imu_intr_dim_ > 0) {
    // The exported data are already calibrated: the entries are residuals, priors small
    const auto& c = params_.calibration;
    Eigen::Matrix<double, IMU_INTRINSICS_DIM, 1> sd;
    sd.head<6>().setConstant(c.sigma_gyro_misalign);
    sd.segment<6>(6) << c.sigma_accel_scale, c.sigma_accel_misalign, c.sigma_accel_scale,
        c.sigma_accel_misalign, c.sigma_accel_misalign, c.sigma_accel_scale;
    sd.tail<3>().setConstant(c.sigma_accel_temp);
    P_.block<IMU_INTRINSICS_DIM, IMU_INTRINSICS_DIM>(kImuIntrinsicsStart, kImuIntrinsicsStart) =
        sd.cwiseAbs2().asDiagonal();
  }
  if (calib_dim_ > 0) {
    // Prior of the calibration states; fixed blocks keep zero variance.
    const auto& c = params_.calibration;
    Eigen::VectorXd sd = Eigen::VectorXd::Zero(calib_dim_);
    const auto set = [&](int start, int size, CalibMode mode, double sigma) {
      if (start >= 0 && mode != CalibMode::kFixed) sd.segment(start, size).setConstant(sigma);
    };
    set(layout_.td, 1, c.time_offset, c.sigma_time_offset);
    for (int i = 0; i < rig_.size(); ++i) {
      const auto& u = layout_.units[static_cast<std::size_t>(i)];
      set(u.theta_ci, 3, c.imu_extrinsics, c.sigma_theta_ci);
      set(u.p_ci, 3, c.imu_extrinsics, c.sigma_p_ci);
      set(u.theta_s, 3, c.stereo_extrinsics, c.sigma_theta_s);
      set(u.p_s, 3, c.stereo_extrinsics, c.sigma_p_s);
      for (const auto& [xi, cam] :
           {std::pair{u.xi0, &rig_.unit(i).cam0}, {u.xi1, &rig_.unit(i).cam1}}) {
        if (xi < 0) continue;
        set(xi, 1, c.intrinsics, c.sigma_focal_rel * cam->intrinsics()(0));
        set(xi + 1, 1, c.intrinsics, c.sigma_focal_rel * cam->intrinsics()(1));
        set(xi + 2, 2, c.intrinsics, c.sigma_center);
        set(xi + 4, 4, c.distortion, c.sigma_distortion);
      }
    }
    P_.block(calib_start_, calib_start_, calib_dim_, calib_dim_) = sd.cwiseAbs2().asDiagonal();
  }
  clones_.clear();
  tracks_.clear();
  landmarks_.clear();
  landmark_of_feature_.clear();
  propagator_.reset();
  time_ = 0.0;
  last_gyro_.setZero();
  sample_dt_ = last_dt_ = 0.0;
  rms_checked_ = rms_over_ = rms_gate_time_ = 0.0;
  rms_gate_open_ = false;
  auxiliary_.clear();
  auxiliary_stats_.assign(params_.auxiliary_imus.size(), {});
  for (std::size_t k = 0; k < params_.auxiliary_imus.size(); ++k) {
    using L = AuxiliaryLayout;
    const AuxiliaryImuParams& a = params_.auxiliary_imus[k];
    auxiliary_.push_back({.T_base_aux = a.T_base_aux, .time_offset = a.time_offset});
    Eigen::Matrix<double, L::kDim, 1> sd;
    sd.segment<3>(L::kGyroBias).setConstant(a.sigma_gyro_bias);
    sd.segment<3>(L::kAccelBias).setConstant(a.sigma_accel_bias);
    sd.segment<3>(L::kGyroScale).setConstant(a.sigma_gyro_scale);
    sd.segment<3>(L::kTheta).setConstant(a.sigma_theta);
    sd.segment<3>(L::kP).setConstant(a.sigma_p);
    sd(L::kTimeOffset) = a.sigma_time_offset;
    const Eigen::Index c = auxiliaryCol(static_cast<int>(k));
    P_.block<L::kDim, L::kDim>(c, c) = sd.cwiseAbs2().asDiagonal();
  }
  if (aux_dim_ > 0) startAuxiliaryInterval();
}

Eigen::MatrixXd SchmidtMsckf::auxiliaryCovariance(int k) const {
  if (k < 0 || k >= numAuxiliary())
    throw std::out_of_range("auxiliaryCovariance: no auxiliary IMU " + std::to_string(k));
  return P_.block<AuxiliaryLayout::kDim, AuxiliaryLayout::kDim>(auxiliaryCol(k), auxiliaryCol(k));
}

Eigen::Vector3d SchmidtMsckf::pastRate() const {
  if (std::cmp_less_equal(omega_hist_.size(), kNewestReadings)) return omega_;
  Eigen::Vector3d sum = Eigen::Vector3d::Zero();
  double span = 0.0;
  for (auto it = omega_hist_.begin(); it != omega_hist_.end() - kNewestReadings; ++it) {
    sum += it->first * it->second;
    span += it->first;
  }
  return sum / span;
}

// The start of the next interval is the current IMU state: its p, v, θ rows and columns replace
// those of the old start, whose information is used up.
void SchmidtMsckf::startAuxiliaryInterval() {
  LinearizationView before;
  if (recorder_) before = linearizationView();
  P_.middleRows<kAuxReferenceDim>(aux_start_) = P_.topRows<kAuxReferenceDim>().eval();
  P_.middleCols<kAuxReferenceDim>(aux_start_) = P_.leftCols<kAuxReferenceDim>().eval();
  aux_reference_ = imu_;
  aux_reference_gyro_ = last_gyro_;
  aux_reference_past_rate_ = pastRate();
  aux_reference_time_ = time_;
  aux_reference_valid_ = std::cmp_greater(omega_hist_.size(), kNewestReadings);
  if (recorder_) {
    Eigen::MatrixXd A = Eigen::MatrixXd::Identity(dim(), dim());
    A.middleRows<kAuxReferenceDim>(aux_start_).setZero();
    A.block<kAuxReferenceDim, kAuxReferenceDim>(aux_start_, 0).setIdentity();
    record(LinearizationStep::Kind::kAugment, StateBlock::kAuxiliary, std::move(A),
           std::move(before));
  }
}

void SchmidtMsckf::updateAuxiliary(std::span<const std::optional<AuxiliaryInterval>> intervals) {
  if (std::cmp_not_equal(intervals.size(), numAuxiliary()))
    throw std::invalid_argument("updateAuxiliary: one entry per auxiliary IMU needed");
  if (aux_dim_ == 0) return;
  propagateCrossCovariance();
  using L = AuxiliaryLayout;
  const double span = time_ - aux_reference_time_;
  for (int k = 0; k < numAuxiliary(); ++k) {
    auto& stats = auxiliary_stats_[static_cast<std::size_t>(k)];
    const auto& interval = intervals[static_cast<std::size_t>(k)];
    // The filter does not integrate a long gap of the base IMU: its interval is then shorter
    if (!interval || !aux_reference_valid_ || std::abs(interval->delta.dt - span) > 1e-6) {
      ++stats.missing;
      continue;
    }
    // The base rates at both ends: the readings with the current bias and scale
    const ImuState& x = imu_.value;
    const Eigen::Matrix3d Tg =
        Eigen::Matrix3d::Identity() + ImuPropagator::gyroMatrix(x.s_g, x.m_g);
    const auto end = [&](const Estimate<ImuState>& e, const Eigen::Vector3d& gyro,
                         const Eigen::Vector3d& past_rate) {
      return AuxiliaryEnd{.value = e.value,
                          .first = e.first,
                          .omega = Tg * (gyro - x.b_g),
                          .omega_past = past_rate};
    };
    const AuxiliaryResidual res =
        auxiliaryResidual(end(aux_reference_, aux_reference_gyro_, aux_reference_past_rate_),
                          end(imu_, last_gyro_, pastRate()),
                          auxiliary_[static_cast<std::size_t>(k)], *interval, propagator_.g());

    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(9, calib_start_);
    H.leftCols<9>() = res.H_j;
    H.middleCols<9>(aux_start_) = res.H_i;
    H.middleCols<3>(9) = -(res.H_wi + res.H_wj) * Tg;  // δω = −(I + D_g) δb_g + diag(u) δs_g
    H.middleCols<3>(15) = (res.H_wi * Eigen::Matrix3d((aux_reference_gyro_ - x.b_g).asDiagonal())) +
                          (res.H_wj * Eigen::Matrix3d((last_gyro_ - x.b_g).asDiagonal()));
    H.middleCols<L::kDim>(auxiliaryCol(k)) = res.H_aux;

    // Noise of the readings of this IMU, and of the two base readings in ω_i and ω_j
    Eigen::Matrix<double, 9, 9> R = interval->delta.cov;
    const double var_rate =
        params_.imu.sigma_gyro * params_.imu.sigma_gyro / std::max(sample_dt_, 1e-4);
    R += var_rate * (res.H_wi * res.H_wi.transpose() + res.H_wj * res.H_wj.transpose());
    const Eigen::MatrixXd PHt = P_.leftCols(calib_start_) * H.transpose();
    Eigen::MatrixXd S = (H * PHt.topRows(calib_start_)) + R;
    S = 0.5 * (S + S.transpose()).eval();
    const double gamma = res.r.dot(S.ldlt().solve(res.r));
    if (!(gamma < msckf::chi2Quantile95(9))) {
      ++stats.rejected;
      continue;
    }
    if (recorder_) {
      Eigen::MatrixXd H_full = Eigen::MatrixXd::Zero(9, dim());
      H_full.leftCols(calib_start_) = H;
      record(LinearizationStep::Kind::kUpdate, StateBlock::kAuxiliary, std::move(H_full),
             linearizationView());
    }
    if (!correct(PHt, S, res.r)) continue;
    ++stats.accepted;
    stats.nis_sum += gamma;
  }
  // Random walks of the auxiliary IMUs over the interval
  for (int k = 0; k < numAuxiliary(); ++k) {
    const auto& n = params_.auxiliary_imus[static_cast<std::size_t>(k)].noise;
    const auto grow = [&](int state, double sigma) {
      P_.diagonal().segment<3>(auxiliaryCol(k) + state).array() += sigma * sigma * span;
    };
    grow(L::kGyroBias, n.sigma_gyro_bias);
    grow(L::kAccelBias, n.sigma_accel_bias);
    grow(L::kGyroScale, n.sigma_gyro_scale);
  }
  startAuxiliaryInterval();
}

int SchmidtMsckf::numKeyframes() const {
  return static_cast<int>(std::ranges::count_if(clones_, &Clone::keyframe));
}

Eigen::Index SchmidtMsckf::numActive() const {
  return fixed_dim_ + (kCloneDim * static_cast<Eigen::Index>(clones_.size()));
}

Eigen::MatrixXd SchmidtMsckf::calibrationCovariance() const {
  if (calib_dim_ == 0) return Eigen::MatrixXd::Zero(layout_.dim, layout_.dim);
  return P_.block(calib_start_, calib_start_, calib_dim_, calib_dim_);
}

Eigen::VectorXd SchmidtMsckf::calibrationOffset() const {
  Eigen::VectorXd e(layout_.dim);
  e(layout_.td) = td_ - params_.calibration.initial_time_offset;
  for (int i = 0; i < rig_.size(); ++i) {
    const auto& u = layout_.units[static_cast<std::size_t>(i)];
    const StereoRig& now = rig_.unit(i);
    const StereoRig& prior = rig0_.unit(i);
    e.segment<3>(u.theta_ci) = (prior.T_c0_i.so3().inverse() * now.T_c0_i.so3()).log();
    e.segment<3>(u.p_ci) = now.T_c0_i.translation() - prior.T_c0_i.translation();
    e.segment<8>(u.xi0) = now.cam0.intrinsics() - prior.cam0.intrinsics();
    if (!now.has_right) continue;
    e.segment<3>(u.theta_s) = (prior.T_c1_c0.so3().inverse() * now.T_c1_c0.so3()).log();
    e.segment<3>(u.p_s) = now.T_c1_c0.translation() - prior.T_c1_c0.translation();
    e.segment<8>(u.xi1) = now.cam1.intrinsics() - prior.cam1.intrinsics();
  }
  return e;
}

// Rotations on the right (R ← R Exp(δθ)), the rest additive; see msckf::linearizeRig.
void SchmidtMsckf::applyCalibrationCorrection(const Eigen::VectorXd& dc) {
  td_ += dc(layout_.td);
  for (std::size_t i = 0; i < rig_.units.size(); ++i) {
    const auto& u = layout_.units[i];
    StereoRig& r = rig_.units[i];
    r.T_c0_i.so3() = r.T_c0_i.so3() * Sophus::SO3d::exp(dc.segment<3>(u.theta_ci));
    r.T_c0_i.translation() += dc.segment<3>(u.p_ci);
    r.cam0.setIntrinsics(r.cam0.intrinsics() + dc.segment<8>(u.xi0));
    if (!r.has_right) continue;
    r.T_c1_c0.so3() = r.T_c1_c0.so3() * Sophus::SO3d::exp(dc.segment<3>(u.theta_s));
    r.T_c1_c0.translation() += dc.segment<3>(u.p_s);
    r.cam1.setIntrinsics(r.cam1.intrinsics() + dc.segment<8>(u.xi1));
  }
}

Eigen::Index SchmidtMsckf::landmarkCol(int j) const {
  return numActive() + (kLandmarkDim * j);
}

// Predict: IMU block and its cross-covariance with clones and landmarks,
// which are static.
void SchmidtMsckf::predict(const ImuData& imu, double dt) {
  EASY_FUNCTION(profiler::colors::Amber);
  LinearizationView before;
  if (recorder_) before = linearizationView();
  ImuPropagator::Transition tr = propagator_.propagate(imu_.value, imu, dt, imu_lin_);
  ImuPropagator::applyFirstEstimates(tr.Phi, imu_.first, imu_.value, dt, propagator_.g());
  imu_.first = imu_.value;
  if (recorder_) {
    Eigen::MatrixXd Phi = Eigen::MatrixXd::Identity(dim(), dim());
    Phi.topLeftCorner<kImuDim, kImuDim>() = tr.Phi;
    if (imu_intr_dim_ > 0) {
      Phi.block<kImuDim, IMU_INTRINSICS_DIM>(0, kImuIntrinsicsStart) = tr.Gamma;
    }
    record(LinearizationStep::Kind::kPredict, StateBlock::kImu, std::move(Phi), std::move(before));
  }
  // Body rate for the time-offset column of the next clone (see augmentClone): the mean of the
  // corrected gyro over the last kOmegaWindow seconds.  A single sample carries the full gyro
  // white noise (σ_g/√Δt, 2.4e-3 rad/s at 200 Hz), and a Jacobian coefficient that is pure noise
  // gives the offset information it does not have: with no rotation at all the offset variance
  // fell by 30 % in 20 s (CalibrationTest.ConstantVelocityLeavesTimeOffsetUnobserved).  The
  // mean over N samples has 1/N of that noise variance, for a lag of half the window.
  {
    const Eigen::Vector3d w =
        (Eigen::Matrix3d::Identity() + ImuPropagator::gyroMatrix(imu_.value.s_g, imu_.value.m_g)) *
        (imu.gyro - imu_.value.b_g);
    omega_hist_.emplace_back(dt, w);
    omega_sum_ += dt * w;
    omega_span_ += dt;
    while (omega_hist_.size() > 1 && omega_span_ - omega_hist_.front().first >= kOmegaWindow) {
      omega_sum_ -= omega_hist_.front().first * omega_hist_.front().second;
      omega_span_ -= omega_hist_.front().first;
      omega_hist_.pop_front();
    }
    omega_ = omega_sum_ / omega_span_;
  }
  time_ += dt;
  last_gyro_ = imu.gyro;
  sample_dt_ = std::max(dt, last_dt_);
  last_dt_ = dt;

  // The intrinsics K are constant, so the transition of [x_I; K] is [[Φ, Γ], [0, I]] and only the
  // IMU rows change:  P_I· ← Φ P_I· + Γ P_K·,  then P_II ← (that) [Φ Γ]ᵀ + Q_d.  Of P_I· the
  // columns of I and K are needed for the next reading.  The others wait: over several readings
  // their transitions multiply to one, so a frame costs one product with them instead of dozens.
  const Eigen::Index aug = kImuDim + imu_intr_dim_;
  ImuTransition A(kImuDim, aug);
  A.leftCols<kImuDim>() = tr.Phi;
  if (imu_intr_dim_ > 0) A.rightCols<IMU_INTRINSICS_DIM>() = tr.Gamma;
  const ImuTransition T = A * P_.topLeftCorner(aug, aug);
  const ImuMat P_II = T * A.transpose() + tr.Q_d;
  P_.topLeftCorner(kImuDim, aug) = T;
  P_.topLeftCorner(aug, kImuDim) = T.transpose();
  P_.topLeftCorner<kImuDim, kImuDim>() = 0.5 * (P_II + P_II.transpose());
  if (pending_.cols() == 0) {
    pending_ = A;
  } else {
    pending_ = (tr.Phi * pending_).eval();
    if (imu_intr_dim_ > 0) pending_.rightCols<IMU_INTRINSICS_DIM>() += tr.Gamma;
  }
}

void SchmidtMsckf::propagateCrossCovariance() const {
  if (pending_.cols() == 0) return;
  EASY_FUNCTION(profiler::colors::Amber);
  const Eigen::Index aug = pending_.cols();
  if (const Eigen::Index rest = dim() - aug; rest > 0) {
    // The rows of I are still those before the first of the readings, and those of K are constant
    const Eigen::MatrixXd P_IX = pending_ * P_.topRightCorner(aug, rest);
    P_.topRightCorner(kImuDim, rest) = P_IX;
    P_.bottomLeftCorner(rest, kImuDim) = P_IX.transpose();
  }
  pending_.resize(kImuDim, 0);
}

// Covariance block insertion / removal.  Marginalising a Gaussian is
// deleting its rows and columns.
void SchmidtMsckf::insertBlock(Eigen::Index pos, const Eigen::MatrixXd& C,
                               const Eigen::MatrixXd& D) {
  const Eigen::Index n = dim();
  const Eigen::Index s = D.rows();
  const Eigen::Index tail = n - pos;
  Eigen::MatrixXd P_new(n + s, n + s);
  P_new.topLeftCorner(pos, pos) = P_.topLeftCorner(pos, pos);
  P_new.topRightCorner(pos, tail) = P_.topRightCorner(pos, tail);
  P_new.bottomLeftCorner(tail, pos) = P_.bottomLeftCorner(tail, pos);
  P_new.bottomRightCorner(tail, tail) = P_.bottomRightCorner(tail, tail);
  // New rows/columns
  P_new.block(pos, 0, s, pos) = C.leftCols(pos);
  P_new.block(pos, pos + s, s, tail) = C.rightCols(tail);
  P_new.block(0, pos, pos, s) = C.leftCols(pos).transpose();
  P_new.block(pos + s, pos, tail, s) = C.rightCols(tail).transpose();
  P_new.block(pos, pos, s, s) = 0.5 * (D + D.transpose());
  P_ = std::move(P_new);
}

void SchmidtMsckf::removeBlock(Eigen::Index pos, Eigen::Index size) {
  const Eigen::Index n = dim();
  const Eigen::Index tail = n - pos - size;
  Eigen::MatrixXd P_new(n - size, n - size);
  P_new.topLeftCorner(pos, pos) = P_.topLeftCorner(pos, pos);
  P_new.topRightCorner(pos, tail) = P_.topRightCorner(pos, tail);
  P_new.bottomLeftCorner(tail, pos) = P_.bottomLeftCorner(tail, pos);
  P_new.bottomRightCorner(tail, tail) = P_.bottomRightCorner(tail, tail);
  P_ = std::move(P_new);
}

void SchmidtMsckf::removeLandmark(int j) {
  EASY_FUNCTION(profiler::colors::Green);
  LinearizationView before;
  if (recorder_) before = linearizationView();
  const Eigen::Index n = dim();
  const Eigen::Index pos = landmarkCol(j);
  removeBlock(pos, kLandmarkDim);
  landmark_of_feature_.erase(landmarks_[j].feature_id);
  landmarks_.erase(landmarks_.begin() + j);
  for (auto& [id, k] : landmark_of_feature_) {
    if (k > j) --k;
  }
  ++stats_.landmarks_removed;
  if (recorder_) {
    Eigen::MatrixXd M = withoutRows(Eigen::MatrixXd::Identity(n, n), pos, kLandmarkDim);
    record(LinearizationStep::Kind::kRemove, StateBlock::kLandmark, std::move(M),
           std::move(before));
  }
}

namespace {

// Pose columns of a measurement: from the error of the row pose T_row = T Δ to that of the clone.
// With Δ = (ΔR, Δp) constant and right perturbations,
//   δp_row = δp − R [Δp]× δθ,   δθ_row = ΔRᵀ δθ.
// The global translation and yaw of the clone move T_row the same way, so H N = 0 holds as before.
void rowToClone(const Sophus::SE3d& T_first, const Sophus::SE3d& motion, Eigen::MatrixXd& H_pose) {
  H_pose.rightCols<3>() =
      (H_pose.rightCols<3>() * motion.rotationMatrix().transpose() -
       H_pose.leftCols<3>() * T_first.rotationMatrix() * Sophus::SO3d::hat(motion.translation()))
          .eval();
}

}  // namespace

SchmidtMsckf::RowPose SchmidtMsckf::rowPose(const Clone& clone, int unit, double v) const {
  const double tau = rig_.unit(unit).rowTime(v);
  if (tau == 0.0) return {.value = clone.pose.value, .first = clone.pose.first, .motion = {}};
  const Sophus::SE3d motion = clone.rows.at(tau);
  return {.value = clone.pose.value * motion,
          .first = clone.pose.first * motion,
          .shifted = true,
          .motion = motion};
}

RowMotion SchmidtMsckf::constantMotion() const {
  // Rate at the clone: the newest samples only, as a lag of kOmegaWindow / 2 would be a larger
  // error here than the gyro noise
  Eigen::Vector3d omega = Eigen::Vector3d::Zero();
  double span = 0.0;
  for (auto it = omega_hist_.rbegin(); it != omega_hist_.rend() && span < kRowRateWindow; ++it) {
    omega += it->first * it->second;
    span += it->first;
  }
  if (span > 0.0) omega /= span;
  const Eigen::Vector3d velocity = imu_.value.T_wb.so3().inverse() * imu_.value.v;
  std::vector<RowMotion::Sample> samples;
  for (const double tau : {-half_readout_, half_readout_}) {
    samples.push_back({.tau = tau, .pose = {Sophus::SO3d::exp(tau * omega), tau * velocity}});
  }
  return RowMotion(std::move(samples));
}

// Stochastic cloning.  The clone equals the current pose, so with the
// selector J (6×n) picking [δp, δθ] out of the IMU block:
//   P ← [[P, P Jᵀ], [J P, J P Jᵀ]]
// The new clone goes after the existing clones, before the landmarks.
void SchmidtMsckf::augmentClone(RowMotion rows) {
  EASY_FUNCTION(profiler::colors::Green);
  const Eigen::Index n = dim();
  const Eigen::Index pos = numActive();  // the new clone's first column
  LinearizationView before;
  if (recorder_) before = linearizationView();
  Eigen::MatrixXd JP(kCloneDim, n);
  JP.topRows<3>() = P_.middleRows<3>(0);     // δp
  JP.bottomRows<3>() = P_.middleRows<3>(6);  // δθ
  Eigen::Matrix<double, kCloneDim, kCloneDim> JPJt;
  if (calib_dim_ > 0) {
    // The image was exposed at t + t_d; the filter is at t + t̂_d.  The clone is the pose at the
    // true exposure time, so its error has a part from the offset error:
    //   δp_c = δp + v̂ δt_d,   δθ_c = δθ + ω̂ δt_d   (ω̂ corrected body rate, right perturbation)
    const Eigen::Index td = calib_start_ + layout_.td;
    const Eigen::RowVectorXd P_td = P_.row(td);
    JP.topRows<3>() += imu_.value.v * P_td;
    JP.bottomRows<3>() += omega_ * P_td;
    JPJt.leftCols<3>() = JP.middleCols<3>(0) + (JP.col(td) * imu_.value.v.transpose());
    JPJt.rightCols<3>() = JP.middleCols<3>(6) + (JP.col(td) * omega_.transpose());
  } else {
    JPJt.leftCols<3>() = JP.middleCols<3>(0);
    JPJt.rightCols<3>() = JP.middleCols<3>(6);
  }
  insertBlock(pos, JP, JPJt);
  if (half_readout_ > 0.0 && rows.empty()) rows = constantMotion();
  clones_.push_back({.id = next_clone_id_++,
                     .pose = {.value = imu_.value.T_wb, .first = imu_.first.T_wb},
                     .time = time_,
                     .keyframe = clones_.empty(),  // the first frame anchors the window
                     .rows = std::move(rows),
                     .points = {}});
  if (recorder_) {
    // δx' = A δx: the identity on the old states, the selector J in the new rows
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n + kCloneDim, n);
    A.topLeftCorner(pos, pos).setIdentity();
    A.bottomRightCorner(n - pos, n - pos).setIdentity();
    A.block<3, 3>(pos, 0).setIdentity();
    A.block<3, 3>(pos + 3, 6).setIdentity();
    if (calib_dim_ > 0) {
      const Eigen::Index td = calib_start_ + layout_.td;
      A.block<3, 1>(pos, td) = imu_.value.v;
      A.block<3, 1>(pos + 3, td) = omega_;
    }
    record(LinearizationStep::Kind::kAugment, StateBlock::kClone, std::move(A), std::move(before));
  }
}

int SchmidtMsckf::cloneIndex(int clone_id) const {
  // Ids increase along the window but have gaps where a clone was marginalised
  const auto it = std::ranges::lower_bound(clones_, clone_id, {}, &Clone::id);
  if (it == clones_.end() || it->id != clone_id) return -1;
  return static_cast<int>(std::distance(clones_.begin(), it));
}

// Keyframe selection.  A frame is judged when it leaves the two newest frames:
//  - overlap: too few features of the last keyframe are still in view;
//  - parallax: the median shift of its points in the image, with the rotation
//    between the two frames taken out.  Rotation moves the points but adds no
//    depth information, so it must not count as a baseline:
//      p' = p + R_abᵀ t_ab,   shift = f ‖π(p') − π(p)‖,
//    for a point p in the last keyframe's camera and T_ab = T_frame⁻¹ T_key.  Each unit has its
//    own camera poses; the median is over the points of all units;
//  - interval: the last keyframe is old.
SchmidtMsckf::KeyframeReason SchmidtMsckf::judgeKeyframe(const Clone& frame,
                                                         const Clone& last_keyframe) const {
  std::vector<Eigen::Vector3d> shifts;  // R_abᵀ t_ab of each unit
  shifts.reserve(rig_.units.size());
  for (const StereoRig& cameras : rig_.units) {
    const Sophus::SE3d T_bc = cameras.T_c0_i.inverse();
    const Sophus::SE3d T_ab =
        (frame.pose.value * T_bc).inverse() * (last_keyframe.pose.value * T_bc);
    shifts.emplace_back(T_ab.so3().inverse() * T_ab.translation());
  }
  std::vector<double> parallax;
  for (const auto& [id, point] : last_keyframe.points) {
    const Eigen::Vector3d& p = point.p_c;
    const Eigen::Vector3d q = p + shifts[static_cast<std::size_t>(point.unit)];
    const double focal = rig_.unit(point.unit).cam0.intrinsics()(0);
    if (!frame.points.contains(id) || p.z() < kMinDepth || q.z() < kMinDepth) continue;
    parallax.push_back(focal * (q.head<2>() / q.z() - p.head<2>() / p.z()).norm());
  }
  double median = 0.0;
  if (!parallax.empty()) {
    const auto mid = parallax.begin() + static_cast<std::ptrdiff_t>(parallax.size() / 2);
    std::ranges::nth_element(parallax, mid);
    median = *mid;
  }
  return {.overlap = overlap(last_keyframe.points, frame.points) < params_.keyframe_min_overlap,
          .parallax = median > params_.keyframe_min_parallax,
          .interval = frame.time - last_keyframe.time > params_.keyframe_max_interval};
}

// The keyframe that shares the smallest part of its features with the current
// frame, the oldest of equals.  The newest keyframe is the reference for the
// next decision and always stays.
int SchmidtMsckf::leastCovisibleKeyframe() const {
  int newest = -1;
  for (const auto& c : clones_) {
    if (c.keyframe) newest = c.id;
  }
  int best_id = -1;
  double best = 2.0;  // above any overlap
  for (const auto& c : clones_) {
    if (!c.keyframe || c.id == newest) continue;
    if (const double v = overlap(c.points, clones_.back().points); v < best) {
      best = v;
      best_id = c.id;
    }
  }
  return best_id;
}

SchmidtMsckf::WindowPlan SchmidtMsckf::planWindow() {
  EASY_FUNCTION(profiler::colors::Green);
  WindowPlan plan;
  const int older = numClones() - kRecentFrames;  // clones that are not among the newest
  if (older >= 1) {
    Clone& frame = clones_[older - 1];
    if (!frame.keyframe) {
      const Clone* last_keyframe = nullptr;
      for (const auto& c : clones_) {
        if (c.keyframe) last_keyframe = &c;
      }
      stats_.keyframe = judgeKeyframe(frame, *last_keyframe);
      frame.keyframe = stats_.keyframe.any();
      if (numKeyframes() > params_.max_keyframes) plan.keyframe = leastCovisibleKeyframe();
    }
  }
  for (int i = 0; i < older; ++i) {
    const Clone& c = clones_[i];
    if (!c.keyframe) plan.regular.push_back(c.id);
  }
  // Two frames of a track are the fewest that a pair residual can use, so
  // an ordinary frame waits for the next one and both leave as a pair.
  if (plan.regular.size() < 2) plan.regular.clear();
  return plan;
}

double SchmidtMsckf::parallax(const Track& track) const {
  std::vector<Eigen::Vector3d> rays;  // in the world
  rays.reserve(track.size());
  for (const auto& o : track) {
    const int k = cloneIndex(o.clone_id);
    const StereoRig& unit = rig_.unit(o.unit);
    Eigen::Vector3d ray;
    if (k < 0 || !unit.cam0.unproject(o.z.head<2>(), ray)) continue;
    rays.emplace_back(rowPose(clones_[k], o.unit, o.z(1)).value.so3() *
                      (unit.T_c0_i.so3().inverse() * ray.normalized()));
  }
  double largest = 0.0;
  for (const auto& r : rays) {
    largest = std::max(largest, std::atan2(r.cross(rays.back()).norm(), r.dot(rays.back())));
  }
  return largest;
}

bool SchmidtMsckf::fitForMap(const Track& track) const {
  constexpr double kMinDistance = 10.0;  // px: closer, it is likely the same point
  const TrackObs& newest = track.back();
  return std::cmp_greater_equal(track.size(), params_.map.min_track_length) &&
         std::ranges::none_of(map_observations_,
                              [&](const MapObservation& o) {
                                return o.unit == newest.unit &&
                                       (o.px - newest.z.head<2>()).norm() < kMinDistance;
                              }) &&
         parallax(track) >= params_.map.min_parallax;
}

void SchmidtMsckf::trimMap(const std::vector<int>& lost) {
  for (const int id : lost) {
    const auto it = landmark_of_feature_.find(id);
    // The tracker may still follow a point that no longer looks like its first patch
    if (it != landmark_of_feature_.end() && landmarks_[it->second].last_seen < time_)
      removeLandmark(it->second);
  }
  while (numLandmarks() > params_.map.max_points - params_.map.max_new_points) {
    const auto oldest = std::ranges::min_element(landmarks_, {}, &Landmark::last_seen);
    if (oldest->last_seen >= time_) break;  // all are in use
    removeLandmark(static_cast<int>(oldest - landmarks_.begin()));
  }
}

// Tracks to use in this frame:
//  - lost tracks, and tracks seen by the keyframe that leaves (its part of the
//    information would be lost with the clone);
//  - live tracks, longest first, as long as there are free landmark slots.
std::pair<std::vector<SchmidtMsckf::TrackTask>, std::vector<int>> SchmidtMsckf::selectTracks(
    const std::unordered_set<int>& seen, const WindowPlan& plan) {
  EASY_FUNCTION(profiler::colors::Green);
  std::vector<TrackTask> tasks;
  std::vector<int> ended;
  std::vector<int> candidates;
  for (const auto& [id, track] : tracks_) {
    const bool live = seen.contains(id);
    const bool long_enough = std::cmp_greater_equal(track.size(), params_.min_track_length);
    const bool leaves = plan.keyframe >= 0 && std::ranges::any_of(track, [&](const TrackObs& o) {
                          return o.clone_id == plan.keyframe;
                        });
    if (live && !leaves) {
      if (long_enough) candidates.push_back(id);
      continue;
    }
    ended.push_back(id);
    if (long_enough) {
      tasks.push_back({.feature_id = id, .live = live});
    } else if (diagnostics_enabled_) {
      diagnostics_.push_back({.feature_id = id,
                              .unit = track.back().unit,
                              .observations = static_cast<int>(track.size()),
                              .outcome = TrackOutcome::kTooShort,
                              .pixel = track.back().z.head<2>()});
    }
  }

  // tracks_ is an unordered_map, so its iteration order depends on the standard
  // library.  Sort, so that the landmark slots and the stacking order do not:
  // longest track first, ties by feature id.
  const auto longest_first = [this](int a, int b) {
    const std::size_t len_a = tracks_.at(a).size();
    const std::size_t len_b = tracks_.at(b).size();
    return len_a != len_b ? len_a > len_b : a < b;
  };
  std::ptrdiff_t room = static_cast<std::ptrdiff_t>(params_.max_landmarks) - numLandmarks() -
                        std::ranges::count_if(tasks, &TrackTask::live);
  if (mapEnabled()) {
    const auto observed = std::ranges::count_if(
        landmarks_, [this](const Landmark& l) { return l.last_seen >= time_; });
    room = std::min<std::ptrdiff_t>(params_.map.max_new_points,
                                    params_.map.observed_points - observed);
    if (room > 0) std::erase_if(candidates, [this](int id) { return !fitForMap(tracks_.at(id)); });
  }
  if (room > 0) {
    std::ranges::sort(candidates, longest_first);
    candidates.resize(std::min(candidates.size(), static_cast<std::size_t>(room)));
    for (const int id : candidates) {
      tasks.push_back({.feature_id = id, .live = true});
      ended.push_back(id);
    }
  }
  // Promotion candidates first, then the lost tracks by id
  std::ranges::sort(tasks, [&](const TrackTask& a, const TrackTask& b) {
    if (a.live != b.live) return a.live;
    return a.live ? longest_first(a.feature_id, b.feature_id) : a.feature_id < b.feature_id;
  });
  return {std::move(tasks), std::move(ended)};
}

// Ordinary frames leave the window without ending the tracks they see.  Their
// measurements of a track form a residual of their own and are then deleted;
// the rest of the track is used later.  The two sets of measurements are
// disjoint and each is projected on its own nullspace, so nothing is counted
// twice.
std::vector<std::pair<int, SchmidtMsckf::Track>> SchmidtMsckf::pairTracks(
    const std::vector<int>& used, const std::vector<int>& regular) const {
  EASY_FUNCTION(profiler::colors::Green);
  std::vector<std::pair<int, Track>> out;
  if (regular.empty()) return out;
  const std::unordered_set<int> skip(used.begin(), used.end());
  for (const auto& [id, track] : tracks_) {
    if (skip.contains(id)) continue;
    Track part;
    std::ranges::copy_if(track, std::back_inserter(part), [&](const TrackObs& o) {
      return std::ranges::find(regular, o.clone_id) != regular.end();
    });
    // Two observations may be below min_track_length.  That is fine: the track is still alive and a
    // missed frame would have ended it, so the tracker followed it through this pair and the two
    // newest frames, at least four in a row.
    if (part.size() >= 2) out.emplace_back(id, std::move(part));
  }
  std::ranges::sort(out, {}, &std::pair<int, Track>::first);
  return out;
}

// The RMS gate takes the state and the calibration as good enough for the residuals to be noise.
// When it rejects most tracks that passed the χ² gate, the state is wrong, not the tracks, and
// rejecting them would keep it wrong: let them through until most agree again.
void SchmidtMsckf::updateRmsGate() {
  constexpr double kMemory = 1.0;      // s
  constexpr double kMaxShare = 0.5;    // of the tracks over the limit
  constexpr double kMinTracks = 20.0;  // to judge by
  rms_gate_open_ = rms_checked_ >= kMinTracks && rms_over_ > kMaxShare * rms_checked_;
  const double keep = std::exp(-(time_ - rms_gate_time_) / kMemory);
  rms_checked_ *= keep;
  rms_over_ *= keep;
  rms_gate_time_ = time_;
  stats_.rms_gate_open = rms_gate_open_;
}

// Update
void SchmidtMsckf::update(const std::vector<Feature>& features, RowMotion rows,
                          const MapMatches& map) {
  EASY_FUNCTION(profiler::colors::Green);
  stats_ = UpdateStats{};
  diagnostics_.clear();
  landmark_diagnostics_.clear();
  propagateCrossCovariance();
  augmentClone(std::move(rows));
  const int current_id = clones_.back().id;
  updateRmsGate();

  // 1. Sort observations into landmark observations and track observations
  std::unordered_set<int> seen;
  seen.reserve(features.size());
  struct LandmarkObs {
    int id;
    Eigen::Vector4d z;
    bool stereo;
    int unit;
  };
  std::vector<LandmarkObs> landmark_obs;
  map_observations_.clear();
  if (mapEnabled()) {
    // A match with the first patch replaces the tracker's pixel of the same point
    for (const auto& o : map.found) {
      const auto it = landmark_of_feature_.find(o.feature_id);
      if (it == landmark_of_feature_.end()) continue;
      landmark_obs.push_back({.id = o.feature_id,
                              .z = Eigen::Vector4d(o.px.x(), o.px.y(), 0.0, 0.0),
                              .stereo = false,
                              .unit = o.unit});
      seen.insert(o.feature_id);
      landmarks_[it->second].last_seen = time_;
      map_observations_.push_back(o);
    }
  }
  for (const auto& f : features) {
    if (!seen.insert(f.id).second) continue;  // duplicate id within one frame
    const Eigen::Vector4d z(f.u_l, f.v_l, f.u_r, f.v_r);
    const bool stereo = f.stereo && rig_.unit(f.unit).has_right;
    if (const auto it = landmark_of_feature_.find(f.id); it != landmark_of_feature_.end()) {
      landmark_obs.push_back({.id = f.id, .z = z, .stereo = stereo, .unit = f.unit});
      landmarks_[it->second].last_seen = time_;
      if (mapEnabled())
        map_observations_.push_back({.feature_id = f.id, .unit = f.unit, .px = z.head<2>()});
    } else {
      tracks_[f.id].push_back(
          {.clone_id = current_id, .z = z, .stereo = stereo, .p_c = f.p_c, .unit = f.unit});
    }
  }

  // 2. Marginalise landmarks the tracker lost (ids are not reused); map points stay
  if (mapEnabled()) trimMap(map.lost);
  for (int j = numLandmarks() - 1; j >= 0 && !mapEnabled(); --j) {
    if (!seen.contains(landmarks_[j].feature_id)) removeLandmark(j);
  }

  // 3. Window and tracks to process
  for (const auto& f : features)
    clones_.back().points.emplace(f.id, Clone::Point{.p_c = f.p_c, .unit = f.unit});
  const WindowPlan plan = planWindow();
  const auto [tasks, ended] = selectTracks(seen, plan);

  // 4. Residuals
  EASY_BLOCK("Track residuals", profiler::colors::Green);
  std::vector<TrackResidual> track_res;
  const auto process = [&](int id, const Track& track, int min_observations, bool promote) {
    ++stats_.tracks_processed;
    TrackDiagnostic diag{.feature_id = id,
                         .unit = track.back().unit,
                         .observations = static_cast<int>(track.size()),
                         .pixel = track.back().z.head<2>()};
    TrackResidual res;
    const bool accepted = trackResidual(track, min_observations, promote, res, diag);
    if (diagnostics_enabled_) diagnostics_.push_back(diag);
    if (accepted) track_res.push_back(std::move(res));
  };
  for (const auto& [id, live] : tasks) {
    process(
        id, tracks_.at(id), params_.min_track_length,
        live && (mapEnabled() ? numLandmarks() < params_.map.max_points && fitForMap(tracks_.at(id))
                              : numLandmarks() < params_.max_landmarks));
  }
  for (const auto& [id, part] : pairTracks(ended, plan.regular)) {
    const std::size_t used = track_res.size();
    process(id, part, 2, false);
    if (track_res.size() > used) ++stats_.pair_tracks_accepted;
  }
  EASY_END_BLOCK;
  // Landmarks promoted above already used this frame's observation in their
  // track; the landmark observations below are of older landmarks only.
  for (const int id : ended)
    tracks_.erase(id);
  stats_.tracks_accepted = static_cast<int>(track_res.size());

  EASY_BLOCK("Landmark residuals", profiler::colors::Green);
  std::vector<LandmarkResidual> landmark_res;
  std::vector<int> rejected;
  for (const auto& [id, z, stereo, unit] : landmark_obs) {
    const int j = landmark_of_feature_.at(id);  // still present: it was seen
    ++stats_.landmark_obs;
    LandmarkResidual res;
    LandmarkDiagnostic diag{.feature_id = id, .unit = unit, .pixel = z.head<2>()};
    const bool accepted = landmarkResidual(j, z, stereo, unit, res, diag);
    if (diagnostics_enabled_) landmark_diagnostics_.push_back(diag);
    if (accepted) {
      ++stats_.landmark_obs_accepted;
      landmark_res.push_back(res);
      landmarks_[j].rejections = 0;
    } else if (constexpr int kMaxRejections = 3;
               !mapEnabled() || ++landmarks_[j].rejections > kMaxRejections) {
      if (!std::ranges::contains(rejected, j)) rejected.push_back(j);
    }
  }

  EASY_END_BLOCK;

  // Too few residuals to check each other: apply none of them
  if (const std::size_t n = track_res.size() + landmark_res.size();
      n > 0 && std::cmp_less(n, params_.min_update_tracks)) {
    stats_.update_skipped = true;
    track_res.clear();
    landmark_res.clear();
  }
  for (const auto& res : track_res)
    stats_.rows += static_cast<int>(res.r.size());
  for (const auto& res : landmark_res)
    stats_.rows += static_cast<int>(res.r.size());

  // 5. One Schmidt update
  if (!track_res.empty() || !landmark_res.empty()) applyUpdate(track_res, landmark_res);

  // 6. Landmarks whose observation failed the gate are dropped: the tracker
  //    has probably jumped to another point.
  std::ranges::sort(rejected, std::greater<>());
  for (const int j : rejected)
    removeLandmark(j);

  // 7. Window management
  for (const int id : plan.regular)
    marginalizeClone(id);
  if (plan.keyframe >= 0) marginalizeClone(plan.keyframe);

  get_logger()->debug(
      "[MSCKF] clones={} keyframes={} span={:.2f} landmarks={} tracks={} processed={} "
      "triangulated={} accepted={} rms_rejected={} shift_rejected={} "
      "promoted={} max_gap={:.2e} lm_obs={} lm_acc={} lm_removed={} rows={} nis_sum={:.2f} "
      "nis_dof={}",
      numClones(), numKeyframes(), windowSpan(), numLandmarks(), tracks_.size(),
      stats_.tracks_processed, stats_.tracks_triangulated, stats_.tracks_accepted,
      stats_.tracks_rms_rejected, stats_.tracks_shift_rejected, stats_.landmarks_promoted,
      stats_.max_promotion_gap, stats_.landmark_obs, stats_.landmark_obs_accepted,
      stats_.landmarks_removed, stats_.rows, stats_.nis_sum, stats_.nis_dof);
}

// Track residual, optionally with delayed landmark initialisation.
//
// The QR of H_f splits the stacked system  r = H_x δx + H_f δp_f + n  into
//   r_1 = H_x1 δx + R_f δp_f + n_1    (3 rows)
//   r_2 = H_x2 δx + n_2               (nullspace rows, used as the update)
// The top rows define the landmark in terms of the state:
//   δp_f = R_f⁻¹ (r_1 − H_x1 δx − n_1)
//   ⇒ p_f ← p̂_f + R_f⁻¹ r_1,   P_fx = −R_f⁻¹ H_x1 P,
//      P_ff = R_f⁻¹ (H_x1 P H_x1ᵀ + σ²I) R_f⁻ᵀ
// n_1 is spent on the landmark and n_2 on the state, so nothing is counted
// twice.  The landmark is added before the update so the update sees its
// cross-covariance.
bool SchmidtMsckf::trackResidual(const Track& track, int min_observations, bool promote,
                                 TrackResidual& res, TrackDiagnostic& diag) {
  EASY_FUNCTION(profiler::colors::Green);
  // Observations whose clone is still in the window
  std::vector<msckf::RigObservation> obs;
  std::vector<int> idx;
  std::vector<RowPose> poses;
  obs.reserve(track.size());
  poses.reserve(track.size());
  idx.reserve(track.size());
  for (const auto& o : track) {
    const int k = cloneIndex(o.clone_id);
    if (k < 0) continue;
    poses.push_back(rowPose(clones_[k], o.unit, o.z(1)));
    obs.push_back({.T_wb = poses.back().value, .z = o.z, .stereo = o.stereo, .unit = o.unit});
    idx.push_back(k);
  }
  if (std::cmp_less(obs.size(), min_observations)) return false;

  diag.outcome = TrackOutcome::kTriangulationFailed;
  // Seed with the stereo point of the first in-window observation
  const auto first =
      std::ranges::find_if(track, [&](const TrackObs& o) { return cloneIndex(o.clone_id) >= 0; });
  const auto triangulated = msckf::triangulateRig(rig_, obs, first->p_c, params_.triangulation);
  if (!triangulated) return false;
  const Eigen::Vector3d& p_f = *triangulated;
  ++stats_.tracks_triangulated;
  diag.p_w = p_f;
  {
    const Clone& newest = clones_[idx.back()];
    diag.depth = (rig_.unit(obs.back().unit).T_c0_i * (newest.pose.value.inverse() * p_f)).z();
  }
  diag.outcome = TrackOutcome::kBehindCamera;

  // Jacobians over the k observing clones only (local columns 6i..6i+5).
  // The IMU columns of a clone measurement are always zero, and so are the
  // columns of clones that did not see the feature.
  const auto k = static_cast<Eigen::Index>(obs.size());
  Eigen::Index m = 0;
  for (const auto& o : obs)
    m += msckf::observationRows(o.stereo);
  // Local columns: [calibration (calib_dim_) | observing clones (6k)]
  const Eigen::Index cd = calib_dim_;
  Eigen::MatrixXd H_loc = Eigen::MatrixXd::Zero(m, cd + (kCloneDim * k));
  Eigen::MatrixXd H_f(m, 3);
  Eigen::VectorXd r(m);
  Eigen::Index row = 0;
  Eigen::Index last_row = 0;
  for (Eigen::Index i = 0; i < k; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    Eigen::VectorXd ri;
    Eigen::MatrixXd Hp;
    Eigen::MatrixXd Hf;
    Eigen::MatrixXd Hc;
    const RowPose& pose = poses[ui];
    if (!msckf::linearizeRig(rig_.unit(obs[ui].unit), pose.value, p_f, pose.first, p_f, obs[ui].z,
                             obs[ui].stereo, ri, Hp, Hf, cd > 0 ? &Hc : nullptr)) {
      return false;
    }
    if (pose.shifted) rowToClone(clones_[idx[ui]].pose.first, pose.motion, Hp);
    const Eigen::Index n_i = ri.size();
    H_loc.block(row, cd + (kCloneDim * i), n_i, kCloneDim) = Hp;
    if (cd > 0) layout_.scatter(obs[ui].unit, Hc, H_loc.block(row, 0, n_i, cd));
    H_f.middleRows(row, n_i) = Hf;
    r.segment(row, n_i) = ri;
    last_row = row;
    row += n_i;
  }
  diag.residual = r.segment<2>(last_row);  // newest observation, before the projection
  if (obs.back().stereo) diag.residual_right = r.segment<2>(last_row + 2);

  const msckf::FeatureSplit top = msckf::splitFeature(H_loc, H_f, r);

  // Indices in P of the local columns
  std::vector<Eigen::Index> cols;
  cols.reserve(static_cast<std::size_t>(cd + (kCloneDim * k)));
  for (Eigen::Index i = 0; i < cd; ++i)
    cols.push_back(calib_start_ + i);
  for (Eigen::Index i = 0; i < k; ++i) {
    for (Eigen::Index j = 0; j < kCloneDim; ++j)
      cols.push_back(cloneCol(idx[i]) + j);
  }
  const Eigen::MatrixXd P_loc = P_(cols, cols);

  // χ² gate on the nullspace rows, dof = m − 3 (H_loc holds the projected rows here)
  const double sig2 = params_.sigma_pixel * params_.sigma_pixel;
  Eigen::MatrixXd S = H_loc * P_loc * H_loc.transpose();
  S.diagonal().array() += sig2;
  const double gamma = r.dot(S.ldlt().solve(r));
  const auto dof = static_cast<int>(r.size());
  diag.gamma = gamma;
  diag.dof = dof;
  diag.rms = r.norm() / std::sqrt(static_cast<double>(dof));
  diag.outcome = TrackOutcome::kGateRejected;
  if (!(gamma < msckf::chi2Quantile95(dof))) return false;
  // RMS gate: the residual of the nullspace rows is noise only for a correct track.  Its RMS is
  // independent of sigma_pixel, so it can be set from the measured tracker error.
  ++rms_checked_;
  if (params_.gate_rms_px > 0.0 && diag.rms > params_.gate_rms_px) {
    ++rms_over_;
  }
  if (params_.gate_rms_px > 0.0 && diag.rms > params_.gate_rms_px && !rms_gate_open_) {
    diag.rms_rejected = true;
    ++stats_.tracks_rms_rejected;
    return false;
  }
  // Shift gate: do the stereo depth and the depth from the camera motion of a far point agree?
  // c = Q₂ᵀ s is what one common shift [px] of all right observations along the baseline adds to
  // the residual (s = 1 on the u_r rows).  Without a shift cᵀr has variance cᵀ H P Hᵀ c + σ² cᵀc.
  const double range = (clones_[idx.back()].pose.value.inverse() * p_f).norm();
  if (params_.shift_gate_min_range > 0.0 && range > params_.shift_gate_min_range) {
    Eigen::MatrixXd c = Eigen::MatrixXd::Zero(m, 1);
    Eigen::Index first_row = 0;
    for (const auto& o : obs) {
      if (o.stereo) c(first_row + 2, 0) = 1.0;
      first_row += msckf::observationRows(o.stereo);
    }
    Eigen::VectorXd unused = Eigen::VectorXd::Zero(m);
    msckf::nullspaceProject(c, H_f, unused);
    const double cc = c.squaredNorm();
    const Eigen::VectorXd Htc = H_loc.transpose() * c.col(0);
    const double noise = params_.shift_gate_noise_px;
    const double variance = Htc.dot(P_loc * Htc) + (noise * noise * cc);
    const double cr = c.col(0).dot(r);
    const double t = params_.shift_gate_sigmas;
    // cc ≈ 0: no right observation, or the shift is no different from another depth
    if (cc > 1e-6 && cr * cr > t * t * variance) {
      diag.shift_rejected = true;
      ++stats_.tracks_shift_rejected;
      return false;
    }
  }
  diag.outcome = TrackOutcome::kAccepted;
  stats_.nis_sum += gamma;
  stats_.nis_dof += dof;

  // Scatter into the calibration and clone columns of the full window
  const Eigen::Index nc = kCloneDim * numClones();
  res.H_c = Eigen::MatrixXd::Zero(r.size(), cd + nc);
  if (cd > 0) res.H_c.leftCols(cd) = H_loc.leftCols(cd);
  for (Eigen::Index i = 0; i < k; ++i) {
    res.H_c.middleCols<kCloneDim>(cd + (kCloneDim * idx[i])) =
        H_loc.middleCols<kCloneDim>(cd + (kCloneDim * i));
  }
  res.r = std::move(r);

  if (promote) {
    // Delayed initialisation (see the comment above this function)
    const Eigen::TriangularView<const Eigen::Matrix3d, Eigen::Upper> R_f =
        top.R_f.triangularView<Eigen::Upper>();
    const Eigen::MatrixXd H1P = top.H_x1 * P_(cols, Eigen::all);  // 3 × n
    Eigen::Matrix3d H1PH1t = top.H_x1 * P_loc * top.H_x1.transpose();
    H1PH1t.diagonal().array() += sig2;
    const Eigen::MatrixXd P_fx = -R_f.solve(H1P);
    const Eigen::Matrix3d Rinv_M = R_f.solve(H1PH1t);
    const Eigen::Matrix3d P_ff = R_f.solve(Rinv_M.transpose()).transpose();
    const Eigen::Vector3d p_new = p_f + R_f.solve(top.r_1);
    if (P_fx.allFinite() && P_ff.allFinite() && p_new.allFinite()) {
      LinearizationView before;
      if (recorder_) before = linearizationView();
      const Eigen::Index n = dim();
      insertBlock(n, P_fx, P_ff);
      landmark_of_feature_[diag.feature_id] = numLandmarks();
      landmarks_.push_back({.feature_id = diag.feature_id,
                            .point = {.value = p_new, .first = p_f},
                            .last_seen = time_});
      ++stats_.landmarks_promoted;
      diag.promoted = true;
      stats_.max_promotion_gap = std::max(stats_.max_promotion_gap, (p_new - p_f).norm());
      if (recorder_) {
        // δp_f = −R_f⁻¹ H_x1 δx − R_f⁻¹ n_1, with n_1 independent of δx
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n + kLandmarkDim, n);
        A.topRows(n).setIdentity();
        const Eigen::MatrixXd G = -R_f.solve(top.H_x1);
        for (std::size_t c = 0; c < cols.size(); ++c)
          A.block<kLandmarkDim, 1>(n, cols[c]) = G.col(static_cast<Eigen::Index>(c));
        record(LinearizationStep::Kind::kAugment, StateBlock::kLandmark, std::move(A),
               std::move(before));
      }
    }
  }
  return true;
}

// Landmark observation from the newest clone (the current pose):
//   r = z − h(π_N, f_j),   H = [H_pose on π_N, H_f on f_j],   3 rows.
bool SchmidtMsckf::landmarkResidual(int j, const Eigen::Vector4d& z, bool stereo, int unit,
                                    LandmarkResidual& res, LandmarkDiagnostic& diag) {
  EASY_FUNCTION(profiler::colors::Green);
  const int c = numClones() - 1;
  const Landmark& lm = landmarks_[j];
  const Clone& clone = clones_.back();
  Eigen::VectorXd r;
  Eigen::MatrixXd Hp;
  Eigen::MatrixXd Hf;
  Eigen::MatrixXd Hc;
  const Eigen::Index cd = calib_dim_;
  const RowPose pose = rowPose(clone, unit, z(1));
  if (!msckf::linearizeRig(rig_.unit(unit), pose.value, lm.point.value, pose.first, lm.point.first,
                           z, stereo, r, Hp, Hf, cd > 0 ? &Hc : nullptr)) {
    return false;
  }
  if (pose.shifted) rowToClone(clone.pose.first, pose.motion, Hp);

  diag.residual = r.head<2>();
  if (mapEnabled()) {
    if (r.norm() > params_.map.gate_px) {
      diag.outcome = LandmarkOutcome::kGateRejected;
      return false;
    }
    // Whitened to the common sigma_pixel
    const double w = params_.sigma_pixel / params_.map.sigma_pixel;
    r *= w;
    Hp *= w;
    Hf *= w;
    Hc *= w;
  }

  // Gate with the block of P over [calibration, π_N, f_j]
  const Eigen::Index cc = cloneCol(c);
  const Eigen::Index lc = landmarkCol(j);
  std::vector<Eigen::Index> cols;
  cols.reserve(static_cast<std::size_t>(cd + 9));
  for (Eigen::Index i = 0; i < cd; ++i)
    cols.push_back(calib_start_ + i);
  for (Eigen::Index i = 0; i < 6; ++i)
    cols.push_back(cc + i);
  for (Eigen::Index i = 0; i < 3; ++i)
    cols.push_back(lc + i);
  const Eigen::MatrixXd Pb = P_(cols, cols);
  Eigen::MatrixXd H_calib = Eigen::MatrixXd::Zero(r.size(), cd);
  if (cd > 0) layout_.scatter(unit, Hc, H_calib);
  Eigen::MatrixXd Hb(r.size(), cd + 9);
  if (cd > 0) {
    Hb << H_calib, Hp, Hf;
  } else {
    Hb << Hp, Hf;
  }
  Eigen::MatrixXd S = Hb * Pb * Hb.transpose();
  S.diagonal().array() += params_.sigma_pixel * params_.sigma_pixel;
  const double gamma = r.dot(S.ldlt().solve(r));
  const auto dof = static_cast<int>(r.size());
  diag.gamma = gamma;
  diag.outcome = LandmarkOutcome::kGateRejected;
  if (!(gamma < msckf::chi2Quantile95(dof))) return false;
  diag.outcome = LandmarkOutcome::kAccepted;
  stats_.nis_sum += gamma;
  stats_.nis_dof += dof;

  res.landmark = j;
  res.H_pose = std::move(Hp);
  res.H_f = std::move(Hf);
  res.H_calib = std::move(H_calib);
  res.r = std::move(r);
  return true;
}

// One Schmidt update over all residuals; active states are IMU + clones.
// H is sparse, so P Hᵀ and S = H P Hᵀ + σ²I are formed block by block:
//  - track rows touch only the clone columns; they are QR-compressed over
//    those 6N columns first (at most 6N rows remain);
//  - each landmark row block touches the newest clone (6) and its landmark (3).
void SchmidtMsckf::applyUpdate(const std::vector<TrackResidual>& tracks,
                               const std::vector<LandmarkResidual>& landmarks) {
  EASY_FUNCTION(profiler::colors::Green);
  const Eigen::Index n = dim();
  const Eigen::Index cd = calib_dim_;
  const Eigen::Index nc = kCloneDim * numClones();
  const Eigen::Index nx = cd + nc;  // track columns: calib_start_ .. numActive()
  const double sig2 = params_.sigma_pixel * params_.sigma_pixel;

  // Track block
  Eigen::Index rt = 0;
  for (const auto& t : tracks)
    rt += t.r.size();
  Eigen::MatrixXd H_t(rt, nx);
  Eigen::VectorXd r_t(rt);
  Eigen::Index row = 0;
  for (const auto& t : tracks) {
    H_t.middleRows(row, t.r.size()) = t.H_c;
    r_t.segment(row, t.r.size()) = t.r;
    row += t.r.size();
  }
  msckf::compressMeasurement(H_t, r_t);
  rt = r_t.size();

  const auto nl = static_cast<Eigen::Index>(landmarks.size());
  // First row of each landmark block
  std::vector<Eigen::Index> lrow(landmarks.size());
  Eigen::Index m = rt;
  for (std::size_t l = 0; l < landmarks.size(); ++l) {
    lrow[l] = m;
    m += landmarks[l].r.size();
  }
  const Eigen::Index cc = cloneCol(numClones() - 1);  // newest clone column

  EASY_BLOCK("Innovation covariance", profiler::colors::Green);
  // P Hᵀ  (n × m)
  Eigen::MatrixXd PHt(n, m);
  PHt.leftCols(rt).noalias() = P_.middleCols(calib_start_, nx) * H_t.transpose();
  for (Eigen::Index l = 0; l < nl; ++l) {
    const auto& L = landmarks[l];
    auto block = PHt.middleCols(lrow[l], L.r.size());
    block.noalias() = (P_.middleCols<kCloneDim>(cc) * L.H_pose.transpose()) +
                      (P_.middleCols<kLandmarkDim>(landmarkCol(L.landmark)) * L.H_f.transpose());
    if (cd > 0) block.noalias() += P_.middleCols(calib_start_, cd) * L.H_calib.transpose();
  }

  // S = H (P Hᵀ) + σ²I, row block by row block
  Eigen::MatrixXd S(m, m);
  S.topRows(rt).noalias() = H_t * PHt.middleRows(calib_start_, nx);
  for (Eigen::Index l = 0; l < nl; ++l) {
    const auto& L = landmarks[l];
    auto block = S.middleRows(lrow[l], L.r.size());
    block.noalias() = (L.H_pose * PHt.middleRows<kCloneDim>(cc)) +
                      (L.H_f * PHt.middleRows<kLandmarkDim>(landmarkCol(L.landmark)));
    if (cd > 0) block.noalias() += L.H_calib * PHt.middleRows(calib_start_, cd);
  }
  S = 0.5 * (S + S.transpose()).eval();
  S.diagonal().array() += sig2;

  EASY_END_BLOCK;

  // Recorded before the solve: an update that is then skipped (S not positive definite) is
  // still checked, since its H was formed at the same first estimates.
  if (recorder_) {
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m, n);
    H.block(0, calib_start_, rt, nx) = H_t;
    for (Eigen::Index l = 0; l < nl; ++l) {
      const auto& L = landmarks[l];
      const Eigen::Index r0 = lrow[l];
      H.block(r0, cc, L.r.size(), kCloneDim) = L.H_pose;
      H.block(r0, landmarkCol(L.landmark), L.r.size(), kLandmarkDim) = L.H_f;
      if (cd > 0) H.block(r0, calib_start_, L.r.size(), cd) = L.H_calib;
    }
    record(LinearizationStep::Kind::kUpdate, StateBlock::kImu, std::move(H), linearizationView());
  }

  Eigen::VectorXd r(m);
  r.head(rt) = r_t;
  for (std::size_t l = 0; l < landmarks.size(); ++l)
    r.segment(lrow[l], landmarks[l].r.size()) = landmarks[l].r;

  if (!correct(PHt, S, r)) {
    get_logger()->warn("[MSCKF] update skipped (S not positive definite or non-finite correction)");
  }
}

bool SchmidtMsckf::correct(const Eigen::MatrixXd& PHt, const Eigen::MatrixXd& S,
                           const Eigen::VectorXd& r) {
  EASY_FUNCTION(profiler::colors::Green);
  const Eigen::Index n = dim();
  const Eigen::Index cd = calib_dim_;
  const Eigen::Index n_active = mapEnabled() ? n : numActive();
  std::optional<Eigen::VectorXd> correction;
  if (calib_consider_) {
    // Consider-mode calibration states sit between active states
    std::vector<bool> active(static_cast<std::size_t>(n), false);
    for (Eigen::Index i = 0; i < n_active; ++i)
      active[i] = true;
    for (Eigen::Index i = 0; i < imu_intr_dim_; ++i)
      active[kImuIntrinsicsStart + i] = imu_intr_active_;
    for (Eigen::Index i = 0; i < cd; ++i) {
      active[calib_start_ + i] = calib_active_[i] || P_(calib_start_ + i, calib_start_ + i) ==
                                                         0.0;  // fixed: zero gain anyway
    }
    correction = msckf::schmidtUpdateMasked(P_, active, PHt, S, r);
  } else if (mapEnabled()) {
    correction = msckf::ekfUpdate(P_, PHt, S, r);
  } else {
    correction = msckf::schmidtUpdate(P_, numActive(), PHt, S, r);
  }
  if (!correction) return false;
  const Eigen::VectorXd& dx = *correction;

  ImuState& x = imu_.value;
  x.T_wb.translation() += dx.segment<3>(0);
  x.v += dx.segment<3>(3);
  x.T_wb.so3() = x.T_wb.so3() * Sophus::SO3d::exp(dx.segment<3>(6));
  x.b_g += dx.segment<3>(9);
  x.b_a += dx.segment<3>(12);
  x.s_g += dx.segment<3>(15);
  if (imu_intr_dim_ > 0) {
    x.m_g += dx.segment<6>(kImuIntrinsicsStart);
    x.d_a += dx.segment<6>(kImuIntrinsicsStart + 6);
    x.k_a += dx.segment<3>(kImuIntrinsicsStart + 12);
  }
  if (aux_dim_ > 0) {
    ImuState& x_i = aux_reference_.value;
    x_i.T_wb.translation() += dx.segment<3>(aux_start_);
    x_i.v += dx.segment<3>(aux_start_ + 3);
    x_i.T_wb.so3() = x_i.T_wb.so3() * Sophus::SO3d::exp(dx.segment<3>(aux_start_ + 6));
    for (int k = 0; k < numAuxiliary(); ++k) {
      using L = AuxiliaryLayout;
      AuxiliaryImuState& a = auxiliary_[static_cast<std::size_t>(k)];
      const auto d = dx.segment<L::kDim>(auxiliaryCol(k));
      a.b_g += d.segment<3>(L::kGyroBias);
      a.b_a += d.segment<3>(L::kAccelBias);
      a.s_g += d.segment<3>(L::kGyroScale);
      a.T_base_aux.so3() = a.T_base_aux.so3() * Sophus::SO3d::exp(d.segment<3>(L::kTheta));
      a.T_base_aux.translation() += d.segment<3>(L::kP);
      a.time_offset += d(L::kTimeOffset);
    }
  }
  if (cd > 0) applyCalibrationCorrection(dx.segment(calib_start_, cd));
  for (int i = 0; i < numClones(); ++i) {
    const Eigen::Index c = cloneCol(i);
    auto& T = clones_[i].pose.value;
    T.translation() += dx.segment<3>(c);
    T.so3() = T.so3() * Sophus::SO3d::exp(dx.segment<3>(c + 3));
  }
  // Schmidt landmarks: K_L = 0, their means stay where they were initialised
  for (int j = 0; j < numLandmarks() && mapEnabled(); ++j)
    landmarks_[j].point.value += dx.segment<3>(landmarkCol(j));
  return true;
}

void SchmidtMsckf::marginalizeClone(int clone_id) {
  EASY_FUNCTION(profiler::colors::Green);
  const int i = cloneIndex(clone_id);
  if (i < 0) return;
  LinearizationView before;
  if (recorder_) before = linearizationView();
  const bool keyframe = clones_[i].keyframe;
  const Eigen::Index n = dim();
  const Eigen::Index pos = cloneCol(i);
  removeBlock(pos, kCloneDim);
  clones_.erase(clones_.begin() + i);
  if (recorder_) {
    Eigen::MatrixXd M = withoutRows(Eigen::MatrixXd::Identity(n, n), pos, kCloneDim);
    record(LinearizationStep::Kind::kRemove, StateBlock::kClone, std::move(M), std::move(before),
           keyframe);
  }

  // Drop observations made by the removed clone
  for (auto& [id, track] : tracks_) {
    std::erase_if(track, [&](const TrackObs& o) { return o.clone_id == clone_id; });
  }
  std::erase_if(tracks_, [](const auto& kv) { return kv.second.empty(); });
}

// Test view of the first-estimate contract (see the table in the header)
Eigen::Index SchmidtMsckf::LinearizationView::dim() const {
  return kImuDim + imu_intrinsics_dim + (aux_reference ? kAuxReferenceDim : 0) + aux_imus_dim +
         calib_dim + (kCloneDim * static_cast<Eigen::Index>(clones.size())) +
         (kLandmarkDim * static_cast<Eigen::Index>(landmarks.size()));
}

SchmidtMsckf::LinearizationView SchmidtMsckf::linearizationView() const {
  LinearizationView v{.imu = imu_,
                      .imu_intrinsics_dim = imu_intr_dim_,
                      .aux_reference = std::nullopt,
                      .calib_dim = calib_dim_,
                      .clones = {},
                      .landmarks = {}};
  if (aux_dim_ > 0) {
    v.aux_reference = aux_reference_;
    v.aux_imus_dim = aux_dim_ - kAuxReferenceDim;
  }
  v.clones.reserve(clones_.size());
  for (const auto& c : clones_)
    v.clones.push_back(c.pose);
  v.landmarks.reserve(landmarks_.size());
  for (const auto& l : landmarks_)
    v.landmarks.push_back(l.point);
  return v;
}

Eigen::MatrixXd SchmidtMsckf::unobservableDirections(const LinearizationView& view) {
  const Eigen::Vector3d g = Eigen::Vector3d::UnitZ();  // the gravity axis
  Eigen::MatrixXd N = Eigen::MatrixXd::Zero(view.dim(), 4);
  // A point-like block at p: [I | ĝ×p] in rows `row`
  const auto point = [&](Eigen::Index row, const Eigen::Vector3d& p) {
    N.block<3, 3>(row, 0).setIdentity();
    N.block<3, 1>(row, 3) = g.cross(p);
  };
  // p, v, θ of the IMU state
  const auto navigation = [&](Eigen::Index row, const ImuState& x) {
    point(row, x.T_wb.translation());
    N.block<3, 1>(row + 3, 3) = g.cross(x.v);
    N.block<3, 1>(row + 6, 3) = x.T_wb.rotationMatrix().transpose() * g;
  };
  Eigen::Index row = 0;
  for (const StateBlock block : kStateLayout) {
    switch (block) {
      case StateBlock::kImu:
        navigation(row, view.imu.first);
        row += kImuDim;  // b_g, b_a, s_g: zero rows
        break;
      case StateBlock::kAuxiliary:
        if (view.aux_reference) {
          navigation(row, view.aux_reference->first);
          row += kAuxReferenceDim + view.aux_imus_dim;  // the states of the IMUs: zero rows
        }
        break;
      case StateBlock::kImuIntrinsics:
        row += view.imu_intrinsics_dim;  // zero rows
        break;
      case StateBlock::kCalibration:
        row += view.calib_dim;  // zero rows
        break;
      case StateBlock::kClone:
        for (const auto& c : view.clones) {
          point(row, c.first.translation());
          N.block<3, 1>(row + 3, 3) = c.first.rotationMatrix().transpose() * g;
          row += kCloneDim;
        }
        break;
      case StateBlock::kLandmark:
        for (const auto& l : view.landmarks) {
          point(row, l.first);
          row += kLandmarkDim;
        }
        break;
    }
  }
  return N;
}

void SchmidtMsckf::record(LinearizationStep::Kind kind, StateBlock block, Eigen::MatrixXd M,
                          LinearizationView before, bool keyframe) const {
  // An update does not change the state layout or any first estimate: after = before
  LinearizationView after = kind == LinearizationStep::Kind::kUpdate ? before : linearizationView();
  const LinearizationStep step{.kind = kind,
                               .block = block,
                               .keyframe = keyframe,
                               .M = std::move(M),
                               .before = std::move(before),
                               .after = std::move(after)};
  recorder_(step);
}

}  // namespace ekf_vio
