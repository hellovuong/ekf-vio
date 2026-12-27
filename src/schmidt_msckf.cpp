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

// ---------------------------------------------------------------------------
SchmidtMsckf::SchmidtMsckf(const StereoCamera& cam, const Params& params)
    : SchmidtMsckf(
          StereoRig::rectified(cam.fx, cam.fy, cam.cx, cam.cy, cam.baseline, cam.T_cam_imu),
          params) {}

SchmidtMsckf::SchmidtMsckf(StereoRig rig, const Params& params)
    : rig_(std::move(rig)),
      params_(params),
      propagator_(params.imu),
      truth_propagator_(params.imu) {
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
  rig0_ = rig_;
  td_ = params_.calibration.initial_time_offset;
  if (params_.calibration.imu_intrinsics != CalibMode::kFixed) {
    imu_intr_dim_ = IMU_INTRINSICS_DIM;
    imu_intr_active_ = params_.calibration.imu_intrinsics == CalibMode::kEstimate;
    calib_consider_ = !imu_intr_active_;
  }
  calib_start_ = kImuDim + imu_intr_dim_;
  fixed_dim_ = calib_start_;
  if (params_.calibration.any()) {
    calib_dim_ = msckf::kCalibDim;
    fixed_dim_ = calib_start_ + calib_dim_;
    const auto& c = params_.calibration;
    calib_active_.assign(static_cast<std::size_t>(calib_dim_), false);
    const auto mark = [&](int start, int size, CalibMode mode) {
      for (int i = start; i < start + size; ++i)
        calib_active_[i] = mode == CalibMode::kEstimate;
      calib_consider_ = calib_consider_ || mode == CalibMode::kConsider;
    };
    mark(msckf::kCalibThetaCI, 6, c.imu_extrinsics);
    mark(msckf::kCalibThetaS, 6, c.stereo_extrinsics);
    mark(msckf::kCalibTd, 1, c.time_offset);
    mark(msckf::kCalibXi0, 4, c.intrinsics);
    mark(msckf::kCalibXi1, 4, c.intrinsics);
    mark(msckf::kCalibXi0 + 4, 4, c.distortion);
    mark(msckf::kCalibXi1 + 4, 4, c.distortion);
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
      if (mode != CalibMode::kFixed) sd.segment(start, size).setConstant(sigma);
    };
    set(msckf::kCalibThetaCI, 3, c.imu_extrinsics, c.sigma_theta_ci);
    set(msckf::kCalibPCI, 3, c.imu_extrinsics, c.sigma_p_ci);
    set(msckf::kCalibThetaS, 3, c.stereo_extrinsics, c.sigma_theta_s);
    set(msckf::kCalibPS, 3, c.stereo_extrinsics, c.sigma_p_s);
    set(msckf::kCalibTd, 1, c.time_offset, c.sigma_time_offset);
    for (const int base : {msckf::kCalibXi0, msckf::kCalibXi1}) {
      const CameraModel& cam = base == msckf::kCalibXi0 ? rig_.cam0 : rig_.cam1;
      if (c.intrinsics != CalibMode::kFixed) {
        sd(base + 0) = c.sigma_focal_rel * cam.intrinsics()(0);
        sd(base + 1) = c.sigma_focal_rel * cam.intrinsics()(1);
        sd(base + 2) = c.sigma_center;
        sd(base + 3) = c.sigma_center;
      }
      // The pinhole model has no distortion: those states stay at zero variance.
      if (c.distortion != CalibMode::kFixed && cam.type() == CameraModel::Type::kEquidistant)
        sd.segment<4>(base + 4).setConstant(c.sigma_distortion);
      if (cam.type() != CameraModel::Type::kEquidistant) {
        for (int i = 4; i < 8; ++i)
          calib_active_[static_cast<std::size_t>(base) + static_cast<std::size_t>(i)] = false;
      }
    }
    P_.block(calib_start_, calib_start_, calib_dim_, calib_dim_) = sd.cwiseAbs2().asDiagonal();
  }
  clones_.clear();
  tracks_.clear();
  landmarks_.clear();
  landmark_of_feature_.clear();
  propagator_.reset();
  truth_propagator_.reset();
  fej_ = FejStats{};
  time_ = 0.0;
}

int SchmidtMsckf::numKeyframes() const {
  return static_cast<int>(std::ranges::count_if(clones_, &Clone::keyframe));
}

Eigen::Index SchmidtMsckf::numActive() const {
  return fixed_dim_ + (kCloneDim * static_cast<Eigen::Index>(clones_.size()));
}

Eigen::MatrixXd SchmidtMsckf::calibrationCovariance() const {
  if (calib_dim_ == 0) return Eigen::MatrixXd::Zero(msckf::kCalibDim, msckf::kCalibDim);
  return P_.block(calib_start_, calib_start_, calib_dim_, calib_dim_);
}

Eigen::VectorXd SchmidtMsckf::calibrationOffset() const {
  Eigen::VectorXd e(msckf::kCalibDim);
  e.segment<3>(msckf::kCalibThetaCI) = (rig0_.T_c0_i.so3().inverse() * rig_.T_c0_i.so3()).log();
  e.segment<3>(msckf::kCalibPCI) = rig_.T_c0_i.translation() - rig0_.T_c0_i.translation();
  e.segment<3>(msckf::kCalibThetaS) = (rig0_.T_c1_c0.so3().inverse() * rig_.T_c1_c0.so3()).log();
  e.segment<3>(msckf::kCalibPS) = rig_.T_c1_c0.translation() - rig0_.T_c1_c0.translation();
  e(msckf::kCalibTd) = td_ - params_.calibration.initial_time_offset;
  e.segment<8>(msckf::kCalibXi0) = rig_.cam0.intrinsics() - rig0_.cam0.intrinsics();
  e.segment<8>(msckf::kCalibXi1) = rig_.cam1.intrinsics() - rig0_.cam1.intrinsics();
  return e;
}

// Rotations on the right (R ← R Exp(δθ)), the rest additive; see msckf::linearizeRig.
void SchmidtMsckf::applyCalibrationCorrection(const Eigen::VectorXd& dc) {
  rig_.T_c0_i.so3() = rig_.T_c0_i.so3() * Sophus::SO3d::exp(dc.segment<3>(msckf::kCalibThetaCI));
  rig_.T_c0_i.translation() += dc.segment<3>(msckf::kCalibPCI);
  rig_.T_c1_c0.so3() = rig_.T_c1_c0.so3() * Sophus::SO3d::exp(dc.segment<3>(msckf::kCalibThetaS));
  rig_.T_c1_c0.translation() += dc.segment<3>(msckf::kCalibPS);
  td_ += dc(msckf::kCalibTd);
  rig_.cam0.setIntrinsics(rig_.cam0.intrinsics() + dc.segment<8>(msckf::kCalibXi0));
  rig_.cam1.setIntrinsics(rig_.cam1.intrinsics() + dc.segment<8>(msckf::kCalibXi1));
}

Eigen::Index SchmidtMsckf::landmarkCol(int j) const {
  return numActive() + (kLandmarkDim * j);
}

// ---------------------------------------------------------------------------
// Predict: IMU block and its cross-covariance with clones and landmarks,
// which are static.
// ---------------------------------------------------------------------------
void SchmidtMsckf::predict(const ImuData& imu, double dt) {
  EASY_FUNCTION(profiler::colors::Amber);
  LinearizationView before;
  if (recorder_) before = linearizationView();
  ImuPropagator::Transition tr = propagator_.propagate(imu_.value, imu, dt, imu_lin_);
  switch (jacobians_) {
    case JacobianPoint::kFirstEstimates:
      ImuPropagator::applyFirstEstimates(tr.Phi, imu_.first, imu_.value, dt, propagator_.g());
      break;
    case JacobianPoint::kLatest:
      break;  // Φ integrated from the corrected state
    case JacobianPoint::kTruth: {
      // Φ and Γ of the true trajectory: integrate the reading from the true start state, then
      // set the θ column from the true end points
      const ImuState x0 = truth_.imu(time_);
      ImuState x = x0;
      // The bias, scale and intrinsics columns keep imu_lin_, as in the other modes: they are
      // outside the yaw/position contract, and the propagator needs one point for the run.
      const ImuPropagator::Transition tt = truth_propagator_.propagate(x, imu, dt, imu_lin_);
      tr.Phi = tt.Phi;
      tr.Gamma = tt.Gamma;
      ImuPropagator::applyFirstEstimates(tr.Phi, x0, truth_.imu(time_ + dt), dt, propagator_.g());
      break;
    }
  }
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
  const Eigen::Index n = dim();
  if (imu_intr_dim_ > 0) {
    // The intrinsics K are constant: the transition of [x_I; K] is [[Φ, Γ], [0, I]], so
    // only the IMU rows change:  P_I· ← Φ P_I· + Γ P_K·,  then P_II ← (that) [Φ Γ]ᵀ + Q_d.
    constexpr Eigen::Index kAug = kImuDim + IMU_INTRINSICS_DIM;
    Eigen::Matrix<double, kImuDim, kAug> A;
    A << tr.Phi, tr.Gamma;
    const Eigen::MatrixXd T = A * P_.topRows<kAug>();  // kImuDim × n
    const ImuMat P_II = T.leftCols<kAug>() * A.transpose() + tr.Q_d;
    P_.topRows<kImuDim>() = T;
    P_.leftCols<kImuDim>() = T.transpose();
    P_.topLeftCorner<kImuDim, kImuDim>() = 0.5 * (P_II + P_II.transpose());
    return;
  }
  P_.topLeftCorner<kImuDim, kImuDim>() =
      tr.Phi * P_.topLeftCorner<kImuDim, kImuDim>() * tr.Phi.transpose() + tr.Q_d;
  if (n > kImuDim) {
    const Eigen::MatrixXd P_IX = tr.Phi * P_.topRightCorner(kImuDim, n - kImuDim);
    P_.topRightCorner(kImuDim, n - kImuDim) = P_IX;
    P_.bottomLeftCorner(n - kImuDim, kImuDim) = P_IX.transpose();
  }
  // Only the IMU block changes non-symmetrically; the cross terms are written
  // symmetrically above and the clone/landmark blocks are untouched.
  const ImuMat P_II = P_.topLeftCorner<kImuDim, kImuDim>();
  P_.topLeftCorner<kImuDim, kImuDim>() = 0.5 * (P_II + P_II.transpose());
}

// ---------------------------------------------------------------------------
// Covariance block insertion / removal.  Marginalising a Gaussian is
// deleting its rows and columns.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Stochastic cloning.  The clone equals the current pose, so with the
// selector J (6×n) picking [δp, δθ] out of the IMU block:
//   P ← [[P, P Jᵀ], [J P, J P Jᵀ]]
// The new clone goes after the existing clones, before the landmarks.
// ---------------------------------------------------------------------------
void SchmidtMsckf::augmentClone() {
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
    const Eigen::Index td = calib_start_ + msckf::kCalibTd;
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
  clones_.push_back({.id = next_clone_id_++,
                     .pose = {.value = imu_.value.T_wb, .first = imu_.first.T_wb},
                     .time = time_,
                     .keyframe = clones_.empty(),  // the first frame anchors the window
                     .points = {}});
  if (recorder_) {
    // δx' = A δx: the identity on the old states, the selector J in the new rows
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n + kCloneDim, n);
    A.topLeftCorner(pos, pos).setIdentity();
    A.bottomRightCorner(n - pos, n - pos).setIdentity();
    A.block<3, 3>(pos, 0).setIdentity();
    A.block<3, 3>(pos + 3, 6).setIdentity();
    if (calib_dim_ > 0) {
      const Eigen::Index td = calib_start_ + msckf::kCalibTd;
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

// ---------------------------------------------------------------------------
// Keyframe selection.  A frame is judged when it leaves the two newest frames:
//  - overlap: too few features of the last keyframe are still in view;
//  - parallax: the median shift of its points in the image, with the rotation
//    between the two frames taken out.  Rotation moves the points but adds no
//    depth information, so it must not count as a baseline:
//      p' = p + R_abᵀ t_ab,   shift = f ‖π(p') − π(p)‖,
//    for a point p in the last keyframe's camera and T_ab = T_frame⁻¹ T_key;
//  - interval: the last keyframe is old.
// ---------------------------------------------------------------------------
SchmidtMsckf::KeyframeReason SchmidtMsckf::judgeKeyframe(const Clone& frame,
                                                         const Clone& last_keyframe) const {
  const Sophus::SE3d T_bc = rig_.T_c0_i.inverse();
  const double focal = rig_.cam0.intrinsics()(0);
  const Sophus::SE3d T_ab = (frame.pose.value * T_bc).inverse() * (last_keyframe.pose.value * T_bc);
  const Eigen::Vector3d shift = T_ab.so3().inverse() * T_ab.translation();
  std::vector<double> parallax;
  for (const auto& [id, p] : last_keyframe.points) {
    const Eigen::Vector3d q = p + shift;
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

// ---------------------------------------------------------------------------
// Tracks to use in this frame:
//  - lost tracks, and tracks seen by the keyframe that leaves (its part of the
//    information would be lost with the clone);
//  - live tracks, longest first, as long as there are free landmark slots.
// ---------------------------------------------------------------------------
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
  const auto room = static_cast<std::ptrdiff_t>(params_.max_landmarks) - numLandmarks() -
                    std::ranges::count_if(tasks, &TrackTask::live);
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

// ---------------------------------------------------------------------------
// Ordinary frames leave the window without ending the tracks they see.  Their
// measurements of a track form a residual of their own and are then deleted;
// the rest of the track is used later.  The two sets of measurements are
// disjoint and each is projected on its own nullspace, so nothing is counted
// twice.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Update
// ---------------------------------------------------------------------------
void SchmidtMsckf::update(const std::vector<Feature>& features) {
  EASY_FUNCTION(profiler::colors::Green);
  stats_ = UpdateStats{};
  diagnostics_.clear();
  landmark_diagnostics_.clear();
  augmentClone();
  const int current_id = clones_.back().id;
  if (fej_enabled_) {
    fej_ = FejStats{};
    fej_.has_eps = static_cast<bool>(truth_.imu);
    for (const auto& c : clones_) {
      fej_.clones.push_back(
          {.clone_id = c.id,
           .age = time_ - c.time,
           .keyframe = c.keyframe,
           .gap_p = (c.pose.value.translation() - c.pose.first.translation()).norm(),
           .gap_theta = (c.pose.first.so3().inverse() * c.pose.value.so3()).log().norm()});
    }
  }

  // 1. Sort observations into landmark observations and track observations
  std::unordered_set<int> seen;
  seen.reserve(features.size());
  struct LandmarkObs {
    int id;
    Eigen::Vector4d z;
    bool stereo;
  };
  std::vector<LandmarkObs> landmark_obs;
  for (const auto& f : features) {
    if (!seen.insert(f.id).second) continue;  // duplicate id within one frame
    const Eigen::Vector4d z(f.u_l, f.v_l, f.u_r, f.v_r);
    if (const auto it = landmark_of_feature_.find(f.id); it != landmark_of_feature_.end()) {
      landmark_obs.push_back({.id = f.id, .z = z, .stereo = f.stereo});
    } else {
      tracks_[f.id].push_back({.clone_id = current_id, .z = z, .stereo = f.stereo, .p_c = f.p_c});
    }
  }

  // 2. Marginalise landmarks the tracker lost (ids are not reused)
  for (int j = numLandmarks() - 1; j >= 0; --j) {
    if (!seen.contains(landmarks_[j].feature_id)) removeLandmark(j);
  }

  // 3. Window and tracks to process
  for (const auto& f : features)
    clones_.back().points.emplace(f.id, f.p_c);
  const WindowPlan plan = planWindow();
  const auto [tasks, ended] = selectTracks(seen, plan);

  // 4. Residuals
  EASY_BLOCK("Track residuals", profiler::colors::Green);
  std::vector<TrackResidual> track_res;
  const auto process = [&](int id, const Track& track, int min_observations, bool promote) {
    ++stats_.tracks_processed;
    TrackDiagnostic diag{.feature_id = id,
                         .observations = static_cast<int>(track.size()),
                         .pixel = track.back().z.head<2>()};
    TrackResidual res;
    const bool accepted = trackResidual(track, min_observations, promote, res, diag);
    if (diagnostics_enabled_) diagnostics_.push_back(diag);
    if (accepted) track_res.push_back(std::move(res));
  };
  for (const auto& [id, live] : tasks) {
    process(id, tracks_.at(id), params_.min_track_length,
            live && numLandmarks() < params_.max_landmarks);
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
  const auto add_fej = [this](const FejTerms& t, bool track, Eigen::Index rows) {
    (track ? fej_.track_dhpdh : fej_.landmark_dhpdh) += t.dhpdh;
    (track ? fej_.track_s : fej_.landmark_s) += t.s;
    (track ? fej_.track_rows : fej_.landmark_rows) += static_cast<int>(rows);
    if (!track) fej_.landmark_dh_theta.push_back(t.dh_theta);
    fej_.eps_sq_sum += t.eps_sq;
    fej_.eps_rows += t.eps_rows;
  };

  EASY_BLOCK("Landmark residuals", profiler::colors::Green);
  std::vector<LandmarkResidual> landmark_res;
  std::vector<int> rejected;
  for (const auto& [id, z, stereo] : landmark_obs) {
    const int j = landmark_of_feature_.at(id);  // still present: it was seen
    ++stats_.landmark_obs;
    LandmarkResidual res;
    LandmarkDiagnostic diag{.feature_id = id, .pixel = z.head<2>()};
    const bool accepted = landmarkResidual(j, z, stereo, res, diag);
    if (diagnostics_enabled_) landmark_diagnostics_.push_back(diag);
    if (accepted) {
      ++stats_.landmark_obs_accepted;
      landmark_res.push_back(res);
    } else {
      rejected.push_back(j);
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
  if (fej_enabled_) {
    for (const auto& t : track_res)
      add_fej(t.fej, true, t.r.size());
    for (const auto& l : landmark_res)
      add_fej(l.fej, false, l.r.size());
  }

  for (const auto& res : track_res)
    stats_.rows += static_cast<int>(res.r.size());
  for (const auto& res : landmark_res)
    stats_.rows += static_cast<int>(res.r.size());

  // Per-clone mean of ε over the accepted residuals: the part its features share
  if (fej_enabled_ && fej_.has_eps) {
    std::unordered_map<int, std::pair<Eigen::Vector2d, int>> sum;
    const auto collect = [&](const FejTerms& t) {
      for (const auto& [id, e] : t.eps_left) {
        auto& [s, n] = sum.try_emplace(id, Eigen::Vector2d::Zero(), 0).first->second;
        s += e;
        ++n;
      }
    };
    for (const auto& t : track_res)
      collect(t.fej);
    for (const auto& l : landmark_res)
      collect(l.fej);
    for (const auto& c : clones_) {
      if (const auto it = sum.find(c.id); it != sum.end())
        fej_.eps_clone_mean.emplace_back(c.id, (it->second.first / it->second.second).norm());
    }
  }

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

// ---------------------------------------------------------------------------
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
// ---------------------------------------------------------------------------
bool SchmidtMsckf::trackResidual(const Track& track, int min_observations, bool promote,
                                 TrackResidual& res, TrackDiagnostic& diag) {
  EASY_FUNCTION(profiler::colors::Green);
  // Observations whose clone is still in the window
  std::vector<msckf::RigObservation> obs;
  std::vector<int> idx;
  obs.reserve(track.size());
  idx.reserve(track.size());
  for (const auto& o : track) {
    const int k = cloneIndex(o.clone_id);
    if (k < 0) continue;
    obs.push_back({.T_wb = clones_[k].pose.value, .z = o.z, .stereo = o.stereo});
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
    diag.depth = (rig_.T_c0_i * (newest.pose.value.inverse() * p_f)).z();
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
  // ΔH = Ĥ − H on the local columns and on the feature (FEJ diagnostics only)
  Eigen::MatrixXd dH_loc;
  Eigen::MatrixXd dH_f;
  std::optional<Eigen::Vector3d> p_true;
  if (fej_enabled_) {
    dH_loc.setZero(m, cd + (kCloneDim * k));
    dH_f.setZero(m, 3);
    if (truth_.point) p_true = truth_.point(diag.feature_id);
  }
  for (Eigen::Index i = 0; i < k; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    Eigen::VectorXd ri;
    Eigen::MatrixXd Hp;
    Eigen::MatrixXd Hf;
    Eigen::MatrixXd Hc;
    const Clone& c = clones_[idx[ui]];
    if (!linearizeFor(c, p_f, p_f, diag.feature_id, obs[ui].z, obs[ui].stereo, ri, Hp, Hf,
                      cd > 0 ? &Hc : nullptr)) {
      return false;
    }
    const Eigen::Index n_i = ri.size();
    H_loc.block(row, cd + (kCloneDim * i), n_i, kCloneDim) = Hp;
    if (cd > 0) H_loc.block(row, 0, n_i, cd) = Hc;
    H_f.middleRows(row, n_i) = Hf;
    r.segment(row, n_i) = ri;
    if (fej_enabled_) {
      FejObservation d;
      // Ĥ is evaluated at the point the residual was, so it does not fail where the residual
      // did not; a failure would only leave this observation out of the diagnostics.
      if (fejObservation(c, p_f, obs[ui].z, obs[ui].stereo, Hp, Hf, cd > 0 ? &Hc : nullptr, p_true,
                         d)) {
        dH_loc.block(row, cd + (kCloneDim * i), n_i, kCloneDim) = d.dH_pose;
        if (cd > 0) dH_loc.block(row, 0, n_i, cd) = d.dH_calib;
        dH_f.middleRows(row, n_i) = d.dH_f;
        if (d.has_eps) {
          res.fej.eps_sq += d.eps.squaredNorm();
          res.fej.eps_rows += static_cast<int>(n_i);
          res.fej.eps_left.emplace_back(c.id, d.eps.head<2>());
        }
      }
    }
    last_row = row;
    row += n_i;
  }
  diag.residual = r.segment<2>(last_row);  // newest observation, before the projection
  if (obs.back().stereo) diag.residual_right = r.segment<2>(last_row + 2);

  // The unmodelled part of the projected rows is Q₂ᵀ(ΔH_x x̃ + ΔH_f p̃).  The track's point is
  // not in the state: it is triangulated, so to first order p̃ = −A (H_x x̃ + n) with
  // A = (H_fᵀ H_f)⁻¹ H_fᵀ.  Hence Q₂ᵀ(G x̃ + B n) with G = ΔH_x − ΔH_f A H_x, B = −ΔH_f A.
  Eigen::MatrixXd fej_G;
  Eigen::MatrixXd fej_B;
  if (fej_enabled_) {
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr_f(H_f);
    fej_G = dH_loc - (dH_f * qr_f.solve(H_loc));
    fej_B = -dH_f * qr_f.solve(Eigen::MatrixXd::Identity(m, m));
  }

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
  const Eigen::MatrixXd P_rows = P_(cols, Eigen::all);  // local rows of P
  const Eigen::MatrixXd P_loc = P_rows(Eigen::all, cols);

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
  if (params_.gate_rms_px > 0.0 && diag.rms > params_.gate_rms_px) {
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
  if (fej_enabled_) {
    // The rows the update uses are Q₂ᵀ H: project G and B the same way (H_f is still the one
    // used).  tr(Q₂ᵀ G P Gᵀ Q₂) + σ² ‖Q₂ᵀ B‖²_F is the variance of the unmodelled part.
    Eigen::VectorXd unused = Eigen::VectorXd::Zero(m);
    msckf::nullspaceProject(fej_G, H_f, unused);
    unused.setZero(m);
    msckf::nullspaceProject(fej_B, H_f, unused);
    res.fej.dhpdh = (fej_G * P_loc * fej_G.transpose()).trace() + (sig2 * fej_B.squaredNorm());
    res.fej.s = S.trace();
  }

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
    const Eigen::MatrixXd H1P = top.H_x1 * P_rows;  // 3 × n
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
      landmarks_.push_back(
          {.feature_id = diag.feature_id, .point = {.value = p_new, .first = p_f}});
      ++stats_.landmarks_promoted;
      diag.promoted = true;
      stats_.max_promotion_gap = std::max(stats_.max_promotion_gap, (p_new - p_f).norm());
      if (fej_enabled_) fej_.promotion_gaps.push_back((p_new - p_f).norm());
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

// ---------------------------------------------------------------------------
// Landmark observation from the newest clone (the current pose):
//   r = z − h(π_N, f_j),   H = [H_pose on π_N, H_f on f_j],   3 rows.
// ---------------------------------------------------------------------------
bool SchmidtMsckf::landmarkResidual(int j, const Eigen::Vector4d& z, bool stereo,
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
  if (!linearizeFor(clone, lm.point.value, lm.point.first, lm.feature_id, z, stereo, r, Hp, Hf,
                    cd > 0 ? &Hc : nullptr)) {
    return false;
  }

  diag.residual = r.head<2>();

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
  Eigen::MatrixXd Hb(r.size(), cd + 9);
  if (cd > 0) {
    Hb << Hc, Hp, Hf;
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
  if (fej_enabled_) {
    const std::optional<Eigen::Vector3d> p_true =
        truth_.point ? truth_.point(lm.feature_id) : std::nullopt;
    FejObservation d;
    if (fejObservation(clone, lm.point.value, z, stereo, Hp, Hf, cd > 0 ? &Hc : nullptr, p_true,
                       d)) {
      Eigen::MatrixXd dHb(r.size(), cd + 9);
      if (cd > 0) {
        dHb << d.dH_calib, d.dH_pose, d.dH_f;
      } else {
        dHb << d.dH_pose, d.dH_f;
      }
      res.fej.dhpdh = (dHb * Pb * dHb.transpose()).trace();
      res.fej.s = S.trace();
      res.fej.dh_theta = d.dH_pose.rightCols<3>().norm();
      if (d.has_eps) {
        res.fej.eps_sq = d.eps.squaredNorm();
        res.fej.eps_rows = static_cast<int>(d.eps.size());
        res.fej.eps_left.emplace_back(clone.id, d.eps.head<2>());
      }
    }
  }

  res.landmark = j;
  res.H_pose = std::move(Hp);
  res.H_f = std::move(Hf);
  res.H_calib = std::move(Hc);
  res.r = std::move(r);
  return true;
}

// ---------------------------------------------------------------------------
// One Schmidt update over all residuals; active states are IMU + clones.
// H is sparse, so P Hᵀ and S = H P Hᵀ + σ²I are formed block by block:
//  - track rows touch only the clone columns; they are QR-compressed over
//    those 6N columns first (at most 6N rows remain);
//  - each landmark row block touches the newest clone (6) and its landmark (3).
// ---------------------------------------------------------------------------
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

  EASY_BLOCK("Schmidt update", profiler::colors::Green);
  std::optional<Eigen::VectorXd> correction;
  if (calib_consider_) {
    // Consider-mode calibration states sit between active states
    std::vector<bool> active(static_cast<std::size_t>(n), false);
    for (Eigen::Index i = 0; i < numActive(); ++i)
      active[i] = true;
    for (Eigen::Index i = 0; i < imu_intr_dim_; ++i)
      active[kImuIntrinsicsStart + i] = imu_intr_active_;
    for (Eigen::Index i = 0; i < cd; ++i) {
      active[calib_start_ + i] = calib_active_[i] || P_(calib_start_ + i, calib_start_ + i) ==
                                                         0.0;  // fixed: zero gain anyway
    }
    correction = msckf::schmidtUpdateMasked(P_, active, PHt, S, r);
  } else {
    correction = msckf::schmidtUpdate(P_, numActive(), PHt, S, r);
  }
  EASY_END_BLOCK;
  if (!correction) {
    get_logger()->warn("[MSCKF] update skipped (S not positive definite or non-finite correction)");
    return;
  }
  const Eigen::VectorXd& dx = *correction;

  if (fej_enabled_) {
    fej_.jump_p = dx.segment<3>(0).norm();
    fej_.jump_theta = dx.segment<3>(6).norm();
  }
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
  if (cd > 0) applyCalibrationCorrection(dx.segment(calib_start_, cd));
  for (int i = 0; i < numClones(); ++i) {
    const Eigen::Index c = cloneCol(i);
    auto& T = clones_[i].pose.value;
    T.translation() += dx.segment<3>(c);
    T.so3() = T.so3() * Sophus::SO3d::exp(dx.segment<3>(c + 3));
  }
  // Landmarks: K_L = 0, their means stay where they were initialised.
}

// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Diagnostic Jacobian switches and the cost of the first estimates (phase 2)
// ---------------------------------------------------------------------------
void SchmidtMsckf::setDiagnosticJacobians(JacobianPoint point, Truth truth) {
  if (point == JacobianPoint::kTruth && (!truth.imu || !truth.point)) {
    throw std::invalid_argument("SchmidtMsckf: true-state Jacobians need a truth");
  }
  jacobians_ = point;
  truth_ = std::move(truth);
}

bool SchmidtMsckf::linearizeFor(const Clone& clone, const Eigen::Vector3d& p,
                                const Eigen::Vector3d& p_first, int feature_id,
                                const Eigen::Vector4d& z, bool stereo, Eigen::VectorXd& r,
                                Eigen::MatrixXd& H_pose, Eigen::MatrixXd& H_f,
                                Eigen::MatrixXd* H_calib) const {
  const Sophus::SE3d& T = clone.pose.value;
  switch (jacobians_) {
    case JacobianPoint::kFirstEstimates:
      return msckf::linearizeRig(rig_, T, p, clone.pose.first, p_first, z, stereo, r, H_pose, H_f,
                                 H_calib);
    case JacobianPoint::kLatest:
      return msckf::linearizeRig(rig_, T, p, T, p, z, stereo, r, H_pose, H_f, H_calib);
    case JacobianPoint::kTruth: {
      if (!msckf::linearizeRig(rig_, T, p, T, p, z, stereo, r, H_pose, H_f, H_calib)) return false;
      const std::optional<Eigen::Vector3d> p_true = truth_.point(feature_id);
      if (!p_true) return true;  // no true point: the latest estimates
      const Sophus::SE3d T_true = truth_.imu(clone.time).T_wb;
      Eigen::VectorXd r_true;  // H, J_π and H_f at the truth; the residual stays z − h(x̂)
      return msckf::linearizeRig(rig_, T_true, *p_true, T_true, *p_true, z, stereo, r_true, H_pose,
                                 H_f, H_calib);
    }
  }
  return false;
}

Eigen::Matrix<double, 6, 1> SchmidtMsckf::cloneError(const Clone& clone) const {
  const Sophus::SE3d T_true = truth_.imu(clone.time).T_wb;
  Eigen::Matrix<double, 6, 1> e;
  e.head<3>() = T_true.translation() - clone.pose.value.translation();
  e.tail<3>() = (clone.pose.value.so3().inverse() * T_true.so3()).log();
  return e;
}

bool SchmidtMsckf::fejObservation(const Clone& clone, const Eigen::Vector3d& p,
                                  const Eigen::Vector4d& z, bool stereo,
                                  const Eigen::MatrixXd& H_pose, const Eigen::MatrixXd& H_f,
                                  const Eigen::MatrixXd* H_calib,
                                  const std::optional<Eigen::Vector3d>& p_true,
                                  FejObservation& out) const {
  // Ĥ: everything at the current estimates
  Eigen::VectorXd r;
  Eigen::MatrixXd Hp;
  Eigen::MatrixXd Hf;
  Eigen::MatrixXd Hc;
  const Sophus::SE3d& T = clone.pose.value;
  if (!msckf::linearizeRig(rig_, T, p, T, p, z, stereo, r, Hp, Hf,
                           H_calib != nullptr ? &Hc : nullptr)) {
    return false;
  }
  out.dH_pose = Hp - H_pose;
  out.dH_f = Hf - H_f;
  if (H_calib != nullptr) out.dH_calib = Hc - *H_calib;
  out.has_eps = static_cast<bool>(truth_.imu) && p_true.has_value();
  if (out.has_eps) {
    // The calibration columns of ΔH are zero unless the Jacobians are at the truth, and the
    // simulator has no calibration error: they are left out of ε.
    out.eps = (out.dH_pose * cloneError(clone)) + (out.dH_f * (*p_true - p));
  }
  return true;
}

// ---------------------------------------------------------------------------
// Test view of the first-estimate contract (see the table in the header)
// ---------------------------------------------------------------------------
Eigen::Index SchmidtMsckf::LinearizationView::dim() const {
  return kImuDim + imu_intrinsics_dim + calib_dim +
         (kCloneDim * static_cast<Eigen::Index>(clones.size())) +
         (kLandmarkDim * static_cast<Eigen::Index>(landmarks.size()));
}

SchmidtMsckf::LinearizationView SchmidtMsckf::linearizationView() const {
  LinearizationView v{.imu = imu_,
                      .imu_intrinsics_dim = imu_intr_dim_,
                      .calib_dim = calib_dim_,
                      .clones = {},
                      .landmarks = {}};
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
  Eigen::Index row = 0;
  for (const StateBlock block : kStateLayout) {
    switch (block) {
      case StateBlock::kImu: {
        const ImuState& x = view.imu.first;
        point(row, x.T_wb.translation());
        N.block<3, 1>(row + 3, 3) = g.cross(x.v);
        N.block<3, 1>(row + 6, 3) = x.T_wb.rotationMatrix().transpose() * g;
        row += kImuDim;  // b_g, b_a, s_g: zero rows
        break;
      }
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
