// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/schmidt_msckf.hpp"

#include "ekf_vio/logging.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace ekf_vio {

namespace {
constexpr Eigen::Index kImuDim = 15;
constexpr Eigen::Index kCloneDim = 6;
}  // namespace

// ---------------------------------------------------------------------------
SchmidtMsckf::SchmidtMsckf(StereoCamera cam, const Params& params)
    : cam_(std::move(cam)), params_(params), propagator_(params.imu) {
  // A stereo track of k observations gives 3k − 3 rows after the nullspace
  // projection, so k = 1 carries no information (and a 0-dof χ² gate).
  if (params_.min_track_length < 2) {
    throw std::invalid_argument("SchmidtMsckf: min_track_length must be >= 2, got " +
                                std::to_string(params_.min_track_length));
  }
  // The window must hold at least two poses for a track to span them.
  if (params_.max_clones < 2) {
    throw std::invalid_argument("SchmidtMsckf: max_clones must be >= 2, got " +
                                std::to_string(params_.max_clones));
  }
  if (!(params_.sigma_pixel > 0.0)) {
    throw std::invalid_argument("SchmidtMsckf: sigma_pixel must be > 0");
  }
  P_ = Eigen::MatrixXd::Identity(kImuDim, kImuDim) * 1e-6;
}

void SchmidtMsckf::initialize(const ImuState& x0, const Mat15& P0) {
  imu_ = x0;
  P_ = P0;
  clones_.clear();
  tracks_.clear();
  propagator_.reset();
}

// ---------------------------------------------------------------------------
// Predict: IMU block and IMU–clone cross-covariance.  Clones are static.
// ---------------------------------------------------------------------------
void SchmidtMsckf::predict(const ImuData& imu, double dt) {
  const ImuPropagator::Transition tr = propagator_.propagate(imu_, imu, dt);
  const Eigen::Index n = dim();
  P_.topLeftCorner<kImuDim, kImuDim>() =
      tr.Phi * P_.topLeftCorner<kImuDim, kImuDim>() * tr.Phi.transpose() + tr.Q_d;
  if (n > kImuDim) {
    const Eigen::MatrixXd P_IC = tr.Phi * P_.topRightCorner(kImuDim, n - kImuDim);
    P_.topRightCorner(kImuDim, n - kImuDim) = P_IC;
    P_.bottomLeftCorner(n - kImuDim, kImuDim) = P_IC.transpose();
  }
  // Only the IMU block changes non-symmetrically; the cross terms are written
  // symmetrically above and the clone block is untouched.
  const Mat15 P_II = P_.topLeftCorner<kImuDim, kImuDim>();
  P_.topLeftCorner<kImuDim, kImuDim>() = 0.5 * (P_II + P_II.transpose());
}

// ---------------------------------------------------------------------------
// Stochastic cloning.  The clone equals the current pose, so with the
// selector J (6×n) picking [δp, δθ] out of the IMU block:
//   P ← [[P, P Jᵀ], [J P, J P Jᵀ]]
// ---------------------------------------------------------------------------
void SchmidtMsckf::augmentClone() {
  const Eigen::Index n = dim();
  Eigen::MatrixXd J = Eigen::MatrixXd::Zero(kCloneDim, n);
  J.block<3, 3>(0, 0).setIdentity();  // δp
  J.block<3, 3>(3, 6).setIdentity();  // δθ
  const Eigen::MatrixXd JP = J * P_;
  Eigen::MatrixXd P_new(n + kCloneDim, n + kCloneDim);
  P_new.topLeftCorner(n, n) = P_;
  P_new.topRightCorner(n, kCloneDim) = JP.transpose();
  P_new.bottomLeftCorner(kCloneDim, n) = JP;
  P_new.bottomRightCorner(kCloneDim, kCloneDim) = JP * J.transpose();
  P_ = std::move(P_new);
  clones_.push_back({.id = next_clone_id_++, .T_wb = imu_.T_wb});
}

int SchmidtMsckf::cloneIndex(int clone_id) const {
  if (clones_.empty()) return -1;
  const int idx = clone_id - clones_.front().id;  // ids are contiguous in the window
  return (idx >= 0 && idx < numClones()) ? idx : -1;
}

// ---------------------------------------------------------------------------
// Update
// ---------------------------------------------------------------------------
void SchmidtMsckf::update(const std::vector<Feature>& features) {
  stats_ = UpdateStats{};
  augmentClone();
  const int current_id = clones_.back().id;

  // 1. Append observations
  std::unordered_set<int> seen;
  seen.reserve(features.size());
  for (const auto& f : features) {
    if (!seen.insert(f.id).second) continue;  // duplicate id within one frame
    tracks_[f.id].push_back(
        {.clone_id = current_id, .z = Eigen::Vector3d(f.u_l, f.v_l, f.u_r), .p_c = f.p_c});
  }

  // 2. Tracks to process: lost this frame, or observed by the oldest clone
  //    when the window is about to overflow (their information would be lost
  //    with the clone).
  const bool overflow = numClones() > params_.max_clones;
  const int oldest_id = clones_.front().id;
  std::vector<int> to_process;
  std::vector<int> to_erase;
  for (const auto& [id, track] : tracks_) {
    const bool lost = !seen.contains(id);
    const bool sees_oldest = overflow && track.front().clone_id == oldest_id;
    if (lost || sees_oldest) {
      to_erase.push_back(id);
      if (static_cast<int>(track.size()) >= params_.min_track_length) to_process.push_back(id);
    }
  }

  // 3. Per-track nullspace residuals
  std::vector<Eigen::MatrixXd> Hs;
  std::vector<Eigen::VectorXd> rs;
  Eigen::Index rows = 0;
  for (const int id : to_process) {
    ++stats_.tracks_processed;
    Eigen::MatrixXd H_o;
    Eigen::VectorXd r_o;
    if (!trackResidual(tracks_.at(id), H_o, r_o)) continue;
    rows += H_o.rows();
    Hs.push_back(std::move(H_o));
    rs.push_back(std::move(r_o));
  }
  for (const int id : to_erase)
    tracks_.erase(id);
  stats_.tracks_accepted = static_cast<int>(Hs.size());
  stats_.rows = static_cast<int>(rows);

  // 4. Stack and update (H spans the clone columns only)
  if (rows > 0) {
    Eigen::MatrixXd H(rows, dim() - kImuDim);
    Eigen::VectorXd r(rows);
    Eigen::Index row = 0;
    for (std::size_t k = 0; k < Hs.size(); ++k) {
      H.middleRows(row, Hs[k].rows()) = Hs[k];
      r.segment(row, rs[k].size()) = rs[k];
      row += Hs[k].rows();
    }
    applyUpdate(std::move(H), std::move(r));
  }

  // 5. Window management
  while (numClones() > params_.max_clones)
    marginalizeOldestClone();

  get_logger()->debug(
      "[MSCKF] clones={} tracks={} processed={} triangulated={} accepted={} rows={} nis_sum={:.2f} "
      "nis_dof={}",
      numClones(), tracks_.size(), stats_.tracks_processed, stats_.tracks_triangulated,
      stats_.tracks_accepted, stats_.rows, stats_.nis_sum, stats_.nis_dof);
}

// ---------------------------------------------------------------------------
bool SchmidtMsckf::trackResidual(const Track& track, Eigen::MatrixXd& H_o, Eigen::VectorXd& r_o) {
  // Observations whose clone is still in the window
  std::vector<msckf::Observation> obs;
  std::vector<int> idx;
  obs.reserve(track.size());
  idx.reserve(track.size());
  for (const auto& o : track) {
    const int k = cloneIndex(o.clone_id);
    if (k < 0) continue;
    obs.push_back({.T_wb = clones_[static_cast<std::size_t>(k)].T_wb, .z = o.z});
    idx.push_back(k);
  }
  if (static_cast<int>(obs.size()) < params_.min_track_length) return false;

  Eigen::Vector3d p_f;
  // Seed with the stereo point of the first in-window observation
  const auto first =
      std::ranges::find_if(track, [&](const TrackObs& o) { return cloneIndex(o.clone_id) >= 0; });
  if (!msckf::triangulate(cam_, obs, first->p_c, params_.triangulation, p_f)) return false;
  ++stats_.tracks_triangulated;

  // Jacobians over the k observing clones only (local columns 6i..6i+5).
  // The IMU columns of a clone measurement are always zero, and so are the
  // columns of clones that did not see the feature.
  const auto k = static_cast<Eigen::Index>(obs.size());
  const Eigen::Index m = 3 * k;
  Eigen::MatrixXd H_loc(m, kCloneDim * k);
  H_loc.setZero();
  Eigen::MatrixXd H_f(m, 3);
  Eigen::VectorXd r(m);
  for (Eigen::Index i = 0; i < k; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    Eigen::Vector3d ri;
    Eigen::Matrix<double, 3, 6> Hp;
    Eigen::Matrix3d Hf;
    if (!msckf::linearizeObservation(cam_, obs[ui].T_wb, p_f, obs[ui].z, ri, Hp, Hf)) return false;
    H_loc.block<3, 6>(3 * i, kCloneDim * i) = Hp;
    H_f.middleRows<3>(3 * i) = Hf;
    r.segment<3>(3 * i) = ri;
  }

  msckf::nullspaceProject(H_loc, H_f, r);

  // χ² gate with dof = m − 3, using the observing clones' block of P
  Eigen::MatrixXd P_loc(kCloneDim * k, kCloneDim * k);
  for (Eigen::Index i = 0; i < k; ++i) {
    const Eigen::Index ci = kImuDim + (kCloneDim * idx[static_cast<std::size_t>(i)]);
    for (Eigen::Index j = 0; j < k; ++j) {
      const Eigen::Index cj = kImuDim + (kCloneDim * idx[static_cast<std::size_t>(j)]);
      P_loc.block<kCloneDim, kCloneDim>(kCloneDim * i, kCloneDim * j) =
          P_.block<kCloneDim, kCloneDim>(ci, cj);
    }
  }
  const double sig2 = params_.sigma_pixel * params_.sigma_pixel;
  Eigen::MatrixXd S = H_loc * P_loc * H_loc.transpose();
  S.diagonal().array() += sig2;
  const double gamma = r.dot(S.ldlt().solve(r));
  const auto dof = static_cast<int>(r.size());
  if (!(gamma < msckf::chi2Quantile95(dof))) return false;
  stats_.nis_sum += gamma;
  stats_.nis_dof += dof;

  // Scatter into the clone columns of the full window
  H_o = Eigen::MatrixXd::Zero(r.size(), dim() - kImuDim);
  for (Eigen::Index i = 0; i < k; ++i) {
    H_o.middleCols<kCloneDim>(kCloneDim * idx[static_cast<std::size_t>(i)]) =
        H_loc.middleCols<kCloneDim>(kCloneDim * i);
  }
  r_o = std::move(r);
  return true;
}

// ---------------------------------------------------------------------------
// EKF update with isotropic pixel noise.  H spans the clone columns only
// (the IMU columns of a clone measurement are zero), so with C = clone block:
//   P Hᵀ = P[:, C] H_Cᵀ,   S = H_C P_CC H_Cᵀ + σ²I,   K = P Hᵀ S⁻¹
//   P ← P − K (P Hᵀ)ᵀ  then symmetrise.
// K is the optimal gain, for which this equals the Joseph form exactly; it
// needs one n×m×n product instead of three n³ ones.
// ---------------------------------------------------------------------------
void SchmidtMsckf::applyUpdate(Eigen::MatrixXd H, Eigen::VectorXd r) {
  msckf::compressMeasurement(H, r);
  const Eigen::Index nc = dim() - kImuDim;
  const double sig2 = params_.sigma_pixel * params_.sigma_pixel;

  const Eigen::MatrixXd PHt = P_.rightCols(nc) * H.transpose();  // n × m
  Eigen::MatrixXd S = H * PHt.bottomRows(nc);
  S.diagonal().array() += sig2;
  const Eigen::LLT<Eigen::MatrixXd> llt(S);
  if (llt.info() != Eigen::Success) {
    get_logger()->warn("[MSCKF] innovation covariance not positive definite; update skipped");
    return;
  }
  const Eigen::MatrixXd K = llt.solve(PHt.transpose()).transpose();  // n × m
  const Eigen::VectorXd dx = K * r;
  if (!dx.allFinite()) {
    get_logger()->warn("[MSCKF] non-finite correction; update skipped");
    return;
  }

  imu_.T_wb.translation() += dx.segment<3>(0);
  imu_.v += dx.segment<3>(3);
  imu_.T_wb.so3() = imu_.T_wb.so3() * Sophus::SO3d::exp(dx.segment<3>(6));
  imu_.b_g += dx.segment<3>(9);
  imu_.b_a += dx.segment<3>(12);
  for (int i = 0; i < numClones(); ++i) {
    const Eigen::Index c = kImuDim + (kCloneDim * i);
    auto& T = clones_[static_cast<std::size_t>(i)].T_wb;
    T.translation() += dx.segment<3>(c);
    T.so3() = T.so3() * Sophus::SO3d::exp(dx.segment<3>(c + 3));
  }

  P_.noalias() -= K * PHt.transpose();
  P_ = 0.5 * (P_ + P_.transpose()).eval();
}

// ---------------------------------------------------------------------------
// Marginalising a Gaussian = deleting its rows and columns.
// ---------------------------------------------------------------------------
void SchmidtMsckf::marginalizeOldestClone() {
  const Eigen::Index n = dim();
  const Eigen::Index keep = n - kImuDim - kCloneDim;  // clones after the oldest
  Eigen::MatrixXd P_new(n - kCloneDim, n - kCloneDim);
  P_new.topLeftCorner(kImuDim, kImuDim) = P_.topLeftCorner(kImuDim, kImuDim);
  P_new.topRightCorner(kImuDim, keep) = P_.topRightCorner(kImuDim, keep);
  P_new.bottomLeftCorner(keep, kImuDim) = P_.bottomLeftCorner(keep, kImuDim);
  P_new.bottomRightCorner(keep, keep) = P_.bottomRightCorner(keep, keep);
  P_ = std::move(P_new);
  const int removed_id = clones_.front().id;
  clones_.pop_front();

  // Drop observations made by the removed clone
  for (auto& [id, track] : tracks_) {
    std::erase_if(track, [&](const TrackObs& o) { return o.clone_id == removed_id; });
  }
  std::erase_if(tracks_, [](const auto& kv) { return kv.second.empty(); });
}

}  // namespace ekf_vio
