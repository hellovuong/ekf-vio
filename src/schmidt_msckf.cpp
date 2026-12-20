// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/schmidt_msckf.hpp"

#include "ekf_vio/logging.hpp"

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
    : SchmidtMsckf(StereoRig::rectified(cam.fx, cam.fy, cam.cx, cam.cy, cam.baseline, cam.T_cam_imu),
                   params) {}

SchmidtMsckf::SchmidtMsckf(StereoRig rig, const Params& params)
    : rig_(std::move(rig)), params_(params), propagator_(params.imu) {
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
  P_ = Eigen::MatrixXd::Identity(kImuDim, kImuDim) * 1e-6;
}

void SchmidtMsckf::initialize(const ImuState& x0, const ImuMat& P0) {
  imu_ = x0;
  imu_fej_ = x0;
  b_g_first_ = x0.b_g;
  s_g_first_ = x0.s_g;
  P_ = P0;
  clones_.clear();
  tracks_.clear();
  landmarks_.clear();
  landmark_of_feature_.clear();
  propagator_.reset();
  time_ = 0.0;
}

int SchmidtMsckf::numKeyframes() const {
  return static_cast<int>(std::ranges::count_if(clones_, &Clone::keyframe));
}

Eigen::Index SchmidtMsckf::numActive() const {
  return kImuDim + (kCloneDim * static_cast<Eigen::Index>(clones_.size()));
}

Eigen::Index SchmidtMsckf::landmarkCol(int j) const {
  return numActive() + (kLandmarkDim * j);
}

// ---------------------------------------------------------------------------
// Predict: IMU block and its cross-covariance with clones and landmarks,
// which are static.
// ---------------------------------------------------------------------------
void SchmidtMsckf::predict(const ImuData& imu, double dt) {
  ImuPropagator::Transition tr = propagator_.propagate(imu_, imu, dt, b_g_first_, s_g_first_);
  ImuPropagator::applyFirstEstimates(tr.Phi, imu_fej_, imu_, dt);
  imu_fej_ = imu_;
  time_ += dt;
  const Eigen::Index n = dim();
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
  removeBlock(landmarkCol(j), kLandmarkDim);
  landmark_of_feature_.erase(landmarks_[static_cast<std::size_t>(j)].feature_id);
  landmarks_.erase(landmarks_.begin() + j);
  for (auto& [id, k] : landmark_of_feature_) {
    if (k > j) --k;
  }
  ++stats_.landmarks_removed;
}

// ---------------------------------------------------------------------------
// Stochastic cloning.  The clone equals the current pose, so with the
// selector J (6×n) picking [δp, δθ] out of the IMU block:
//   P ← [[P, P Jᵀ], [J P, J P Jᵀ]]
// The new clone goes after the existing clones, before the landmarks.
// ---------------------------------------------------------------------------
void SchmidtMsckf::augmentClone() {
  const Eigen::Index n = dim();
  Eigen::MatrixXd JP(kCloneDim, n);
  JP.topRows<3>() = P_.middleRows<3>(0);     // δp
  JP.bottomRows<3>() = P_.middleRows<3>(6);  // δθ
  Eigen::Matrix<double, kCloneDim, kCloneDim> JPJt;
  JPJt.leftCols<3>() = JP.middleCols<3>(0);
  JPJt.rightCols<3>() = JP.middleCols<3>(6);
  insertBlock(numActive(), JP, JPJt);
  clones_.push_back({.id = next_clone_id_++,
                     .T_wb = imu_.T_wb,
                     .T_fej = imu_fej_.T_wb,
                     .time = time_,
                     .keyframe = clones_.empty(),  // the first frame anchors the window
                     .points = {}});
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
  const Sophus::SE3d T_ab = (frame.T_wb * T_bc).inverse() * (last_keyframe.T_wb * T_bc);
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
  WindowPlan plan;
  const int older = numClones() - kRecentFrames;  // clones that are not among the newest
  if (older >= 1) {
    Clone& frame = clones_[static_cast<std::size_t>(older - 1)];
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
    const Clone& c = clones_[static_cast<std::size_t>(i)];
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
  stats_ = UpdateStats{};
  diagnostics_.clear();
  landmark_diagnostics_.clear();
  augmentClone();
  const int current_id = clones_.back().id;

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
      landmark_obs.push_back({f.id, z, f.stereo});
    } else {
      tracks_[f.id].push_back({.clone_id = current_id, .z = z, .stereo = f.stereo, .p_c = f.p_c});
    }
  }

  // 2. Marginalise landmarks the tracker lost (ids are not reused)
  for (int j = numLandmarks() - 1; j >= 0; --j) {
    if (!seen.contains(landmarks_[static_cast<std::size_t>(j)].feature_id)) removeLandmark(j);
  }

  // 3. Window and tracks to process
  for (const auto& f : features)
    clones_.back().points.emplace(f.id, f.p_c);
  const WindowPlan plan = planWindow();
  const auto [tasks, ended] = selectTracks(seen, plan);

  // 4. Residuals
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
  for (const auto& [id, part] : pairTracks(ended, plan.regular))
    process(id, part, 2, false);
  // Landmarks promoted above already used this frame's observation in their
  // track; the landmark observations below are of older landmarks only.
  for (const int id : ended)
    tracks_.erase(id);
  stats_.tracks_accepted = static_cast<int>(track_res.size());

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
      "triangulated={} accepted={} rms_rejected={} "
      "promoted={} max_gap={:.2e} lm_obs={} lm_acc={} lm_removed={} rows={} nis_sum={:.2f} "
      "nis_dof={}",
      numClones(), numKeyframes(), windowSpan(), numLandmarks(), tracks_.size(),
      stats_.tracks_processed, stats_.tracks_triangulated, stats_.tracks_accepted,
      stats_.tracks_rms_rejected, stats_.landmarks_promoted, stats_.max_promotion_gap, stats_.landmark_obs,
      stats_.landmark_obs_accepted, stats_.landmarks_removed, stats_.rows, stats_.nis_sum,
      stats_.nis_dof);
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
  // Observations whose clone is still in the window
  std::vector<msckf::RigObservation> obs;
  std::vector<int> idx;
  obs.reserve(track.size());
  idx.reserve(track.size());
  for (const auto& o : track) {
    const int k = cloneIndex(o.clone_id);
    if (k < 0) continue;
    obs.push_back({.T_wb = clones_[static_cast<std::size_t>(k)].T_wb, .z = o.z, .stereo = o.stereo});
    idx.push_back(k);
  }
  if (std::cmp_less(obs.size(), min_observations)) return false;

  diag.outcome = TrackOutcome::kTriangulationFailed;
  Eigen::Vector3d p_f;
  // Seed with the stereo point of the first in-window observation
  const auto first =
      std::ranges::find_if(track, [&](const TrackObs& o) { return cloneIndex(o.clone_id) >= 0; });
  if (!msckf::triangulateRig(rig_, obs, first->p_c, params_.triangulation, p_f)) return false;
  ++stats_.tracks_triangulated;
  diag.p_w = p_f;
  {
    const Clone& newest = clones_[static_cast<std::size_t>(idx.back())];
    diag.depth = (rig_.T_c0_i * (newest.T_wb.inverse() * p_f)).z();
  }
  diag.outcome = TrackOutcome::kBehindCamera;

  // Jacobians over the k observing clones only (local columns 6i..6i+5).
  // The IMU columns of a clone measurement are always zero, and so are the
  // columns of clones that did not see the feature.
  const auto k = static_cast<Eigen::Index>(obs.size());
  Eigen::Index m = 0;
  for (const auto& o : obs)
    m += msckf::observationRows(o.stereo);
  Eigen::MatrixXd H_loc = Eigen::MatrixXd::Zero(m, kCloneDim * k);
  Eigen::MatrixXd H_f(m, 3);
  Eigen::VectorXd r(m);
  Eigen::Index row = 0;
  Eigen::Index last_row = 0;
  for (Eigen::Index i = 0; i < k; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    Eigen::VectorXd ri;
    Eigen::MatrixXd Hp;
    Eigen::MatrixXd Hf;
    const Clone& c = clones_[static_cast<std::size_t>(idx[ui])];
    if (!msckf::linearizeRig(rig_, c.T_wb, p_f, c.T_fej, p_f, obs[ui].z, obs[ui].stereo, ri, Hp,
                             Hf, nullptr)) {
      return false;
    }
    const Eigen::Index n_i = ri.size();
    H_loc.block(row, kCloneDim * i, n_i, kCloneDim) = Hp;
    H_f.middleRows(row, n_i) = Hf;
    r.segment(row, n_i) = ri;
    last_row = row;
    row += n_i;
  }
  diag.residual = r.segment<2>(last_row);  // newest observation, before the projection
  if (obs.back().stereo) diag.residual_right = r.segment<2>(last_row + 2);

  const msckf::FeatureSplit top = msckf::splitFeature(H_loc, H_f, r);

  // Rows of P for the observing clones (6k × n)
  Eigen::MatrixXd P_rows(kCloneDim * k, dim());
  for (Eigen::Index i = 0; i < k; ++i) {
    P_rows.middleRows<kCloneDim>(kCloneDim * i) =
        P_.middleRows<kCloneDim>(kImuDim + (kCloneDim * idx[static_cast<std::size_t>(i)]));
  }
  // Their block of P (6k × 6k)
  Eigen::MatrixXd P_loc(kCloneDim * k, kCloneDim * k);
  for (Eigen::Index j = 0; j < k; ++j) {
    P_loc.middleCols<kCloneDim>(kCloneDim * j) =
        P_rows.middleCols<kCloneDim>(kImuDim + (kCloneDim * idx[static_cast<std::size_t>(j)]));
  }

  // χ² gate on the nullspace rows, dof = m − 3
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
  diag.outcome = TrackOutcome::kAccepted;
  stats_.nis_sum += gamma;
  stats_.nis_dof += dof;

  // Scatter into the clone columns of the full window
  const Eigen::Index nc = kCloneDim * numClones();
  res.H_c = Eigen::MatrixXd::Zero(r.size(), nc);
  for (Eigen::Index i = 0; i < k; ++i) {
    res.H_c.middleCols<kCloneDim>(kCloneDim * idx[static_cast<std::size_t>(i)]) =
        H_loc.middleCols<kCloneDim>(kCloneDim * i);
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
      insertBlock(dim(), P_fx, P_ff);
      landmark_of_feature_[diag.feature_id] = numLandmarks();
      landmarks_.push_back({.feature_id = diag.feature_id, .p_w = p_new, .p_fej = p_f});
      ++stats_.landmarks_promoted;
      diag.promoted = true;
      stats_.max_promotion_gap = std::max(stats_.max_promotion_gap, (p_new - p_f).norm());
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
  const int c = numClones() - 1;
  const Landmark& lm = landmarks_[static_cast<std::size_t>(j)];
  const Clone& clone = clones_.back();
  Eigen::VectorXd r;
  Eigen::MatrixXd Hp;
  Eigen::MatrixXd Hf;
  if (!msckf::linearizeRig(rig_, clone.T_wb, lm.p_w, clone.T_fej, lm.p_fej, z, stereo, r, Hp, Hf,
                           nullptr)) {
    return false;
  }

  diag.residual = r.head<2>();

  // Gate with the 9×9 block of P over [π_N, f_j]
  const Eigen::Index cc = kImuDim + (kCloneDim * c);
  const Eigen::Index lc = landmarkCol(j);
  Eigen::Matrix<double, 9, 9> Pb;
  Pb.topLeftCorner<6, 6>() = P_.block<6, 6>(cc, cc);
  Pb.topRightCorner<6, 3>() = P_.block<6, 3>(cc, lc);
  Pb.bottomLeftCorner<3, 6>() = P_.block<3, 6>(lc, cc);
  Pb.bottomRightCorner<3, 3>() = P_.block<3, 3>(lc, lc);
  Eigen::MatrixXd Hb(r.size(), 9);
  Hb << Hp, Hf;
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
  const Eigen::Index n = dim();
  const Eigen::Index nc = kCloneDim * numClones();
  const double sig2 = params_.sigma_pixel * params_.sigma_pixel;

  // Track block
  Eigen::Index rt = 0;
  for (const auto& t : tracks)
    rt += t.r.size();
  Eigen::MatrixXd H_t(rt, nc);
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
  const Eigen::Index cc = kImuDim + nc - kCloneDim;  // newest clone column

  // P Hᵀ  (n × m)
  Eigen::MatrixXd PHt(n, m);
  PHt.leftCols(rt).noalias() = P_.middleCols(kImuDim, nc) * H_t.transpose();
  for (Eigen::Index l = 0; l < nl; ++l) {
    const auto& L = landmarks[static_cast<std::size_t>(l)];
    PHt.middleCols(lrow[static_cast<std::size_t>(l)], L.r.size()).noalias() =
        (P_.middleCols<kCloneDim>(cc) * L.H_pose.transpose()) +
        (P_.middleCols<kLandmarkDim>(landmarkCol(L.landmark)) * L.H_f.transpose());
  }

  // S = H (P Hᵀ) + σ²I, row block by row block
  Eigen::MatrixXd S(m, m);
  S.topRows(rt).noalias() = H_t * PHt.middleRows(kImuDim, nc);
  for (Eigen::Index l = 0; l < nl; ++l) {
    const auto& L = landmarks[static_cast<std::size_t>(l)];
    S.middleRows(lrow[static_cast<std::size_t>(l)], L.r.size()).noalias() =
        (L.H_pose * PHt.middleRows<kCloneDim>(cc)) +
        (L.H_f * PHt.middleRows<kLandmarkDim>(landmarkCol(L.landmark)));
  }
  S = 0.5 * (S + S.transpose()).eval();
  S.diagonal().array() += sig2;

  Eigen::VectorXd r(m);
  r.head(rt) = r_t;
  for (std::size_t l = 0; l < landmarks.size(); ++l)
    r.segment(lrow[l], landmarks[l].r.size()) = landmarks[l].r;

  Eigen::VectorXd dx;
  if (!msckf::schmidtUpdate(P_, numActive(), PHt, S, r, dx)) {
    get_logger()->warn("[MSCKF] update skipped (S not positive definite or non-finite correction)");
    return;
  }

  imu_.T_wb.translation() += dx.segment<3>(0);
  imu_.v += dx.segment<3>(3);
  imu_.T_wb.so3() = imu_.T_wb.so3() * Sophus::SO3d::exp(dx.segment<3>(6));
  imu_.b_g += dx.segment<3>(9);
  imu_.b_a += dx.segment<3>(12);
  imu_.s_g += dx.segment<3>(15);
  for (int i = 0; i < numClones(); ++i) {
    const Eigen::Index c = kImuDim + (kCloneDim * i);
    auto& T = clones_[static_cast<std::size_t>(i)].T_wb;
    T.translation() += dx.segment<3>(c);
    T.so3() = T.so3() * Sophus::SO3d::exp(dx.segment<3>(c + 3));
  }
  // Landmarks: K_L = 0, their means stay where they were initialised.
}

// ---------------------------------------------------------------------------
void SchmidtMsckf::marginalizeClone(int clone_id) {
  const int i = cloneIndex(clone_id);
  if (i < 0) return;
  removeBlock(kImuDim + (kCloneDim * i), kCloneDim);
  clones_.erase(clones_.begin() + i);

  // Drop observations made by the removed clone
  for (auto& [id, track] : tracks_) {
    std::erase_if(track, [&](const TrackObs& o) { return o.clone_id == clone_id; });
  }
  std::erase_if(tracks_, [](const auto& kv) { return kv.second.empty(); });
}

}  // namespace ekf_vio
