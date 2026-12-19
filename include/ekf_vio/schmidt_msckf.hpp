// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/imu_propagator.hpp"
#include "ekf_vio/msckf_math.hpp"
#include "ekf_vio/types.hpp"

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  SchmidtMsckf — sliding-window visual-inertial estimator (MSCKF) with
//  Schmidt ("consider") landmarks.
//
//  State:  x = [x_I; π_1 … π_N; f_1 … f_M]
//    x_I = [p, v, R, b_g, b_a, s_g]      error state 18 (see types.hpp)
//    π_i = (p_i, R_i) cloned IMU poses,  error state [δp_i; δθ_i] (6 each)
//    f_j = world point of a long-lived feature, error state δp_f (3 each)
//  Active states A = [x_I; π] are corrected; landmarks L are consider states
//  with Kalman gain 0.  Covariance P is (18 + 6N + 3M)².
//
//  Per IMU sample  (predict):
//    x_I ← RK4 mechanisation;  P_II ← Φ P_II Φᵀ + Q_d;  P_I,· ← Φ P_I,·
//
//  Per image  (update):
//    1. clone the current pose:  P ← [[P, P Jᵀ], [J P, J P Jᵀ]]
//    2. sort observations: features that are landmarks give a 3-row residual
//       against the new clone; the rest are appended to feature tracks
//    3. marginalise landmarks that were not seen (delete rows/columns)
//    4. process tracks that ended this frame, plus tracks seen by the clone
//       about to leave the window: triangulate, linearise, split by the QR of
//       H_f, χ²-gate the nullspace rows.  A track that is still being tracked
//       when its oldest clone leaves is promoted to a landmark (if under the
//       cap) by delayed initialisation from the top QR rows.
//    5. stack, QR-compress, one Schmidt update (K_L = 0)
//    6. marginalise the oldest clone if the window is over size
// ===========================================================================
class SchmidtMsckf {
 public:
  struct Params {
    ImuPropagator::NoiseParams imu;
    double sigma_pixel = 1.5;  // px, per component of [u_l, v_l, u_r]
    int max_clones = 11;       // sliding-window size N
    int min_track_length = 3;  // observations (from distinct clones) to use a track
    int max_landmarks = 20;    // Schmidt landmark cap M; 0 = MSCKF window only
    msckf::TriangulationParams triangulation;
  };

  // Throws std::invalid_argument if min_track_length < 2, max_clones < 2,
  // max_landmarks < 0 or sigma_pixel <= 0.
  SchmidtMsckf(StereoCamera cam, const Params& params);

  // Set the initial IMU state and its 18×18 covariance; clears the window.
  void initialize(const ImuState& x0, const ImuMat& P0);

  // Propagate with one IMU reading over dt [s] (see ImuPropagator).
  void predict(const ImuData& imu, double dt);

  // Process one stereo frame of tracked features (call after predicting to
  // the image time).
  void update(const std::vector<Feature>& features);

  [[nodiscard]] const ImuState& state() const { return imu_; }
  [[nodiscard]] const Eigen::MatrixXd& covariance() const { return P_; }
  [[nodiscard]] ImuMat imuCovariance() const { return P_.topLeftCorner<ERR_DIM, ERR_DIM>(); }
  [[nodiscard]] int numClones() const { return static_cast<int>(clones_.size()); }
  // Both throw std::out_of_range for an index outside [0, numClones()) or
  // [0, numLandmarks()) (a negative index wraps to a huge one).
  [[nodiscard]] Sophus::SE3d clonePose(int i) const {
    return clones_.at(static_cast<std::size_t>(i)).T_wb;
  }
  [[nodiscard]] int numLandmarks() const { return static_cast<int>(landmarks_.size()); }
  [[nodiscard]] Eigen::Vector3d landmarkPosition(int j) const {
    return landmarks_.at(static_cast<std::size_t>(j)).p_w;
  }

  // Statistics of the last update(), for logging and tests
  struct UpdateStats {
    int tracks_processed = 0;  // tracks considered for an update
    int tracks_triangulated = 0;
    int tracks_accepted = 0;  // passed the χ² gate
    int rows = 0;             // residual rows before compression
    double nis_sum = 0.0;     // Σ γ over accepted tracks (normalised innovation²)
    int nis_dof = 0;          // Σ dof over accepted tracks; nis_sum/nis_dof ≈ 1 if consistent
    int landmarks_promoted = 0;
    // Largest ‖p_w − p_fej‖ [m] among them: how far the initial estimate is from
    // the point its Jacobians use.  Near 0 when the triangulation has converged.
    double max_promotion_gap = 0.0;
    int landmark_obs = 0;           // landmark observations this frame
    int landmark_obs_accepted = 0;  // passed the χ² gate
    int landmarks_removed = 0;      // lost or rejected this frame
  };
  [[nodiscard]] const UpdateStats& lastStats() const { return stats_; }

  // What happened to one finished feature track in the last update()
  enum class TrackOutcome : std::uint8_t {
    kAccepted,             // used in the filter update
    kTooShort,             // fewer than min_track_length observations
    kTriangulationFailed,  // badly conditioned or does not fit one point
    kBehindCamera,         // triangulated point behind an observing camera
    kGateRejected,         // failed the χ² gate
  };
  struct TrackDiagnostic {
    int feature_id = 0;
    int observations = 0;
    TrackOutcome outcome = TrackOutcome::kTooShort;
    double gamma = 0.0;  // normalised innovation², 0 if the gate was not reached
    int dof = 0;
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();     // last observation (left image)
    Eigen::Vector2d residual = Eigen::Vector2d::Zero();  // its reprojection error, z − h [px]
    Eigen::Vector3d p_w = Eigen::Vector3d::Zero();       // triangulated point, if any
    bool promoted = false;                               // became a Schmidt landmark
  };
  // What happened to one landmark observation in the last update()
  enum class LandmarkOutcome : std::uint8_t {
    kAccepted,      // used in the filter update
    kBehindCamera,  // landmark behind the camera; landmark dropped
    kGateRejected,  // failed the χ² gate; landmark dropped
  };
  struct LandmarkDiagnostic {
    int feature_id = 0;
    LandmarkOutcome outcome = LandmarkOutcome::kBehindCamera;
    double gamma = 0.0;                                  // normalised innovation² (3 dof)
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();     // observation (left image)
    Eigen::Vector2d residual = Eigen::Vector2d::Zero();  // z − h before the update [px]
  };
  // Per-track and per-landmark diagnostics are off by default and do not affect the estimate.
  void setDiagnostics(bool enabled) { diagnostics_enabled_ = enabled; }
  [[nodiscard]] const std::vector<TrackDiagnostic>& lastDiagnostics() const { return diagnostics_; }
  [[nodiscard]] const std::vector<LandmarkDiagnostic>& lastLandmarkDiagnostics() const {
    return landmark_diagnostics_;
  }

 private:
  struct Clone {
    int id = 0;  // monotonically increasing frame id
    Sophus::SE3d T_wb;
    Sophus::SE3d T_fej;  // first estimate, the linearisation point of its Jacobians
  };
  struct TrackObs {
    int clone_id = 0;
    Eigen::Vector3d z;    // [u_l, v_l, u_r]
    Eigen::Vector3d p_c;  // stereo-triangulated point (triangulation seed)
  };
  using Track = std::vector<TrackObs>;
  struct Landmark {
    int feature_id = 0;
    Eigen::Vector3d p_w;    // fixed: Schmidt states are never corrected
    Eigen::Vector3d p_fej;  // point its initial Jacobians were evaluated at
  };
  // Nullspace residual of one track, over the clone columns (rows × 6N)
  struct TrackResidual {
    Eigen::MatrixXd H_c;
    Eigen::VectorXd r;
  };
  // 3-row residual of a landmark seen from the newest clone
  struct LandmarkResidual {
    int landmark = 0;
    Eigen::Matrix<double, 3, 6> H_pose;  // on the newest clone
    Eigen::Matrix3d H_f;                 // on the landmark
    Eigen::Vector3d r;
  };

  [[nodiscard]] Eigen::Index dim() const { return P_.rows(); }
  [[nodiscard]] int cloneIndex(int clone_id) const;  // −1 if not in the window

  [[nodiscard]] Eigen::Index numActive() const;         // 18 + 6N
  [[nodiscard]] Eigen::Index landmarkCol(int j) const;  // first column of landmark j

  void augmentClone();
  // Nullspace residual of one track (clone columns); false if rejected.  With
  // promote, a track that passes is also added as a Schmidt landmark.
  // diag receives the outcome.
  bool trackResidual(const Track& track, int feature_id, bool promote, TrackResidual& res,
                     TrackDiagnostic& diag);
  // 3-row residual of landmark j seen from the newest clone; false if rejected.
  // diag receives the outcome.
  bool landmarkResidual(int j, const Eigen::Vector3d& z, LandmarkResidual& res,
                        LandmarkDiagnostic& diag);
  void applyUpdate(const std::vector<TrackResidual>& tracks,
                   const std::vector<LandmarkResidual>& landmarks);
  // Insert a block of `size` states at `pos` with cross-covariance rows C
  // (size × n_old) and diagonal block D.
  void insertBlock(Eigen::Index pos, const Eigen::MatrixXd& C, const Eigen::MatrixXd& D);
  void removeBlock(Eigen::Index pos, Eigen::Index size);
  void removeLandmark(int j);
  void marginalizeOldestClone();

  StereoCamera cam_;
  Params params_;
  ImuPropagator propagator_;

  ImuState imu_;
  ImuState imu_fej_;  // IMU state as last predicted, before any update
  // Initial gyro bias and scale, the fixed linearisation point of their columns in Φ
  Eigen::Vector3d b_g_first_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d s_g_first_ = Eigen::Vector3d::Zero();
  std::deque<Clone> clones_;
  Eigen::MatrixXd P_;
  std::unordered_map<int, Track> tracks_;
  std::vector<Landmark> landmarks_;
  std::unordered_map<int, int> landmark_of_feature_;  // feature id → landmark index
  int next_clone_id_ = 0;
  UpdateStats stats_;
  bool diagnostics_enabled_ = false;
  std::vector<TrackDiagnostic> diagnostics_;
  std::vector<LandmarkDiagnostic> landmark_diagnostics_;
};

}  // namespace ekf_vio
