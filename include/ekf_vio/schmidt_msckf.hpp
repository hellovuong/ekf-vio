// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/imu_propagator.hpp"
#include "ekf_vio/msckf_math.hpp"
#include "ekf_vio/types.hpp"

#include <deque>
#include <unordered_map>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  SchmidtMsckf — sliding-window visual-inertial estimator (MSCKF).
//
//  State:  x = [x_I; π_1 … π_N]
//    x_I = [p, v, R, b_g, b_a]           error state 15 (see types.hpp)
//    π_i = (p_i, R_i) cloned IMU poses,  error state [δp_i; δθ_i] (6 each)
//  Covariance P is (15 + 6N)².
//
//  Per IMU sample  (predict):
//    x_I ← RK4 mechanisation;  P_II ← Φ P_II Φᵀ + Q_d;  P_IC ← Φ P_IC
//
//  Per image  (update):
//    1. clone the current pose:  P ← [[P, P Jᵀ], [J P, J P Jᵀ]]
//    2. append observations to feature tracks (feature id → observations)
//    3. process tracks that ended this frame, plus tracks seen by the clone
//       about to leave the window: triangulate, linearise, project onto the
//       left nullspace of H_f, χ²-gate
//    4. stack, QR-compress, one EKF update of IMU state and all clones
//    5. marginalise the oldest clone if the window is over size
//
//  "Schmidt" landmarks (long tracks kept as consider states) are added in a
//  later phase; this class currently runs the MSCKF window alone.
// ===========================================================================
class SchmidtMsckf {
 public:
  struct Params {
    ImuPropagator::NoiseParams imu;
    double sigma_pixel = 1.5;  // px, per component of [u_l, v_l, u_r]
    int max_clones = 11;       // sliding-window size N
    int min_track_length = 3;  // observations (from distinct clones) to use a track
    msckf::TriangulationParams triangulation;
  };

  // Throws std::invalid_argument if min_track_length < 2, max_clones < 2 or
  // sigma_pixel <= 0.
  SchmidtMsckf(StereoCamera cam, const Params& params);

  // Set the initial IMU state and its 15×15 covariance; clears the window.
  void initialize(const ImuState& x0, const Mat15& P0);

  // Propagate with one IMU reading over dt [s] (see ImuPropagator).
  void predict(const ImuData& imu, double dt);

  // Process one stereo frame of tracked features (call after predicting to
  // the image time).
  void update(const std::vector<Feature>& features);

  [[nodiscard]] const ImuState& state() const { return imu_; }
  [[nodiscard]] const Eigen::MatrixXd& covariance() const { return P_; }
  [[nodiscard]] Mat15 imuCovariance() const { return P_.topLeftCorner<15, 15>(); }
  [[nodiscard]] int numClones() const { return static_cast<int>(clones_.size()); }
  [[nodiscard]] Sophus::SE3d clonePose(int i) const {
    return clones_[static_cast<std::size_t>(i)].T_wb;
  }

  // Statistics of the last update(), for logging and tests
  struct UpdateStats {
    int tracks_processed = 0;  // tracks considered for an update
    int tracks_triangulated = 0;
    int tracks_accepted = 0;  // passed the χ² gate
    int rows = 0;             // residual rows before compression
    double nis_sum = 0.0;     // Σ γ over accepted tracks (normalised innovation²)
    int nis_dof = 0;          // Σ dof over accepted tracks; nis_sum/nis_dof ≈ 1 if consistent
  };
  [[nodiscard]] const UpdateStats& lastStats() const { return stats_; }

 private:
  struct Clone {
    int id = 0;  // monotonically increasing frame id
    Sophus::SE3d T_wb;
  };
  struct TrackObs {
    int clone_id = 0;
    Eigen::Vector3d z;    // [u_l, v_l, u_r]
    Eigen::Vector3d p_c;  // stereo-triangulated point (triangulation seed)
  };
  using Track = std::vector<TrackObs>;

  [[nodiscard]] Eigen::Index dim() const { return P_.rows(); }
  [[nodiscard]] int cloneIndex(int clone_id) const;  // −1 if not in the window

  void augmentClone();
  // Build the nullspace-projected residual of one track; false if rejected.
  bool trackResidual(const Track& track, Eigen::MatrixXd& H_o, Eigen::VectorXd& r_o);
  void applyUpdate(Eigen::MatrixXd H, Eigen::VectorXd r);
  void marginalizeOldestClone();

  StereoCamera cam_;
  Params params_;
  ImuPropagator propagator_;

  ImuState imu_;
  std::deque<Clone> clones_;
  Eigen::MatrixXd P_;
  std::unordered_map<int, Track> tracks_;
  int next_clone_id_ = 0;
  UpdateStats stats_;
};

}  // namespace ekf_vio
