// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/camera_model.hpp"
#include "ekf_vio/imu_propagator.hpp"
#include "ekf_vio/msckf_math.hpp"
#include "ekf_vio/types.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ekf_vio {

// ===========================================================================
//  SchmidtMsckf — keyframe-window visual-inertial estimator (MSCKF) with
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
//    4. plan the window: judge the frame that leaves the two newest, and pick
//       the clones that leave the window this frame
//    5. process tracks that ended this frame, plus tracks seen by a keyframe
//       about to leave: triangulate, linearise, split by the QR of H_f,
//       χ²-gate the nullspace rows.  Live tracks fill free landmark slots by
//       delayed initialisation from the top QR rows.  Pairs of ordinary frames
//       about to leave give a residual of their own.
//    6. stack, QR-compress, one Schmidt update (K_L = 0)
//    7. marginalise the clones picked in step 4
//
//  Window = up to max_keyframes keyframes + the kRecentFrames newest frames.
//  Keyframes give the long baseline; the newest frames give a correction at
//  every frame, also when the camera stands still.  An ordinary frame leaves
//  together with the next one (a pair), so one more clone may be waiting.
//
//  First-estimate contract (FEJ++)
//  -------------------------------
//  N spans the four directions that stereo-inertial measurements cannot see: a global
//  translation (3 columns) and a rotation about gravity (1 column).  With ĝ = e_z, the
//  gravity axis, and rotations perturbed on the right, the rows of N per state block are
//
//    block                    rows of N [δp_glob | yaw]   first estimate x̄, held in
//    IMU p                    [ I | ĝ×p̄ ]                 imu_.first: the IMU state as last
//    IMU v                    [ 0 | ĝ×v̄ ]                   predicted, before any update; set
//    IMU θ                    [ 0 | R̄ᵀĝ ]                   at every predict step
//    IMU b_g, b_a, s_g        0                           none (see (*))
//    IMU intrinsics m_g, d_a  0                           none (see (*))
//    calibration (29)         0                           none: current estimates
//    clone (p_i, θ_i)         as IMU p, θ at T̄_i          Clone::pose.first, set at cloning
//                                                         from imu_.first
//    landmark p_f             [ I | ĝ×p̄_f ]               Landmark::point.first, the triangulated
//                                                         point the promotion linearised at
//    track feature p_f        [ I | ĝ×p_f ]               not stored: the local triangulation,
//                                                         used once and marginalised by the QR
//
//  Every Jacobian factor that multiplies a non-zero row of N is evaluated at the first
//  estimates x̄.  Then, exactly (up to rounding),
//    Φ_k N(x̄_k) = N(x̄_k+1)   at every predict step (ImuPropagator::applyFirstEstimates),
//    H N(x̄) = 0               for every stacked update row, after projection and compression,
//    A N(x̄) = N(x̄')          when a clone or a landmark is added, A the augmentation map,
//  and removing a state removes its rows of N.  The projection Jacobian J_π, the residual and
//  the calibration columns use current estimates: J_π multiplies from the left and the
//  calibration rows of N are zero, so the identities still hold.  A block with a zero row
//  needs no first estimate.  The test view (linearizationView, setLinearizationRecorder)
//  exposes x̄ and the matrices of each step so the identities are checked at every step.
//
//  (*) Beyond FEJ++: the bias, scale and intrinsics columns of Φ and Γ are evaluated at a
//  point held for the whole run (ImuPropagator::LinPoint, imu_lin_), which keeps the
//  constant-rate direction of bias against scale fixed.  It does not enter N.
//
//  A new state block needs a row in this table, an entry in StateBlock and a case in
//  unobservableDirections; that switch has no default, so the compiler asks for the case.
// ===========================================================================
class SchmidtMsckf {
 public:
  // A state value and its first estimate, the linearisation point of every Jacobian factor that
  // multiplies its rows of N (see the contract above).
  template <typename T>
  struct Estimate {
    T value;
    T first;
  };

  // State blocks in the order of P
  enum class StateBlock : std::uint8_t {
    kImu,            // p, v, θ, b_g, b_a, s_g (ERR_DIM)
    kImuIntrinsics,  // m_g, d_a, k_a (0 or IMU_INTRINSICS_DIM)
    kCalibration,    // camera rig and time offset (0 or msckf::kCalibDim)
    kClone,          // 6 per clone
    kLandmark,       // 3 per Schmidt landmark
  };
  static constexpr std::array<StateBlock, 5> kStateLayout = {
      StateBlock::kImu, StateBlock::kImuIntrinsics, StateBlock::kCalibration, StateBlock::kClone,
      StateBlock::kLandmark};
  // Online calibration of the camera rig and the camera-IMU time offset.  Each block has a mode:
  //   kFixed     the config value is a constant (no state; the default, today's behaviour);
  //   kConsider  a state with its prior: its uncertainty enters every innovation covariance,
  //              but the update never changes it (Schmidt, like the landmarks);
  //   kEstimate  a state corrected by the updates.
  // Calibration states have no process noise, so a direction the motion does not excite keeps
  // its prior.  If any block is not fixed, P holds all 29 calibration states after the IMU
  // block (fixed blocks then have zero variance); otherwise P keeps the layout without them.
  enum class CalibMode : std::uint8_t { kFixed, kConsider, kEstimate };
  struct CalibrationParams {
    CalibMode imu_extrinsics = CalibMode::kFixed;     // left camera ← IMU: θ_CI, p_CI
    CalibMode stereo_extrinsics = CalibMode::kFixed;  // right ← left: θ_S, p_S
    CalibMode time_offset = CalibMode::kFixed;        // t_d: image stamp + t_d = IMU time
    CalibMode intrinsics = CalibMode::kFixed;         // fx, fy, cx, cy of both cameras
    CalibMode distortion = CalibMode::kFixed;         // k1..k4 of both (fisheye only)
    // IMU intrinsics (stage 4): off-diagonal gyro m_g (6), lower-triangular accel d_a (6) and
    // the accel bias temperature slope k_a (3, stage 6).  Their 15 states sit between the IMU
    // block and the camera calibration block.  k_a only moves when the IMU readings carry a
    // temperature; without one its Jacobian columns are zero and it keeps its prior.
    CalibMode imu_intrinsics = CalibMode::kFixed;
    // Prior standard deviations
    double sigma_theta_ci = 5e-3;     // rad
    double sigma_p_ci = 3e-3;         // m
    double sigma_theta_s = 2e-3;      // rad
    double sigma_p_s = 5e-4;          // m
    double sigma_time_offset = 2e-3;  // s
    double sigma_focal_rel = 3e-3;    // relative to f
    double sigma_center = 1.0;        // px
    double sigma_distortion = 2e-3;
    double initial_time_offset = 0.0;    // t_d at the start [s]
    double sigma_gyro_misalign = 3e-3;   // off-diagonal entries of D_g
    double sigma_accel_scale = 5e-3;     // diagonal of D_a
    double sigma_accel_misalign = 3e-3;  // off-diagonal entries of D_a
    // Accel bias temperature slope k_a [m/s²/K]: 3 mg/K, three times the typical offset
    // temperature drift of a consumer MEMS accelerometer (BMI160 datasheet: ±1 mg/K).
    // 0 keeps k_a at zero (no temperature term).
    double sigma_accel_temp = 0.03;
    // Any camera calibration block (the 29 measurement states) not fixed
    [[nodiscard]] bool any() const {
      return imu_extrinsics != CalibMode::kFixed || stereo_extrinsics != CalibMode::kFixed ||
             time_offset != CalibMode::kFixed || intrinsics != CalibMode::kFixed ||
             distortion != CalibMode::kFixed;
    }
  };

  struct Params {
    ImuPropagator::NoiseParams imu;
    double sigma_pixel = 1.5;  // px, per component of [u_l, v_l, u_r, v_r]
    int max_keyframes = 5;     // keyframes in the window, besides the newest frames
    // A frame becomes a keyframe if any of these holds against the last keyframe
    double keyframe_min_overlap = 0.7;    // share of its features still tracked is below this
    double keyframe_min_parallax = 10.0;  // px, median parallax without rotation is above this
    double keyframe_max_interval = 1.0;   // s, it is older than this
    int min_track_length = 3;             // observations (from distinct clones) to use a track
    int max_landmarks = 20;               // Schmidt landmark cap M; 0 = MSCKF window only
    // A track that passes the χ² gate is still rejected if the RMS of its nullspace residual
    // is above this [px]; 0 = off.  The χ² gate uses sigma_pixel, which is several times the
    // tracker error, so it passes tracks that sit on occlusion edges (residual ~1 px).
    double gate_rms_px = 0.0;
    // A track whose point is farther than shift_gate_min_range [m] is rejected if its stereo depth
    // and the depth from the camera motion disagree: one common shift of its right observations
    // along the baseline is estimated and tested against shift_gate_sigmas standard deviations.
    // shift_gate_noise_px is the tracker error per observation in that test.  0 m = off.
    // For corners that are no point: a near edge crossing a far one (math doc §10.4).
    double shift_gate_min_range = 0.0;
    double shift_gate_sigmas = 2.0;
    double shift_gate_noise_px = 0.3;
    // Skip an update with fewer accepted residuals (tracks plus landmark observations) than this;
    // 0 = off.  With one or two residuals no other one can expose a wrong match or a moving point.
    // The tracks used up in a skipped update are lost: nothing is applied later.
    int min_update_tracks = 5;
    CalibrationParams calibration;
    msckf::TriangulationParams triangulation;
  };

  // Newest frames, always in the window
  static constexpr int kRecentFrames = 2;

  // Throws std::invalid_argument if min_track_length < 2, max_keyframes < 1,
  // max_landmarks < 0, sigma_pixel <= 0, gate_rms_px < 0, shift_gate_min_range < 0,
  // shift_gate_sigmas <= 0, shift_gate_noise_px <= 0, min_update_tracks < 0,
  // keyframe_min_overlap outside [0, 1], keyframe_min_parallax <= 0 or keyframe_max_interval <= 0.
  SchmidtMsckf(StereoRig rig, const Params& params);
  // Rectified pinhole pair (see StereoRig::rectified)
  SchmidtMsckf(const StereoCamera& cam, const Params& params);

  // Set the initial IMU state and its 18×18 covariance; clears the window.
  void initialize(const ImuState& x0, const ImuMat& P0);

  // Propagate with one IMU reading over dt [s] (see ImuPropagator).
  void predict(const ImuData& imu, double dt);

  // Process one stereo frame of tracked features (call after predicting to
  // the image time).
  void update(const std::vector<Feature>& features);

  [[nodiscard]] const ImuState& state() const { return imu_.value; }
  [[nodiscard]] const Eigen::MatrixXd& covariance() const { return P_; }
  [[nodiscard]] ImuMat imuCovariance() const { return P_.topLeftCorner<ERR_DIM, ERR_DIM>(); }
  [[nodiscard]] int numClones() const { return static_cast<int>(clones_.size()); }
  // Both throw std::out_of_range for an index outside [0, numClones()) or
  // [0, numLandmarks()) (a negative index wraps to a huge one).
  [[nodiscard]] Sophus::SE3d clonePose(int i) const {
    return clones_.at(static_cast<std::size_t>(i)).pose.value;
  }
  // Frame number of clone i (0 = first frame); increasing in i
  [[nodiscard]] int cloneId(int i) const { return clones_.at(static_cast<std::size_t>(i)).id; }
  [[nodiscard]] bool isKeyframe(int i) const {
    return clones_.at(static_cast<std::size_t>(i)).keyframe;
  }
  [[nodiscard]] int numKeyframes() const;
  // Time between the oldest and the newest clone [s]
  [[nodiscard]] double windowSpan() const {
    return clones_.empty() ? 0.0 : clones_.back().time - clones_.front().time;
  }
  [[nodiscard]] int numLandmarks() const { return static_cast<int>(landmarks_.size()); }
  [[nodiscard]] Eigen::Vector3d landmarkPosition(int j) const {
    return landmarks_.at(static_cast<std::size_t>(j)).point.value;
  }
  [[nodiscard]] Eigen::Matrix3d landmarkCovariance(int j) const {
    if (j < 0 || j >= numLandmarks())
      throw std::out_of_range("landmarkCovariance: no landmark " + std::to_string(j));
    return P_.block<3, 3>(landmarkCol(j), landmarkCol(j));
  }

  // Current calibration: the rig and the time offset (the config values while fixed)
  [[nodiscard]] const StereoRig& rig() const { return rig_; }
  [[nodiscard]] double timeOffset() const { return td_; }
  // The rig the filter started from (prior mean)
  [[nodiscard]] const StereoRig& priorRig() const { return rig0_; }
  // Number of calibration states in P (0 or msckf::kCalibDim)
  [[nodiscard]] int calibrationDim() const { return static_cast<int>(calib_dim_); }
  // IMU temperature that k_a is defined against [°C] (NaN before the first one)
  [[nodiscard]] double temperatureReference() const { return propagator_.temperatureReference(); }
  // IMU intrinsics: 0 or IMU_INTRINSICS_DIM states at columns ERR_DIM.., [m_g, d_a, k_a]
  static constexpr Eigen::Index kImuIntrinsicsStart = ERR_DIM;
  [[nodiscard]] int imuIntrinsicsDim() const { return static_cast<int>(imu_intr_dim_); }
  [[nodiscard]] Eigen::MatrixXd imuIntrinsicsCovariance() const {
    if (imu_intr_dim_ == 0) return Eigen::MatrixXd::Zero(IMU_INTRINSICS_DIM, IMU_INTRINSICS_DIM);
    return P_.block(kImuIntrinsicsStart, kImuIntrinsicsStart, imu_intr_dim_, imu_intr_dim_);
  }
  // Covariance of the calibration states (kCalibDim², zero if none are in P), in the order
  // [θ_CI, p_CI, θ_S, p_S, t_d, ξ₀, ξ₁]
  [[nodiscard]] Eigen::MatrixXd calibrationCovariance() const;
  // Calibration error state of the current estimate against the prior mean, same order
  [[nodiscard]] Eigen::VectorXd calibrationOffset() const;

  // Why the frame judged in the last update() became a keyframe; none set = it did not
  struct KeyframeReason {
    bool overlap = false;
    bool parallax = false;
    bool interval = false;
    [[nodiscard]] bool any() const { return overlap || parallax || interval; }
  };

  // Statistics of the last update(), for logging and tests
  struct UpdateStats {
    KeyframeReason keyframe;
    int tracks_processed = 0;  // tracks considered for an update
    int tracks_triangulated = 0;
    int tracks_accepted = 0;        // passed all gates
    int tracks_rms_rejected = 0;    // passed the χ² gate, failed the RMS gate
    int tracks_shift_rejected = 0;  // passed both, stereo and motion depth disagree
    int rows = 0;                   // residual rows before compression
    double nis_sum = 0.0;           // Σ γ over accepted tracks (normalised innovation²)
    int nis_dof = 0;                // Σ dof over accepted tracks; nis_sum/nis_dof ≈ 1 if consistent
    int landmarks_promoted = 0;
    // Largest ‖p_w − p_fej‖ [m] among them: how far the initial estimate is from
    // the point its Jacobians use.  Near 0 when the triangulation has converged.
    double max_promotion_gap = 0.0;
    int landmark_obs = 0;           // landmark observations this frame
    int landmark_obs_accepted = 0;  // passed the χ² gate
    int landmarks_removed = 0;      // lost or rejected this frame
    int pair_tracks_accepted = 0;   // residuals of pairs of leaving ordinary frames used
    // Fewer than min_update_tracks residuals passed the gates: none was applied (rows = 0).
    // The accepted counts and the NIS still describe them.
    bool update_skipped = false;
  };
  [[nodiscard]] const UpdateStats& lastStats() const { return stats_; }

  // What happened to one processed feature track in the last update()
  enum class TrackOutcome : std::uint8_t {
    kAccepted,             // used in the filter update
    kTooShort,             // fewer than min_track_length observations
    kTriangulationFailed,  // badly conditioned or does not fit one point
    kBehindCamera,         // triangulated point behind an observing camera
    kGateRejected,         // failed the χ², RMS or shift gate (see rms_rejected, shift_rejected)
  };
  struct TrackDiagnostic {
    int feature_id = 0;
    int observations = 0;
    TrackOutcome outcome = TrackOutcome::kTooShort;
    double gamma = 0.0;  // normalised innovation², 0 if the gate was not reached
    int dof = 0;
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();           // last observation (left image)
    Eigen::Vector2d residual = Eigen::Vector2d::Zero();        // its reprojection error, z − h [px]
    Eigen::Vector2d residual_right = Eigen::Vector2d::Zero();  // the same in the right image
    Eigen::Vector3d p_w = Eigen::Vector3d::Zero();             // triangulated point, if any
    double depth = 0.0;         // depth of p_w in the newest observing camera [m], if triangulated
    double rms = 0.0;           // RMS of the nullspace residual [px], 0 if not reached
    bool rms_rejected = false;  // passed the χ² gate, failed the RMS gate
    bool shift_rejected = false;  // passed both, failed the shift gate
    bool promoted = false;        // became a Schmidt landmark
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
    double gamma = 0.0;                                  // normalised innovation² (4 or 2 dof)
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();     // observation (left image)
    Eigen::Vector2d residual = Eigen::Vector2d::Zero();  // z − h before the update [px]
  };
  // Per-track and per-landmark diagnostics are off by default and do not affect the estimate.
  void setDiagnostics(bool enabled) { diagnostics_enabled_ = enabled; }
  [[nodiscard]] const std::vector<TrackDiagnostic>& lastDiagnostics() const { return diagnostics_; }
  [[nodiscard]] const std::vector<LandmarkDiagnostic>& lastLandmarkDiagnostics() const {
    return landmark_diagnostics_;
  }

  // ---- Cost of the first estimates (FEJ++ phase 2), diagnostics only ---------
  // With Ĥ the Jacobian at the current estimates and H the one the update used, ΔH = Ĥ − H.
  // The filter models r = H x̃ + n; to first order r = Ĥ x̃ + n, so ε = ΔH x̃ is unmodelled.
  //   ρ = tr(ΔH P ΔHᵀ) / tr(S)  over the rows the update used (track rows after the nullspace
  //   projection, landmark rows as they are): the share of the innovation covariance the
  //   unmodelled term would add, in expectation.
  // Off by default; computing it does not change the estimate.
  struct CloneGap {
    int clone_id = 0;
    double age = 0.0;  // [s] since cloning
    bool keyframe = false;
    double gap_p = 0.0;      // ‖p̂ − p̄‖ [m]
    double gap_theta = 0.0;  // ‖Log(R̄ᵀR̂)‖ [rad]
  };
  struct FejStats {
    std::vector<CloneGap> clones;        // before this update's correction
    double jump_p = 0.0;                 // ‖δp‖ of the IMU correction of this update [m]
    double jump_theta = 0.0;             // ‖δθ‖ [rad]
    std::vector<double> promotion_gaps;  // ‖p_new − p̄_f‖ per promoted landmark [m]
    // Σ variance of the unmodelled part ΔH_x x̃ + ΔH_f p̃ of the accepted track rows, p̃ the
    // triangulation error (docs/ekf_vio_math.md §10.7) [px²]
    double track_dhpdh = 0.0;
    double track_s = 0.0;  // Σ tr(S) over the same rows [px²]
    double landmark_dhpdh = 0.0;
    double landmark_s = 0.0;
    int track_rows = 0;
    int landmark_rows = 0;
    std::vector<double> landmark_dh_theta;  // ‖ΔH_θ‖ (Frobenius) per accepted landmark [px/rad]
    // With a truth (simulator): ε = ΔH x̃ with the true error, over the observation rows of the
    // accepted residuals before projection [px]
    bool has_eps = false;
    double eps_sq_sum = 0.0;
    int eps_rows = 0;
    // Per clone: ‖mean of ε of its left-image rows‖, the part all its features share [px]
    std::vector<std::pair<int, double>> eps_clone_mean;
    [[nodiscard]] double rhoTrack() const { return track_s > 0.0 ? track_dhpdh / track_s : 0.0; }
    [[nodiscard]] double rhoLandmark() const {
      return landmark_s > 0.0 ? landmark_dhpdh / landmark_s : 0.0;
    }
    [[nodiscard]] double epsRms() const {
      return eps_rows > 0 ? std::sqrt(eps_sq_sum / eps_rows) : 0.0;
    }
  };
  void setFejDiagnostics(bool enabled) { fej_enabled_ = enabled; }
  [[nodiscard]] const FejStats& lastFejStats() const { return fej_; }

  // Where the Jacobians are evaluated.  Diagnostic switches for phase 2 only, not a feature:
  //   kFirstEstimates  the filter (default)
  //   kLatest          current estimates everywhere (Φ integrated from the corrected state,
  //                    clones and landmarks at their values): no gap, but false yaw information
  //   kTruth           the true state (simulator): Φ, H, J_π and H_f at the truth; the residual
  //                    stays z − h(x̂).  The ideal filter, a bound for any remedy.
  // The bias, scale and intrinsics columns of Φ keep imu_lin_ in all modes (outside FEJ++).
  enum class JacobianPoint : std::uint8_t { kFirstEstimates, kLatest, kTruth };
  // The true state, for kTruth and for ε.  imu(t): the true IMU state at filter time t (s since
  // initialize()); point(id): the true world point of a feature, if known.
  struct Truth {
    std::function<ImuState(double)> imu;
    std::function<std::optional<Eigen::Vector3d>(int)> point;
  };
  // Throws std::invalid_argument for kTruth without a truth.
  void setDiagnosticJacobians(JacobianPoint point, Truth truth = {});

  // ---- Test view of the first-estimate contract ---------------------------
  // Current values and first estimates of every block with rows in N, and the sizes of the
  // blocks without, in the order of P.
  struct LinearizationView {
    Estimate<ImuState> imu;
    Eigen::Index imu_intrinsics_dim = 0;
    Eigen::Index calib_dim = 0;
    std::vector<Estimate<Sophus::SE3d>> clones;        // window order
    std::vector<Estimate<Eigen::Vector3d>> landmarks;  // landmark order
    [[nodiscard]] Eigen::Index dim() const;
  };
  [[nodiscard]] LinearizationView linearizationView() const;
  // N(x̄) at the first estimates of `view`, over the full state (view.dim() × 4); columns:
  // global translation x, y, z, then yaw about ĝ = e_z.
  [[nodiscard]] static Eigen::MatrixXd unobservableDirections(const LinearizationView& view);

  // One step of the filter as a linear map of the error state:
  //   kPredict  M = Φ (n × n), the full transition, IMU intrinsics columns included
  //   kAugment  M = A (n' × n): the error state after a clone or a landmark is added is
  //             A δx plus noise independent of δx
  //   kUpdate   M = H (m × n), the stacked rows of the update after projection and compression
  //   kRemove   M = the selection (n' × n) that deletes a clone or a landmark
  // The contract asks  M N(before) = N(after)  for kPredict, kAugment, kRemove and
  // M N(before) = 0 for kUpdate.
  struct LinearizationStep {
    enum class Kind : std::uint8_t { kPredict, kAugment, kUpdate, kRemove };
    Kind kind = Kind::kPredict;
    StateBlock block = StateBlock::kImu;  // kAugment, kRemove: the block added or removed
    bool keyframe = false;                // kRemove of a clone: it was a keyframe
    Eigen::MatrixXd M;
    LinearizationView before;
    LinearizationView after;
  };
  using LinearizationRecorder = std::function<void(const LinearizationStep&)>;
  // For tests only.  Empty (the default): nothing is formed and nothing is called.  The
  // recorder does not change the estimate.
  void setLinearizationRecorder(LinearizationRecorder recorder) { recorder_ = std::move(recorder); }

 private:
  struct Clone {
    int id = 0;                   // monotonically increasing frame id
    Estimate<Sophus::SE3d> pose;  // T_wb; first: the predicted pose at cloning
    double time = 0.0;            // [s] since initialize()
    bool keyframe = false;
    std::unordered_map<int, Eigen::Vector3d> points;  // feature id → stereo point p_c
  };
  struct TrackObs {
    int clone_id = 0;
    Eigen::Vector4d z;    // [u_l, v_l, u_r, v_r]
    bool stereo = true;   // false: left only, z.tail<2>() unused
    Eigen::Vector3d p_c;  // stereo-triangulated point (triangulation seed)
  };
  using Track = std::vector<TrackObs>;
  struct Landmark {
    int feature_id = 0;
    // value: p_w, fixed (Schmidt states are never corrected); first: the triangulated point
    // its initial Jacobians were evaluated at
    Estimate<Eigen::Vector3d> point;
  };
  // What the window management of one frame will do
  struct WindowPlan {
    int keyframe = -1;         // id of the keyframe to marginalise, −1 = none
    std::vector<int> regular;  // ids of the ordinary frames to marginalise
  };
  struct TrackTask {
    int feature_id = 0;
    bool live = false;  // still tracked, so it may become a landmark
  };
  // Nullspace residual of one track, over the calibration and clone columns
  // (rows × (calib_dim_ + 6N), the columns calib_start_ .. numActive() of P)
  struct FejTerms {  // this residual's share of FejStats (filled only if fej_enabled_)
    double dhpdh = 0.0;
    double s = 0.0;
    double dh_theta = 0.0;
    double eps_sq = 0.0;
    int eps_rows = 0;
    std::vector<std::pair<int, Eigen::Vector2d>> eps_left;  // clone id, ε of a left-image row pair
  };
  struct TrackResidual {
    Eigen::MatrixXd H_c;
    Eigen::VectorXd r;
    FejTerms fej;
  };
  // Residual of a landmark seen from the newest clone (4 rows, or 2 if left only)
  struct LandmarkResidual {
    int landmark = 0;
    Eigen::MatrixXd H_pose;   // on the newest clone (rows × 6)
    Eigen::MatrixXd H_f;      // on the landmark (rows × 3)
    Eigen::MatrixXd H_calib;  // on the calibration states (rows × calib_dim_)
    Eigen::VectorXd r;
    FejTerms fej;
  };

  [[nodiscard]] Eigen::Index dim() const { return P_.rows(); }
  [[nodiscard]] int cloneIndex(int clone_id) const;  // −1 if not in the window

  [[nodiscard]] Eigen::Index numActive() const;  // fixed_dim_ + 6N
  [[nodiscard]] Eigen::Index cloneCol(int i) const { return fixed_dim_ + (6 * Eigen::Index{i}); }
  void applyCalibrationCorrection(const Eigen::VectorXd& dc);
  [[nodiscard]] Eigen::Index landmarkCol(int j) const;  // first column of landmark j

  void augmentClone();

  // Keyframe selection and window management (clones_.back() is the current frame)
  [[nodiscard]] KeyframeReason judgeKeyframe(const Clone& frame, const Clone& last_keyframe) const;
  [[nodiscard]] int leastCovisibleKeyframe() const;  // clone id; never the newest keyframe
  WindowPlan planWindow();
  // Tracks to use now and the ids whose tracks end, sorted for reproducibility
  [[nodiscard]] std::pair<std::vector<TrackTask>, std::vector<int>> selectTracks(
      const std::unordered_set<int>& seen, const WindowPlan& plan);
  // The part of each remaining track seen by at least two of the leaving ordinary frames
  [[nodiscard]] std::vector<std::pair<int, Track>> pairTracks(
      const std::vector<int>& used, const std::vector<int>& regular) const;
  void marginalizeClone(int clone_id);

  // Nullspace residual of one track (clone columns); false if rejected.  With
  // promote, a track that passes is also added as a Schmidt landmark.
  // diag receives the outcome.
  bool trackResidual(const Track& track, int min_observations, bool promote, TrackResidual& res,
                     TrackDiagnostic& diag);
  // Residual of landmark j seen from the newest clone; false if rejected.
  // diag receives the outcome.
  bool landmarkResidual(int j, const Eigen::Vector4d& z, bool stereo, LandmarkResidual& res,
                        LandmarkDiagnostic& diag);
  void applyUpdate(const std::vector<TrackResidual>& tracks,
                   const std::vector<LandmarkResidual>& landmarks);
  // Insert a block of `size` states at `pos` with cross-covariance rows C
  // (size × n_old) and diagonal block D.
  void insertBlock(Eigen::Index pos, const Eigen::MatrixXd& C, const Eigen::MatrixXd& D);
  void removeBlock(Eigen::Index pos, Eigen::Index size);
  void removeLandmark(int j);

  StereoRig rig_;
  StereoRig rig0_;                      // prior mean
  double td_ = 0.0;                     // camera-IMU time offset t_d [s]
  Eigen::Index imu_intr_dim_ = 0;       // IMU intrinsics states in P: 0 or IMU_INTRINSICS_DIM
  Eigen::Index calib_start_ = ERR_DIM;  // first column of the camera calibration block
  Eigen::Index calib_dim_ = 0;          // calibration states in P: 0 or kCalibDim
  Eigen::Index fixed_dim_ = ERR_DIM;    // IMU block + IMU intrinsics + calibration block
  bool imu_intr_active_ = false;        // IMU intrinsics corrected by updates (estimate mode)
  std::vector<bool> calib_active_;      // per calibration state: corrected by updates
  bool calib_consider_ = false;         // any calibration state in consider mode
  Eigen::Vector3d omega_ = Eigen::Vector3d::Zero();  // mean corrected body rate, last kOmegaWindow
  static constexpr double kOmegaWindow = 0.04;       // s
  std::deque<std::pair<double, Eigen::Vector3d>> omega_hist_;  // (dt, rate)
  Eigen::Vector3d omega_sum_ = Eigen::Vector3d::Zero();
  double omega_span_ = 0.0;
  Params params_;
  ImuPropagator propagator_;

  // value: the estimate; first: the IMU state as last predicted, before any update
  Estimate<ImuState> imu_;
  // First estimates of the bias and intrinsics columns of Φ and Γ (see ImuPropagator::LinPoint)
  ImuPropagator::LinPoint imu_lin_;
  std::deque<Clone> clones_;
  Eigen::MatrixXd P_;
  std::unordered_map<int, Track> tracks_;
  std::vector<Landmark> landmarks_;
  std::unordered_map<int, int> landmark_of_feature_;  // feature id → landmark index
  int next_clone_id_ = 0;
  double time_ = 0.0;  // [s] since initialize()
  UpdateStats stats_;
  bool diagnostics_enabled_ = false;
  std::vector<TrackDiagnostic> diagnostics_;
  std::vector<LandmarkDiagnostic> landmark_diagnostics_;
  LinearizationRecorder recorder_;
  bool fej_enabled_ = false;
  FejStats fej_;
  JacobianPoint jacobians_ = JacobianPoint::kFirstEstimates;
  Truth truth_;
  ImuPropagator truth_propagator_;  // Φ at the truth (kTruth only)
  // Linearise one observation for the update (see JacobianPoint); r is always z − h(x̂).
  // feature_id < 0: no true point (only kTruth needs one).
  bool linearizeFor(const Clone& clone, const Eigen::Vector3d& p, const Eigen::Vector3d& p_first,
                    int feature_id, const Eigen::Vector4d& z, bool stereo, Eigen::VectorXd& r,
                    Eigen::MatrixXd& H_pose, Eigen::MatrixXd& H_f, Eigen::MatrixXd* H_calib) const;
  // ΔH = Ĥ − H of one observation, and ε = ΔH x̃ with a truth
  struct FejObservation {
    Eigen::MatrixXd dH_pose, dH_f, dH_calib;
    bool has_eps = false;
    Eigen::VectorXd eps;
  };
  bool fejObservation(const Clone& clone, const Eigen::Vector3d& p, const Eigen::Vector4d& z,
                      bool stereo, const Eigen::MatrixXd& H_pose, const Eigen::MatrixXd& H_f,
                      const Eigen::MatrixXd* H_calib, const std::optional<Eigen::Vector3d>& p_true,
                      FejObservation& out) const;
  // Error of a clone against the truth, [δp; δθ] (kTruth/ε only)
  [[nodiscard]] Eigen::Matrix<double, 6, 1> cloneError(const Clone& clone) const;
  void record(LinearizationStep::Kind kind, StateBlock block, Eigen::MatrixXd M,
              LinearizationView before, bool keyframe = false) const;
};

}  // namespace ekf_vio
