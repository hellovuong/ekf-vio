# EKF Visual-Inertial Odometry

[![CI](https://github.com/hellovuong/ekf-vio/actions/workflows/ci.yml/badge.svg)](https://github.com/hellovuong/ekf-vio/actions/workflows/ci.yml)
[![codecov](https://codecov.io/github/hellovuong/ekf-vio/graph/badge.svg?token=D3YZ4MI6M4)](https://codecov.io/github/hellovuong/ekf-vio)

---

## Table of Contents

- [Demo](#demo)
- [Architecture](#architecture)
- [Benchmarks](#benchmarks)
- [State Vector](#state-vector)
- [Mathematics](#mathematics)
  - [Predict Step — RK4 IMU Integration](#predict-step--rk4-imu-integration)
  - [Update Step — MSCKF](#update-step-msckf-stereo-reprojection)
- [Feature Tracker](#feature-tracker)
- [File Layout](#file-layout)
- [Dependencies](#dependencies)
- [Building](#building)
  - [Native (macOS / Linux) with Conan](#native-macos--linux-with-conan)
  - [Docker](#docker)
- [Running](#running)
  - [EuRoC Runner](#euroc-runner-tested-with-v1_01_easy)
  - [Profiling](#profiling)
  - [Rerun Visualization](#rerun-visualization)
  - [Process Monitor](#process-monitor)
  - [Evaluation](#evaluation)
- [Testing](#testing)
- [Tuning Guide](#tuning-guide)
- [Development](#development)
- [Known Limitations & Next Steps](#known-limitations--next-steps)
- [License](#license)

---

## Demo

[![Watch the video](https://img.youtube.com/vi/1o1soGQvovo/maxresdefault.jpg)](https://youtu.be/1o1soGQvovo)

---

A filter-based visual-inertial odometry system for a **stereo camera + 6-DOF IMU** rig,
built on a single estimator: a **Schmidt-MSCKF** (multi-state constraint Kalman filter
over a window of keyframes and the newest frames, plus Schmidt "consider" landmarks for features
that outlive the window),
written in modern C++23 with Eigen, Sophus, OpenCV and spdlog, with
[Rerun](https://rerun.io) for visualization. It has no ROS dependency and
builds natively on macOS and Linux; Conan manages the C++ dependencies.

Includes a standalone **keyframe-based stereo VO** pipeline and offline
evaluation tools for the [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets).

---

## Architecture

```
IMU ─────┐
         ▼
     [Sequencer] ── orders IMU and frames by exposure time (image stamp + t̂_d)
         │
         ├──► [IMU PREDICT] @ ~200 Hz   (biases, gyro scale, IMU intrinsics)
         │
stereo ──┴──► [StereoRectifier]* ──► [StereoTracker] ──► tracked features
images        (*EuRoC only)               │  fisheye: guided left-to-right
                                          │  matching on the epipolar curve
                                          ▼  of the estimated rig
                [MSCKF UPDATE] ◄──────────┘
                (keyframe window, Schmidt landmarks,
                 optional online calibration)
                      │
                      ▼
                pose → euroc_traj.csv, calibration.yaml, Rerun
```

---

## Benchmarks

Standalone `euroc_runner` (Release, single thread, no visualisation), initialised from
ground truth, evaluated with `scripts/evaluate_euroc.py` (RPE over 10 frames).

### Accuracy — Schmidt-MSCKF vs the former EKF

| Sequence | Estimator | ATE RMSE | RPE trans | RPE rot |
|---|---|---|---|---|
| V1_01_easy | former EKF (RK4) | 0.622 m | 0.056 m | 0.245° |
| V1_01_easy | **Schmidt-MSCKF** | **0.076 m** | **0.026 m** | 0.271° |
| V1_02_medium | former EKF (RK4) | 0.316 m | 0.039 m | 0.098° |
| V1_02_medium | **Schmidt-MSCKF** | **0.117 m** | **0.027 m** | 0.284° |

Schmidt landmarks (phase 2), averaged over five start offsets (0, 5, 10, 15, 20 s),
because a single run moves ATE by ±30 %:

| Sequence | Landmark cap | ATE RMSE | RPE trans | RPE rot |
|---|---|---|---|---|
| V1_01_easy | 0 (window only) | 0.065 m | 0.0275 m | 0.272° |
| V1_01_easy | **20 (default)** | 0.070 m | **0.0260 m** | **0.261°** |
| V1_01_easy | 50 | 0.075 m | 0.0253 m | 0.257° |
| V1_02_medium | 0 (window only) | 0.113 m | 0.0282 m | 0.266° |
| V1_02_medium | **20 (default)** | 0.110 m | **0.0269 m** | **0.244°** |
| V1_02_medium | 50 | 0.118 m | 0.0263 m | 0.233° |

Landmarks improve the short-horizon error but not ATE: the tracker cannot re-identify a
feature once lost, so a landmark lives only about 1.7 s beyond the window.

The former EKF's rotation RPE equals pure gyro integration with the ground-truth gyro
bias (0.227° and 0.104° on the same pairs): its visual update barely moved the attitude.
The MSCKF's extra short-horizon rotation error comes from its visual corrections. The
visual noise is not white: mean NIS per degree of freedom is 0.12–0.14 at σ = 1.5 px, yet
σ = 0.6–0.8 px diverges on V1_01, which points to heavy-tailed, time-correlated tracking
errors rather than a wrong noise level.

### Runtime — per-stage breakdown (V1_01_easy, cloud VM)

| Stage | ms / frame |
|---|---|
| Stereo rectification | 1.7 ms |
| Feature tracking (LK + RANSAC + triangulation) | 6.0 ms |
| MSCKF update (11 clones, ≤ 20 landmarks) | 3.3 ms |
| **Total** | **11 ms (90 Hz)** |

Without landmarks the update takes 2.5 ms.

These numbers are from the former window of the 11 newest frames. On an Apple-silicon Mac
the update takes 0.47 ms per frame with the keyframe window and took 0.76 ms before (TUM-VI rooms 1–3).

The former EKF update cost 0.26 ms on a faster desktop (total 1.96 ms there); the stage
shares above are the comparable figure.

### TUM-VI — comparison with published filter-based VIO

ATE RMSE in metres on the 20 indoor sequences, without loop closure. Our columns are `main` at `b4e0015`
with `config/tumvi_room.yaml` and `initialization.mode: auto` (no ground truth at the start), stereo at
512 px, one deterministic run per sequence. The other columns are copied from the papers. That commit had
no accelerometer temperature term; the current config turns it on, with no measurable change (ATE ratio
on / off 1.01, 95 % interval 0.91–1.12).

| Sequence | Ours, SE(3) | Ours, yaw-only | OpenVIO [1] | OpenVINS [2] | KSF [2] | SchurVINS [3] | Voxel-SVIO [4] | SP-VINS(O) [4] | Sphere-VIO [5] | ROVIO [6] |
|---|---|---|---|---|---|---|---|---|---|---|
| room1 | 0.046 | 0.046 | 0.034 | 0.06 | 0.05 | 0.048 | 0.07 | 0.05 | 0.043 | 0.16 |
| room2 | 0.043 | 0.043 | 0.041 | 0.07 | 0.07 | 0.160 | 0.07 | 0.07 | 0.190 | 0.33 |
| room3 | 0.056 | 0.057 | 0.064 | 0.08 | 0.07 | 0.066 | 0.06 | 0.07 | 0.118 | 0.15 |
| room4 | 0.021 | 0.022 | 0.028 | 0.04 | 0.04 | 0.049 | 0.05 | 0.03 | 0.031 | 0.09 |
| room5 | 0.067 | 0.068 | 0.068 | 0.08 | 0.10 | 0.054 | 0.09 | 0.07 | 0.066 | 0.12 |
| room6 | 0.028 | 0.028 | 0.049 | 0.04 | 0.03 | 0.021 | 0.04 | 0.02 | 0.063 | 0.05 |
| corridor1 | 0.133 | 0.163 | 0.241 | 0.47 | 0.79 | 0.329 | 0.29 | 0.19 | 0.247 | 0.47 |
| corridor2 | 0.157 | 0.204 | 0.341 | 1.07 | 0.46 | 0.285 | 0.22 | 0.58 | 0.135 | 0.75 |
| corridor3 | 0.336 | 0.375 | 0.381 | 0.47 | 0.74 | 0.555 | 0.26 | 0.34 | 0.373 | 0.85 |
| corridor4 | 0.075 | 0.091 | 0.121 | 0.41 | 0.12 | 0.162 | 0.07 | 0.08 | 0.192 | 0.13 |
| corridor5 | 0.366 | 0.378 | 0.262 | 0.32 | 0.42 | 0.274 | 0.25 | 0.24 | 0.213 | 2.09 |
| slides1 | 0.305 | 0.305 | 0.325 | 0.84 | 1.26 |  |  |  |  | 13.73 |
| slides2 | 0.753 | 0.756 | 0.496 | 1.08 | 1.34 |  |  |  |  | 0.81 |
| slides3 | 2.142 | 2.149 | 1.149 | 1.66 | 2.86 |  |  |  |  | 4.68 |
| magistrale1 | 0.923 | 0.946 | 2.441 | 3.40 | 1.73 |  |  |  |  | 4.52 |
| magistrale2 | 2.318 | 2.319 | 1.230 | 2.40 | 10.18 |  |  |  |  | 13.43 |
| magistrale3 | 0.903 | 0.904 | 2.354 | 2.32 | 1.09 |  |  |  |  | 14.80 |
| magistrale4 | 1.525 | 1.535 | 2.311 | 3.50 | 8.10 |  |  |  |  | 39.73 |
| magistrale5 | 0.608 | 0.609 | 1.392 | 2.98 | 1.81 |  |  |  |  | 3.47 |
| magistrale6 | 0.626 | 0.648 | 2.084 | 1.86 | 2.10 |  |  |  |  | diverged |

"Ours, yaw-only" aligns yaw and translation instead of the full rotation; compare it with [2], which
does the same. [1], [5] and [6] use SE(3); [3] and [4] do not state their alignment. [1] and [6] state
512 px input, the others do not state it. An empty cell was not reported.

Ratio of our ATE to theirs, as a geometric mean over the shared sequences (below 1: ours is lower), with a
95 % bootstrap interval over sequences. [2] is compared with our yaw-only column, the rest with SE(3):

| Published filter (stereo) | Sequences | Ratio | Ours lower on |
|---|---|---|---|
| KSF [2] | 20 | 0.50 (0.40–0.62) | 20 |
| OpenVINS [2] | 20 | 0.51 (0.40–0.65) | 18 |
| SchurVINS [3] | 11 | 0.67 (0.49–0.91) | 8 |
| Sphere-VIO [5] | 11 | 0.68 (0.48–0.93) | 7 |
| Voxel-SVIO [4] | 11 | 0.77 (0.62–0.96) | 8 |
| OpenVIO [1] | 20 | 0.78 (0.62–0.98) | 14 |
| SP-VINS(O) [4] | 11 | 0.82 (0.62–1.04) | 9 |

The error is about half that of OpenVINS. The lead over OpenVIO is not established: this config was
chosen on TUM-VI, and on the eight long indoor sequences left out of the last tuning the ratio is 0.72 with an
interval of 0.48–1.12. Slides are the weak spot (1.38 times OpenVIO's error). The intervals do not
cover run-to-run spread: changing only the start moved single sequences by up to 43 %.

Sources: [1] [OpenVIO, Table IV](https://arxiv.org/abs/2610.41671) ·
[2] [KSF, Table XII](https://arxiv.org/abs/2012.15170) (also the source of the OpenVINS column) ·
[3] [SchurVINS, Table 2](https://openaccess.thecvf.com/content/CVPR2024/papers/Fan_SchurVINS_Schur_Complement-Based_Lightweight_Visual_Inertial_Navigation_System_CVPR_2024_paper.pdf) ·
[4] [SP-VINS, Table II](https://arxiv.org/abs/2511.18756) (it quotes Voxel-SVIO) ·
[5] [Sphere-VIO, Table II](https://arxiv.org/abs/2606.29910) ·
[6] [TUM VI benchmark, Table IV](https://arxiv.org/abs/1804.06120)

### TUM-VI — refitted right camera

With the dataset's calibration the left-right disparity is off by an amount that depends on the image
column, up to 0.13 px. `config/tumvi_refit.yaml` is `config/tumvi_room.yaml` with a refitted right camera
(vertical centre −0.27 px, focal length −0.03 % / −0.08 %, distortion) and left-right rotation. ATE ratio, refitted over
dataset calibration, geometric mean with 95 % bootstrap interval, `initialization.mode: auto`, one run each,
accelerometer temperature term on in both:

| | Sequences | Ratio | Better on |
|---|---|---|---|
| Rooms | 6 | 0.77 (0.70–0.85) | 6 |
| Corridors | 5 | 1.05 (0.72–1.51) | 2 |
| Slides | 3 | 0.81 (0.31–1.72) | 2 |
| Magistrales | 6 | 0.68 (0.36–1.06) | 5 |
| All | 20 | 0.81 (0.63–1.00) | 15 |

- The fit uses slides 1–3 and magistrales 1, 4 and 6. Each of these was tested with a fit that leaves it
  out; the shipped file uses all six. The other 14 sequences alone give 0.82 (0.59–1.06), so
  outside the fit the gain is established for the rooms only.
- Corridors 1 (0.152 to 0.280 m), 4 (0.075 to 0.083 m) and 5 (0.192 to 0.277 m), slides 1 (0.327 to 0.564 m) and
  magistrale 3 (0.601 to 0.843 m) get worse.
- The dataset's calibration-board recordings mostly show the same direction but a smaller shift, so the exact values
  are not confirmed independently.
- The fit uses TUM-VI's own images and ground truth. The comparison with published systems above therefore keeps
  the dataset's calibration.

### TUM-VI — sensor model

These runs predate the frontend work (grid detection, predicted stereo matches) and start from ground
truth; the current numbers are in the table above.

512 px input, `config/tumvi_room.yaml`, one run per sequence from the first frame, ATE in metres.
"Before" is the filter before the sensor-model work, on rectified images (3-row stereo, no track RMS
gate, no IMU intrinsics). The other rows run on the raw fisheye images.

| | room1 | room2 | room3 | room4 | room5 | room6 | magistrale 2 |
|---|---|---|---|---|---|---|---|
| Before (rectified) | 0.152 | 0.118 | 0.061 | 0.070 | 0.136 | 0.077 | 12.06 |
| Fisheye, camera calibration fixed | 0.077 | 0.059 | 0.094 | 0.034 | 0.114 | 0.034 | 2.25 |
| **Fisheye, camera-IMU, left-right and time offset estimated (shipped)** | 0.079 | 0.054 | 0.093 | 0.032 | 0.110 | 0.037 | 3.27 |

Estimating the extrinsics and the time offset helps rooms 2, 3, 4 and 5 by up to 8 % and costs
rooms 1 and 6, and magistrale 2 gets worse (2.25 → 3.27 m). Room 3 is worse than before the
sensor-model work. Single runs on magistrale 2 vary by more than 1 m between nearly identical
settings or start frames, so its numbers rank configurations only roughly. Details and the analysis are in the [Mathematical Reference](docs/ekf_vio_math.md), sections 13–16.

---

## State Vector

The IMU part is a **19-dimensional nominal state** with an **18-dimensional error state**:

| Variable | Symbol | Dim | Description |
|---|---|---|---|
| Position | `p` | 3 | World frame (ENU) |
| Velocity | `v` | 3 | World frame |
| Orientation | `q` | 4 | Quaternion, world←body |
| Gyro bias | `b_g` | 3 | Body frame |
| Accel bias | `b_a` | 3 | Body frame |
| Gyro scale correction | `s_g` | 3 | Per axis |

The **error state** δx ∈ ℝ¹⁸ uses a rotation-vector for orientation error
(SO(3) parameterisation via Sophus), shrinking the quaternion's 4 DOF down to 3.

Optional states, each set in the `calibration:` block of the config as `fixed` (default),
`consider` (its uncertainty is accounted for, its value not changed) or `estimate`:

| Variable | Symbol | Dim | Config key |
|---|---|---|---|
| Gyro misalignment, accel scale and misalignment, accel bias temperature slope | `m_g`, `d_a`, `k_a` | 6 + 6 + 3 | `imu_intrinsics` |
| Left camera ← IMU | `θ_CI`, `p_CI` | 3 + 3 | `imu_extrinsics` |
| Right camera ← left camera | `θ_S`, `p_S` | 3 + 3 | `stereo_extrinsics` |
| Camera-IMU time offset | `t_d` | 1 | `time_offset` |
| fx, fy, cx, cy of each camera | `ξ₀`, `ξ₁` | 4 + 4 | `intrinsics` |
| k1..k4 of each camera (fisheye) | `ξ₀`, `ξ₁` | 4 + 4 | `distortion` |

The covariance holds `[IMU 18 | IMU intrinsics 15 | camera calibration 29 | clones 6N | landmarks 3M]`,
where the IMU-intrinsics block is left out when it is `fixed`, and the camera-calibration block when all
five of its blocks are `fixed`. `config/tumvi_room.yaml` estimates the IMU intrinsics, both camera
extrinsics and the time offset, and keeps the camera intrinsics and distortion at the dataset
calibration. `config/euroc.yaml` keeps all of them fixed.

The right camera ← IMU transform is not a separate state: it is the composition
`T_C1_I = T_C1_C0 · T_C0_I`, so the three sensors stay one rigid body whatever the filter estimates.

---

## Mathematics

### Predict Step — RK4 IMU Integration

The IMU drives the filter at ~200 Hz.  Corrected inputs:

```
ω_c = (I + D_g)(ω_meas − b_g),   D_g = diag(s_g) + offdiag(m_g)   (angular velocity)
a_c = (I + D_a)(a_meas − b_a − ΔT k_a),   D_a lower triangular (d_a)   (specific force)
```

`ΔT` is the IMU temperature change since the first reading, read from the optional
`mav0/imu0/temperature.csv` (TUM-VI: `scripts/tumvi_temperature.py` takes it from the raw
recordings). Without the file, or with `calibration.sigma_accel_temp: 0`, the term is off.

With the IMU intrinsics `fixed` (zero), this is `ω_c = (1 + s_g) ∘ (ω_meas − b_g)` and `a_c = a_meas − b_a`.
Gravity is `imu.gravity` (default 9.81 m/s², TUM-VI 9.8077).

Continuous-time kinematics (nominal state):

```
ṗ = v
v̇ = R_wb · a_c + g        (specific force rotated to world + gravity)
Ṙ = R_wb · [ω_c]×         (rotation ODE on SO(3))
ḃ_g = 0,  ḃ_a = 0         (random-walk biases, driven by noise only)
ṡ_g = 0                   (random-walk gyro scale, driven by noise only)
ṁ_g = 0,  ḋ_a = 0         (constant IMU intrinsics)
```

**4th-order Runge-Kutta** integrates the nominal state (p, v, R), the
error-state transition matrix Φ, and the discrete noise matrix Q_d
simultaneously as a single coupled ODE system.  After one IMU interval dt:

```
P_new = Φ · P_old · Φᵀ + Q_d
```

The IMU intrinsics enter through `Γ = ∂x/∂(m_g, d_a)`, integrated with Φ in the same RK4 stages,
so `[δx; δk]` propagates with `[[Φ, Γ], [0, I]]`.

Rotation is integrated exactly on SO(3) via the matrix exponential — no
small-angle approximation.  This gives O(dt⁵) local truncation error on
the state and O(dt⁴) on the covariance, which is more than adequate at 200 Hz.

See the [Mathematical Reference](docs/ekf_vio_math.md#4-predict--full-rk4-integration)
for the complete derivation including the Lyapunov noise ODE, bracketed IMU
interpolation, and all four RK4 stage evaluations.

---

### Update Step (MSCKF, Stereo Reprojection)

Each stereo frame the filter **clones** the current IMU pose into a window of up to 5
keyframes plus the 2 newest frames (state 18 + 6N). A frame that leaves the newest two becomes a
keyframe when the view changed (< 70 % of the last keyframe's features still tracked), when the
parallax without rotation exceeds 10 px, or after 1 s. A feature track is used once it ends, or
when a keyframe that has seen it is about to be marginalised. Frames that do not become keyframes are used in pairs before they leave
([math](docs/ekf_vio_math.md), section 9):

1. **Triangulate** the feature from all in-window observations (inverse-depth Gauss-Newton
   anchored at the first observation).
2. **Linearise** each observation `z = [u_l, v_l, u_r, v_r]` (4 rows; 2 for a feature seen by the
   left camera only), with `π₀`, `π₁` the camera models (pinhole or equidistant fisheye):
   ```
   p_C0 = R_CI Rᵀ(p_f − p) + p_CI,   p_C1 = R_S p_C0 + p_S
   [u_l, v_l] = π₀(p_C0),   [u_r, v_r] = π₁(p_C1)
   r ≈ H_x δx + H_f δp_f + H_c δc + n          (H_c: calibration columns, if estimated)
   ```
3. **Nullspace projection**: multiply by the left nullspace of `H_f` (Householder QR) so the
   feature error drops out: `r_o = H_o δx + n_o`.
4. **χ² gate** (95 %) on `r_oᵀ (H_o P H_oᵀ + σ²I)⁻¹ r_o`, then an optional **RMS gate**
   (`gate_rms_px`) that rejects a track whose residual RMS `‖r_o‖/√dof` is above a pixel threshold.
5. Stack all accepted tracks, **QR-compress** to at most `dim(x)` rows, then a standard
   Kalman update over the clone columns (`P ← P − K·HP`); orientation is corrected on the right, `R ← R · Exp(δθ)`.
6. **Marginalise** the keyframe that shares the fewest features with the current view when there are
   more than 5, and the used ordinary frames (delete their rows and columns).

The MSCKF update is equivalent to adding the feature to the state, updating, and
marginalising it (unit-tested), but its cost does not grow with the number of features.

**Schmidt landmarks.** While there is room (up to `max_landmarks`), live tracks are promoted to
landmarks, longest first. The QR of `H_f` splits its rows into 3
that define the landmark (`P_fx = −R_f⁻¹H₁P`, `P_ff = R_f⁻¹(H₁PH₁ᵀ + σ²I)R_f⁻ᵀ`) and the
nullspace rows used as a normal update, so no measurement is used twice. Later
observations give a 4-row residual against the newest clone. Landmarks are *consider*
states: their Kalman gain is forced to 0, so their mean never moves, and the covariance
uses the Joseph form for that gain (`P_AA −= K_A S K_Aᵀ`, `P_AL −= K_A (HP)_L`,
`P_LL` unchanged). The filter stays consistent while the landmark block costs nothing to
update. A landmark is marginalised when the tracker loses it or its residual fails the gate.

---

## Feature Tracker

The `StereoTracker` uses:
1. **FAST** corner detection for new features on a **grid** (`tracker.grid`): every frame adds the
   best corner of each empty 24 px cell (FAST threshold 7, so weak texture too), ranked by the
   Shi-Tomasi score, at most 2 per cell and 8 px apart
2. **Lucas-Kanade** optical flow for temporal tracking (left_prev → left_curr). With the
   **motion prior** (`tracker.motion_prior`, on by default) the runner predicts the left camera's
   motion from the filter state and the IMU readings up to the new exposure, and each feature's
   flow starts at its predicted pixel `π(R b + λ t)` (`b` its ray, `λ` its inverse range), with a
   15 px window and one pyramid level above the base instead of 21 px and three. A track whose
   patches in the two frames do not match (`min_flow_zncc`) is dropped
3. **Stereo matching** left_curr → right_curr:
   - rectified pinhole input (EuRoC): ZNCC search along the same row with parabolic sub-pixel peak,
     then a 2-D Lucas-Kanade refinement that also gives `v_r`;
   - fisheye input (TUM-VI): the **guided matcher** searches along the epipolar curve
     `c(λ) = π₁(R_S b + λ p_S)` of the filter's current left-right transform, refines with 2-D LK,
     and gates the distance from the curve by `max(1 px, 3σ)` from the filter's covariance of that
     transform. Features without a right match are kept as left-only observations. A tracked
     feature with a range starts the refinement at the curve point of its range predicted to the
     new frame, without the search; one without a right match searches again every
     `stereo_retry_interval` frames.
4. **Outlier rejection**: essential-matrix RANSAC (on normalised rays for the fisheye), or, with
   the motion prior, a gate on the angle between a track's new ray and the epipolar arc that the
   predicted motion allows (`motion_prior.gate`), tightened by cos²θ towards the fisheye edge,
   which down-weights edge tracks. TUM-VI uses the gate, EuRoC RANSAC. See the
   [Mathematical Reference](docs/ekf_vio_math.md), sections 17-19
5. **Triangulation** for 3-D initialisation (rectified formula, or the matcher's range on the ray)

---

## File Layout

```
ekf-vio/
├── include/ekf_vio/
│   ├── types.hpp              # ImuState, ImuData, Feature, StereoCamera structs
│   ├── math_utils.hpp         # skew(), rotationToVertical(), Huber loss
│   ├── imu_propagator.hpp     # RK4 IMU propagation (state, Φ, Γ, Q_d), IMU intrinsics
│   ├── camera_model.hpp       # Pinhole and equidistant fisheye models, StereoRig
│   ├── msckf_math.hpp         # Rig projection and Jacobians, triangulation, nullspace projection
│   ├── sequencer.hpp          # Orders IMU samples and frames by exposure time (time offset)
│   ├── guided_matcher.hpp     # Left-to-right matching along the epipolar curve
│   ├── motion_prior.hpp       # IMU mean prediction and the epipolar-arc gate for the tracker
│   ├── schmidt_msckf.hpp      # SchmidtMsckf estimator (clones, Schmidt landmarks, update)
│   ├── stereo_tracker.hpp     # LK tracking, triangulation, RANSAC
│   ├── stereo_rectifier.hpp   # Stereo rectification from calibration config
│   ├── euroc_reader.hpp       # EuRoC MAV dataset reader
│   ├── config.hpp             # YAML config, read into the parameter structs of the classes
│   ├── profiler.hpp           # Profiling blocks (easy_profiler), empty if built without it
│   └── logging.hpp            # Thin spdlog wrapper
├── src/
│   ├── config.cpp
│   ├── imu_propagator.cpp
│   ├── camera_model.cpp
│   ├── guided_matcher.cpp
│   ├── motion_prior.cpp
│   ├── msckf_math.cpp
│   ├── schmidt_msckf.cpp
│   ├── stereo_tracker.cpp     # LK tracking, triangulation, RANSAC
│   ├── stereo_rectifier.cpp   # OpenCV stereo rectification
│   └── euroc_reader.cpp       # CSV parsing + timeline merge
├── app/
│   ├── euroc_main.cpp         # EuRoC runner: main()
│   ├── run_options.cpp        # Its command line
│   ├── euroc_runner.cpp       # Tracker, initialisation and filter over one sequence
│   ├── analysis_log.cpp       # --log-dir, --init-eval and calibration.yaml
│   └── rerun_logger.cpp       # Rerun visualization, on its own thread
├── test/
│   ├── imu_propagator_test.cpp
│   ├── schmidt_msckf_test.cpp # Jacobians, triangulation, MSCKF≡SLAM, Schmidt update, delayed init, NEES
│   ├── calibration_test.cpp   # Online calibration and IMU intrinsics in the simulator
│   ├── camera_model_test.cpp  # Projection, Jacobians, round trips
│   ├── guided_matcher_test.cpp
│   ├── motion_prior_test.cpp
│   ├── sequencer_test.cpp
│   ├── config_test.cpp
│   ├── sim/                   # Synthetic stereo-VIO simulator + sim_nees tool
│   ├── stereo_tracker_test.cpp
│   └── regression/
│       └── baselines.json     # RPE regression thresholds per sequence
├── config/
│   ├── euroc.yaml             # Parameters for EuRoC dataset
│   ├── tumvi_room.yaml        # TUM-VI, raw fisheye pair, dataset calibration
│   └── tumvi_refit.yaml       # The same with a refitted right camera
├── conan/profiles/           # Conan profiles: macos (Apple clang), linux (GCC)
├── scripts/
│   ├── evaluate_euroc.py      # ATE/RPE evaluation + trajectory plots
│   ├── check_regression.py    # RPE regression gate (used by CI)
│   ├── download_testdata.sh   # Download EuRoC sequences for regression CI
│   ├── prepare_tumvi.py       # Convert TUM-VI (fisheye) to euroc_runner input
│   └── vio_observer.py        # Live CPU/RSS monitor for a running VIO process
├── docs/
│   ├── ekf_vio_math.md        # Complete mathematical reference
│   ├── rerun_viewer.md        # What each Rerun view shows and how to change it
│   └── results/               # RPE/ATE plots and trajectory CSVs
├── Dockerfile                 # Multi-stage: deps → build → release → test → viz → dev
├── CMakeLists.txt
├── conanfile.py               # Conan 2 dependencies + dev environment
├── requirements-dev.txt       # Python tools: conan, rerun viewer, eval scripts
└── LICENSE                    # BSD 3-Clause
```

---

## Dependencies

| Library | Version | Purpose |
|---|---|---|
| Eigen3 | ≥ 3.3 | Linear algebra, quaternions |
| OpenCV | ≥ 4.0 | Feature detection, optical flow, stereo rectification |
| Sophus | — | SO(3)/SE(3) Lie group operations |
| spdlog | — | Structured logging (info, debug, warn) |
| yaml-cpp | — | Configuration file parsing |
| easy_profiler | 2.1 | Profiling blocks (on by default, idle until `--profile`) |
| Apache Arrow | 26 | Required by the Rerun SDK |
| Rerun C++ SDK | 0.47.0 | Visualization (on by default). Fetched by CMake `FetchContent`, because ConanCenter has no Rerun package |
| GoogleTest | 1.18 | Unit tests |

All C++ libraries come from [Conan 2](https://conan.io) (`conanfile.py`), and so
does CMake itself. You only need a C++23 compiler (GCC 13, Apple clang 17) and Python 3.10+.

---

## Building

### Native (macOS / Linux) with Conan

Prerequisites: a C++23 compiler (Xcode Command Line Tools on macOS,
`build-essential` on Linux) and Python 3.10 or newer.

```bash
git clone https://github.com/hellovuong/ekf-vio.git && cd ekf-vio

# 1. Python tooling: Conan, the Rerun viewer, evaluation scripts
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# 2. C++ dependencies (first run builds OpenCV/Arrow from source, ~15 min)
conan install . -pr:a conan/profiles/macos --build=missing   # Linux: conan/profiles/linux

# 3. Development environment: puts Conan's CMake on PATH
source build/Release/generators/conanbuild.sh

# 4. Build and test
cmake --preset conan-release
cmake --build --preset conan-release
ctest --preset conan-release --output-on-failure
```

Binaries land in `build/Release/` (`euroc_runner`, `sim_nees`, tests).

**Ninja is the default generator.** The Conan profiles select and install it, and it
uses all cores without `-j`. CMake cannot switch generators in place: if a build folder
was made with Makefiles, delete `build/` once and start again from step 2. Add
`--verbose` to `cmake --build` to see every compiler command.

Options (pass to `conan install` as `-o "&:<option>=<value>"`):

| Option | Default | Effect |
|---|---|---|
| `with_rerun` | `True` | Build `euroc_runner` with Rerun. `False` gives a headless build with no Arrow/Rerun |
| `with_profiler` | `True` | Compile the easy_profiler blocks. `False` removes them and the dependency |
| `with_tests` | `True` | Build the GTest suite and `sim_nees` |
| `coverage` | `False` | Coverage instrumentation: llvm-cov with Clang (`scripts/export_coverage.py`), gcov with GCC |

For a Debug build of the project, with dependencies still in Release, add
`-s "&:build_type=Debug"` and use the `conan-debug` presets.

> **macOS note:** the `macos` profile pins Apple clang (`/usr/bin/clang`). A
> Homebrew LLVM earlier on `PATH` would otherwise be auto-detected; it mixes
> libc++ headers and gets no prebuilt ConanCenter binaries.

### Docker

The Dockerfile (Ubuntu 24.04 + Conan) is multi-stage (`deps` → `build` → `release` → `test` → `viz` → `dev`):

| Target | Build type | Use case |
|--------|-----------|----------|
| `build` | Debug + coverage + clang-tidy | Base of `test` |
| `release` | Release, no coverage | Regression / benchmarks |
| `test` | Debug + coverage | Runs GTest suite + lcov |
| `viz` | Release + Rerun | Linux build with visualization |
| `dev` | — | Local development (nvim) |

```bash
# Local development (default target — includes nvim, etc.)
docker build -t ekf-vio-dev .
docker run -it --rm -v $(pwd):/workspace/src/ekf-vio ekf-vio-dev

# Build + test on Linux (CI runs the tests on macOS)
docker build --target test -t ekf-vio-test .

# Optimised build for regression / profiling
docker build --target release -t ekf-vio:release .
```

---

## Running

### EuRoC Runner (Tested with V1_01_easy)

```bash
# MSCKF VIO (IMU + stereo), headless
./build/Release/euroc_runner /path/to/MH_01_easy config/euroc.yaml
```

The runner writes `euroc_traj.csv` for evaluation.

### TUM-VI room sequences

The 512x512 EuRoC exports (`dataset-room1_512_16` ...) from
[TUM-VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) have
fisheye lenses and raw mocap ground truth, so convert them once first
(about 650 MB per room):

```bash
python3 scripts/prepare_tumvi.py --src /path/to/dataset-room1_512_16 \
  --dst ~/.cache/ekf-vio-data/tumvi_room1
./build/Release/euroc_runner ~/.cache/ekf-vio-data/tumvi_room1 config/tumvi_room.yaml
python3 scripts/evaluate_euroc.py --est euroc_traj.csv \
  --gt ~/.cache/ekf-vio-data/tumvi_room1/mav0/state_groundtruth_estimate0/data.csv \
  --out results/tumvi_room1 --max-dt 0.06
```

The runner works on the raw fisheye images with the equidistant (Kannala-Brandt) camera model;
nothing is rectified. The converter writes the 16-bit images as 8-bit PNGs and the mocap as
EuRoC ground truth. It checks the camera block of `config/tumvi_room.yaml` against the dataset's
`dso/camchain.yaml` and refuses to run if they disagree. The converted ground truth is sampled at the
20 Hz image times, hence `--max-dt 0.06`.

`bash scripts/download_testdata.sh tumvi_room1` downloads a room (1.7 GB), converts it and adds the IMU
temperature. For a sequence converted by hand, add it with
`python3 scripts/tumvi_temperature.py --seq room1 --dst ~/.cache/ekf-vio-data/tumvi_room1`; without it
the accelerometer temperature term has no effect.

**Outputs.** When any calibration or IMU-intrinsics state is not `fixed`, the runner writes the final
estimates to `calibration.yaml`. `--log-dir <dir>` writes `state.csv` (filter state and IMU
covariance per frame), `tracks.csv` (one line per processed track) and `calibration.yaml` into
`<dir>`.

The error depends on the start frame, so compare the mean and spread over several
starts before judging a filter change. This is what CI gates:

```bash
python3 scripts/run_multistart.py --runner build/Release/euroc_runner \
  --data ~/.cache/ekf-vio-data/tumvi_room1 --config config/tumvi_room.yaml \
  --out results/tumvi_room1
python3 scripts/check_regression.py --metrics results/tumvi_room1/metrics.csv \
  --baselines test/regression/baselines.json --sequence tumvi_room1
```

### Profiling

Every essential stage is an [easy_profiler](https://github.com/yse/easy_profiler) block
(`include/ekf_vio/profiler.hpp`): image loading, rectification, optical flow, detection, stereo
matching, outlier rejection, IMU propagation, each part of the filter update, the initialisers and
the Rerun thread. `--profile` captures them to a file:

```bash
./build/Release/euroc_runner /path/to/V1_01_easy config/euroc.yaml --profile v101.prof
```

Open the file with `profiler_gui`, which the Conan package does not contain: take it from an
easy_profiler release or build it from its sources. Blue blocks are the front end, green the filter,
amber the IMU, purple the initialisation and grey input and output. Without `--profile` a block
costs one flag test.

### Rerun Visualization

Rerun is the project's visualizer and is built in by default. The runner stays
headless unless you pass one of these flags:

```bash
# Open a viewer and stream to it live
./build/Release/euroc_runner /path/to/V1_01_easy config/euroc.yaml --spawn

# Stream to a viewer that is already running (e.g. `rerun` on another terminal/host)
./build/Release/euroc_runner /path/to/V1_01_easy config/euroc.yaml \
  --connect rerun+http://127.0.0.1:9876/proxy

# Save a recording, open it later with `rerun ekf_vio.rrd`
./build/Release/euroc_runner /path/to/V1_01_easy config/euroc.yaml \
  --save-rerun-file ekf_vio.rrd
```

The runner also sends a viewer layout (`config/ekf_vio.rbl`) with five tabs:

| Tab | Shows |
|---|---|
| Overview | 3D world (estimated path red, ground truth green, clones in the window, 3σ position ellipsoid, Schmidt landmarks with 3σ ellipsoids, stereo points), feature trails, NIS, NEES |
| Vision | What the tracker did with each point, stereo matches, what the filter did with each finished track and each landmark, points lost by cause, colour legend |
| Consistency | Position, rotation and yaw error against ground truth with ±3σ, NEES, NIS/dof |
| State | Gyro and accel bias, gyro scale with ±3σ, speed |
| Update | Tracks processed/triangulated/accepted, landmarks active/promoted/removed, landmark promotion gap, residual rows, size of each correction, time per stage, dropped frames, the config used |

Add `--debug` for the right image and the outcome of every point, track and landmark (hover
over one for its id, γ, dof and residual). Use the `frame` timeline to step one
frame at a time.

- NIS/dof and yaw NEES should be near 1, position and orientation NEES near 3. Errors should stay inside the 3σ lines.
- Plots against ground truth have holes where the ground truth has gaps over 0.06 s.
- If a viewer that already holds an older `ekf_vio` recording keeps its old layout, open
  `config/ekf_vio.rbl` in it once.
- A live viewer that cannot keep up makes the runner drop frames (see the Update
  tab). `--save-rerun-file` never drops frames.

The layout is defined in `scripts/rerun_layout.py`. Run it again after editing it or
changing the Rerun version. `--layout file.rbl` loads a different one. The default path
is relative to the working directory, so run from the repository root.

The viewer version must match the SDK (0.47.0). `requirements-dev.txt` installs
the matching `rerun` into `.venv`. `--spawn` runs the first `rerun` on `PATH`,
so activate the venv first if another `rerun` is installed (e.g. via cargo).

### Process Monitor

```bash
# Auto-detect any running VIO process and print live CPU / RSS
python3 scripts/vio_observer.py

# Target a specific binary or PID
python3 scripts/vio_observer.py --name vio_main
python3 scripts/vio_observer.py --pid 12345 --interval 0.5
```

### Evaluation

```bash
# Single trajectory evaluation with plots
python3 scripts/evaluate_euroc.py \
    --est euroc_traj.csv \
    --gt /path/to/V1_01_easy/mav0/state_groundtruth_estimate0/data.csv \
    --out results/V1_01_easy

# Regression gate — checks RPE against baselines.json
python3 scripts/check_regression.py \
    --metrics results/V1_01_easy/metrics.csv \
    --baselines test/regression/baselines.json \
    --sequence V1_01_easy
```

---

## Testing

Tests use GoogleTest (from Conan) and are registered with CTest:

```bash
source build/Release/generators/conanbuild.sh
ctest --preset conan-release --output-on-failure
```

---

## Tuning Guide

| Parameter | Effect | Start value |
|---|---|---|
| `sigma_gyro` | Trust IMU gyro | 1.7e-4 rad/s/√Hz |
| `sigma_accel` | Trust IMU accel | 2e-3 m/s²/√Hz |
| `sigma_pixel` | Trust visual measurements, per row of `[u_l, v_l, u_r, v_r]` | 1.5 px (TUM-VI 1.0) |
| `gate_rms_px` | Reject tracks whose residual RMS is above this; independent of `sigma_pixel` | 0 = off (TUM-VI 0.8) |
| `min_update_tracks` | Skip an update with fewer accepted tracks and landmark observations | 5 (0 = off) |
| `max_features` | More = more robust, slower | 200–400 |
| `max_keyframes` | Keyframes in the window, besides the 2 newest frames | 5 |
| `keyframe_min_overlap` | New keyframe when fewer of the last one's features are tracked | 0.7 |
| `keyframe_min_parallax` | New keyframe above this parallax (rotation removed) | 10 px |
| `keyframe_max_interval` | New keyframe at least this often | 1 s |
| `min_track_length` | Observations before a track is used | 3 |
| `max_landmarks` | Schmidt landmarks kept (0 = window only) | 20 |
| Initial `P` | Match the accuracy of the initial state (GT init → small) | see `initial_covariance` |
| `imu.gravity` | Local gravity | 9.81 (TUM-VI 9.8077) |
| `calibration.*` | `fixed` / `consider` / `estimate` per block, and the prior σ of each | all `fixed` (TUM-VI: extrinsics, time offset and IMU intrinsics estimated); see the [math](docs/ekf_vio_math.md) §11 |
| `tracker.min_flow_zncc` | Drop an optical-flow track whose patches in the two frames have a lower ZNCC (exposure steps) | 0.5 (0 = off) |
| `tracker.min_zncc` | Fisheye: lowest ZNCC of an accepted left-right match | 0.8 |
| `tracker.max_detect_theta` | Fisheye: detect corners within this angle of the axis | 1.45 rad (TUM-VI 1.2) |

Estimate a calibration block only where you can check the result against ground truth: the states have
no process noise, so on real data they become more certain than they are.

Use **Allan variance** plots from `imu_utils` or `kalibr` to get your actual
IMU noise densities.  All parameters are in `config/euroc.yaml`.

---

## Development

### Pre-commit Hooks

```bash
pip install pre-commit
pre-commit install
```

Hooks run automatically on `git commit` and include:
- **clang-format** — C/C++ formatting
- **trailing-whitespace / end-of-file** — whitespace hygiene
- **insert-license** — BSD-3-Clause SPDX header enforcement

### Formatting

```bash
# Check all C++ files
find . -name '*.cpp' -o -name '*.hpp' | xargs clang-format --dry-run -Werror

# Format in-place
find . -name '*.cpp' -o -name '*.hpp' | xargs clang-format -i
```

### Static Analysis

```bash
# Run clang-tidy over the exported compile_commands.json
clang-tidy -p build/Release src/*.cpp

# Or run clang-tidy as part of the build (what CI does)
cmake --preset conan-release -DEKF_VIO_CLANG_TIDY=ON
```

### CI

GitHub Actions runs on every push/PR to `main`:

| Workflow | Trigger | What it does |
|----------|---------|--------------|
| `ci.yml` | push / PR | **macos** — native Conan build with Rerun on Apple Silicon, clang-tidy, ctest with asserts on, coverage to Codecov |
| `ci.yml` | push / PR | **lint** — all pre-commit hooks |
| `regression.yml` | push / PR / Monday 03:00 UTC / manual | native Conan build on Linux/GCC, then runs `euroc_runner` on EuRoC sequences, gates on RPE baselines |
| `regression.yml` | same | **tumvi** — TUM-VI room1-3 from six start frames each, gates on the mean and standard deviation of ATE and RPE |

Conan packages are cached between runs. CI does not use Docker. The regression workflow
skips changes that only touch `docs/` or Markdown files.
Linux/GCC is compiled by `regression.yml` only; the unit tests run on macOS only.

The regression workflow can be triggered manually from the GitHub Actions UI
("Run workflow") with an optional sequence selector and an "Update baseline"
checkbox to pin new RPE values after an intentional improvement.

---

## Known Limitations & Next Steps

- **No loop closure** — drift accumulates over long runs.  Add a pose-graph backend (e.g. g2o / GTSAM).
- **Non-white visual noise** — NIS per dof is about 0.13 on EuRoC while smaller σ diverges, so tracking errors are heavy-tailed and correlated in time. A robust (e.g. Huber) update or better outlier rejection is the likely fix.
- **Short-lived landmarks** — the tracker cannot re-identify a feature once it is lost, so Schmidt landmarks rarely live longer than 2 s and do not reduce long-term drift. Descriptor-based re-identification would let them anchor revisited areas.
- **Initialisation** — Currently sets identity attitude or uses ground truth.  Add a proper static initialiser that averages the first N IMU readings to estimate gravity direction.
- **Online calibration is overconfident** — camera-IMU extrinsics, time offset, intrinsics and IMU intrinsics
  can be estimated online, but on TUM-VI the camera-IMU and IMU-intrinsics estimates differ between
  sequences by many times their σ, and estimating the camera blocks makes magistrale 2 worse. Start
  from an offline calibration (e.g. `kalibr`) and check estimated blocks against ground truth.
- **Correlated stereo errors** — the right point is matched from the left one, so their vertical
  errors are correlated (ρ ≈ 0.7), which the 4-row measurement treats as independent.
- **Fisheye edges** — tracks far from the optical axis seem to carry a systematic error; the
  outlier gate is kept strict there for now.
- **Rolling shutter** — If your camera has a rolling shutter, add per-row time correction.

---

## License

BSD 3-Clause — see [LICENSE](LICENSE).
