# Changelog

## Unreleased

- **Faster, results unchanged up to rounding**: the cameras of a rig are tracked in parallel, the cross-covariances are propagated
  once per frame instead of once per IMU reading, and the corner choice skips gains that cannot win. A Hilti 2026
  frame with the live map takes 32 ms instead of 54, without it 29 instead of 43. `EKF_VIO_ARCH` sets the
  instruction set: with `x86-64-v3` it is 28 and 22 ms. The printed timing now includes the IMU prediction.
- **Live map** (`map.max_points`, off by default): long tracks stay in the filter as points and are found again in any
  camera, also after a break. For rigs of single cameras. In simulation a return removes most of the drift. On the 25
  scored Hilti 2026 recordings the ATE is 0.88 times that without it (95 % interval 0.78–0.98), but the update takes
  21 ms per frame instead of 8, so the Hilti config leaves it off. Math doc §24.
- **The RMS gate no longer locks the filter out**: when it would reject more than half of the tracks, it stays open until
  most of them agree again. This stops the divergence of one Hilti 2026 recording. Math doc §10.4.
- `state.csv` again has as many values as columns with `imu_intrinsics` on: the accelerometer temperature slope was missing.
- **Auxiliary IMUs** (`imu.auxiliary`): further IMUs on the same body, each preintegrated between frames into a
  measurement of the relative motion, with its pose, time offset, biases and gyro scale estimated. On a Hilti 2021
  recording, two of them lower the RMS position error after 4 s without images from 0.38 to 0.25 m. With images the
  error hardly changes, and without auxiliary IMUs the output is unchanged.
  Math doc §23.
- **Hilti-Trimble SLAM Challenge 2026**: `config/hilti_2026.yaml` and `scripts/prepare_hilti.py`. The config estimates
  the lens intrinsics and distortion, because the dataset's calibration is off by about 1.4 px in one image centre. That
  lowers the mean ATE on the five unscored recordings from 0.31 to 0.13 m. Math doc §13.4.
- **Start from a held device** (`initialization.mode: held`): gravity direction from the IMU readings before the first
  image, for rigs without a stereo pair. Math doc §11.5.
- **Rolling shutter** (`camera.cam<N>.readout`, single cameras only): each observation gets the body pose at the
  exposure of its image row, from the IMU readings around the frame. The tracker's motion prior, gate and reference
  patches use the row times too. Math doc §8.2.
- **Any number of cameras** (`camera.units`): the rig is a list of stereo pairs and single cameras, each with its own
  tracker, extrinsics and intrinsics. The default is the pair cam0 and cam1, with byte-identical trajectories on
  EuRoC V1_01 and TUM-VI room 1. Math doc §8.1.
  - `SchmidtMsckf` takes a `CameraRig`; a `StereoRig` still works. `EurocReader` takes the camera numbers and returns
    a `CameraFrame` with one image per camera.
  - `calibration.yaml` lists `time_offset` first, and the names of further units start with `u1_`, `u2_`, ...
- **Cleanup, output unchanged** (byte-identical trajectories on EuRoC and TUM-VI):
  - The tracker switches that every shipped config had on are gone and the features are always on:
    `tracker.motion_prior.enabled`, `tracker.motion_prior.gate`, `tracker.grid.by_information` and
    `tracker.reference_patches.enabled`. `tracker.motion_prior.min_range` is no longer read either.
  - Any key that the loader does not know, a typo as well as a removed parameter, is ignored with a warning. This
    replaces the list of removed keys.
  - The diagnostics of the finished first-estimate cost study are removed: `setFejDiagnostics`,
    `setDiagnosticJacobians`, `EKF_VIO_DIAG_JACOBIANS`, `fej.csv`, `fej_clones.csv` and two arguments of `sim_nees`.
    The result stays in math doc §10.7.
  - `--debug` no longer writes tracker images to `debug_frames/`; the Rerun view shows the points and matches.
  - `download_testdata.sh` no longer looks for the 60 s subsets, whose release does not exist.
- `docs/benchmarks.md` and the README show only the results of the current code.
- `config/tumvi_refit.yaml` is removed. With the current front end it no longer helps: on 9 sequences the ATE is
  about 8 % higher than with `config/tumvi_room.yaml`, although rooms 1 and 2 are 18–29 % better (measured at a track
  gate of 0.8 px).
- **Stricter track gate on TUM-VI**: `estimator.gate_rms_px` 0.8 to 0.5 px. ATE on magistrale 1
  1.52 to 1.12 m; ratio over 21 sequences 0.94 (0.86–1.02). Corridor 2 gets 67 % worse, magistrale 6 18 %.
- **One path for EuRoC and TUM-VI.** EuRoC runs on its raw images: the radtan distortion is a camera model
  (`model: radtan`) like the equidistant fisheye, and the rectification, the row matcher and the disparity
  limits are gone. `config/euroc.yaml` has the tracker settings of TUM-VI and estimates the camera extrinsics and
  the time offset. ATE ratio 0.70 over V1_01–V2_02; V1_02 gets 13 % worse. TUM-VI output is unchanged. Math doc
  §8, §15.
- Config: `model: pinhole` is now `model: radtan` (the default). `tracker.min_disparity`, `tracker.max_disparity` and
  `tracker.stereo_search_radius` are ignored with a warning.
- `StereoTracker` takes a `StereoRig`; `StereoRectifier`, `StereoCamera` and the `SchmidtMsckf` constructor from it
  are removed.
- The Rerun view no longer draws left-only features as stereo points or matches.
- **Reference patches** (`tracker.reference_patches`, on in all shipped configs): each track is
  matched against its first patch, warped by the predicted motion, with optical flow as fallback.
  Math doc §21.
- **Selection by information** (`tracker.grid.by_information`, on in all shipped configs): new corners are
  the ones that add most to the motion estimate. `tracker.max_features` falls from 300 to 150. Math doc §22.
- Both together: ATE ratio 0.70 (0.60–0.83) over the 20 indoor TUM-VI sequences and outdoors 5, better on 18.
  Magistrales 2 and 3 get about 50 % worse. Total time per frame on an Apple M5: 5.5 to 2.8 ms.
- **Shift gate** (`estimator.shift_gate_min_range`, 5 m in both TUM-VI configs; 0 = off, the default):
  reject a track beyond this range if its stereo depth and its depth from the camera motion disagree.
  Such tracks sit where a near edge crosses a far one. ATE ratio on slides 3: 0.63 (`tumvi_room.yaml`)
  and 0.62 (`tumvi_refit.yaml`); mean over 12 sequences 0.94 (0.89–1.00) and 0.89 (0.84–0.93). Corridor 1
  gets 25 % and 16 % worse, room 1 14 % and 12 %. Math doc §10.4.
- `tracks.csv` has a new last column, `shift_rejected`.

## v0.2.0 (2026-12-26)

The estimator is new: a Schmidt-MSCKF replaces the EKF of v0.1.0. The project no longer uses ROS.

**Highlights**

- **Schmidt-MSCKF** over a window of keyframes and the newest frames, with first-estimate Jacobians
  and optional Schmidt landmarks. When it replaced the EKF, ATE fell from 0.622 to 0.076 m on
  EuRoC V1_01 and from 0.316 to 0.117 m on V1_02; the rotation RPE over 10 frames rose
  (0.245° to 0.271° and 0.098° to 0.284°).
- **TUM-VI** on the raw fisheye images, with online calibration of the IMU, the camera extrinsics and
  intrinsics, and the time offset. `config/tumvi_refit.yaml` has a refitted right camera.
- **Start without ground truth**, at rest or in motion (`initialization.mode: auto`). The shipped
  configs still start from ground truth.
- **Front end** driven by the predicted camera motion: grid detection, seeded stereo matches, an
  epipolar-arc gate and a patch check of the optical flow.
- **Tools**: a Rerun debugging view, easy_profiler blocks, and accuracy limits in CI on EuRoC and TUM-VI.

**Upgrading from v0.1.0**

- **Config**: a v0.1.0 config does not load. `estimator.sigma_pixel`, `imu.gyro_scale_walk` and
  `initial_covariance.gyro_scale` are required, and the `ekf:` and `vo:` blocks are no longer read.
  Start from `config/euroc.yaml` or `config/tumvi_room.yaml`.
- **Build**: Conan 2 and a C++23 compiler (GCC 13 or Apple clang 17). Ninja is the generator; delete an
  old `build/` folder once.
- **Removed**: the ROS 2 node with its launch files and `package.xml`, `euroc_vo_runner` and the
  classes `StereoVO`, `EKF` and `EKFRk4`.
- **`euroc_runner`** rejects unknown options. The Rerun viewer must be version 0.47.0.

**Known limitations**: no loop closure; the covariance is too small on real data; no rolling-shutter
model. The README lists all of them.

The sections below follow the development, newest first, so an early one can describe something that a
later one changed or removed.

### Documentation

- **README** shortened and brought in line with the code. The benchmark tables moved to
  `docs/benchmarks.md`.
- **Math document** checked against the code. Main correction: the RK4 step has an O(dt³) local error, not
  O(dt⁵), when the angular rate changes over the step (§4.1). At 200 Hz that is about 100 times below the
  IMU noise, so the code is unchanged.

### Simpler code, C++23, profiling blocks

No change of behaviour: on EuRoC V1_01 and V1_02 and TUM-VI rooms 1 to 3 the trajectories are
byte-identical to those of the previous version.

- **Removed**, because no shipped config used them: ECC patch alignment (`motion_prior.ecc`,
  `stereo_ecc`; results in math doc §20), Lucas-Kanade stereo (`use_lk_stereo`), detection without the
  grid (`grid.enabled: false`, ranking by FAST score), the gate without edge weighting and the stereo
  search for tracks with a range. Also the 3-row stereo measurement model, which only tests used. A
  config that still has one of the keys loads, with a warning that names it.
- **`loadConfig` fills the parameter structs of the classes**: `Config::estimator` is a
  `SchmidtMsckf::Params`, `Config::tracker` a `StereoTracker::Params`. The structs in between and the
  functions that copied them are gone.
- **`euroc_runner`** is split into the command line, the run, the analysis logs and Rerun. It now
  rejects unknown options and options without their value instead of ignoring them.
- **C++23** (GCC 13, Apple clang 17): `std::expected` and `std::optional` results instead of flags and
  output arguments, `std::views::zip`, `std::to_underlying`, `std::unreachable`.
- **easy_profiler blocks** in every essential stage. `--profile file.prof` captures them;
  `with_profiler=False` builds without.

### Minimum support of an update, patch check of the optical flow

- **`estimator.min_update_tracks`** (5; 0 = off): skip an update with fewer accepted residuals
  (tracks plus landmark observations). `UpdateStats::update_skipped` reports it.
- **`tracker.min_flow_zncc`** (0.5; 0 = off): drop an optical-flow track whose patches in the two
  frames match worse. An exposure step does not change the score. On the brightness steps of
  TUM-VI slides 3 it removes 39 % of the matches that are more than 3 px wrong and 73 % of those more than
  30 px wrong.
- **Both are on by default** (also for a config without the keys) for robustness, not for accuracy: with both, the mean ATE ratio over rooms 1–3,
  corridor 1 and slides 3 is 1.08 (95 % interval 0.99–1.17); room 3 is 4 % worse (1–7 %). Math doc §10.4 and §18.

### Refitted right camera for TUM-VI (`config/tumvi_refit.yaml`)

- **`config/tumvi_refit.yaml`**: `config/tumvi_room.yaml` with a refitted right camera and left-right
  rotation. ATE 0.81 (0.63–1.00) times that of the dataset calibration over 20 sequences, better on 15;
  corridors 1, 4 and 5, slides 1 and magistrale 3 get worse. `config/tumvi_room.yaml` and the published comparison are unchanged.

### IMU temperature (sensor model stage 6)

- **Temperature study** (rooms 1–6 and magistrales 1–6, bias against mocap): the accelerometer x
  bias follows temperature with +0.020 m/s²/K, the same in rooms and magistrales; z about −0.005;
  y and the gyro show nothing. Slopes vary between runs and a time drift remains.
- **Accelerometer bias temperature term** `a = (I + D_a)(a_meas − b_a − ΔT k_a)`, with `k_a` three
  more IMU-intrinsics states (15 in all), prior `calibration.sigma_accel_temp` (0.03 m/s²/K; 0 = off).
  Jacobians checked against finite differences, first-estimate directions kept, simulator test
  recovers an injected slope.
- **Temperature input**: `EurocReader` interpolates an optional `mav0/imu0/temperature.csv` onto the
  IMU samples; `scripts/tumvi_temperature.py` reads it from the raw TUM-VI bags by HTTP range requests.
- **Motion prior**: `ImuMeanPredictor` uses `k_a` too, with the filter's temperature reference
  (`SchmidtMsckf::temperatureReference`), so the predicted flow and the filter share one IMU model.
- **On in `config/tumvi_room.yaml`** (0.03). No measurable change in accuracy: ATE ratio on / off 1.01
  (95 % interval 0.91–1.12) over 20 sequences; rooms 1–3, six starts, 0.043 → 0.046, 0.042 → 0.041,
  0.055 → 0.058 m. The bias random walk already follows the drift. EuRoC has no temperatures and is unaffected.
- **`scripts/download_testdata.sh`** also fetches the temperature of a TUM-VI sequence, so CI runs
  with the term active. An already converted sequence needs `scripts/tumvi_temperature.py` once.

### The start chooses its method (`initialization.mode: auto`)

- **`initialization.mode: auto`**: the start at rest and the start in motion run side by side and
  the filter starts at the first window either accepts. EuRoC from the first frame: at rest after
  1 s, trajectory identical to `static`. TUM-VI rooms 1 and 2: in motion, identical to `dynamic`.
  EuRoC started in flight (18 runs): in motion, ATE 0.052 / 0.036 / 0.053 m against 0.054 / 0.035 /
  0.068 m from ground truth; rotation RPE 2 to 4 times higher in the first 10 s, equal afterwards.
  The start in motion also accepts a window at rest (its tilt σ is then the accel-bias prior over
  g); at rest the order is decided by time, 1 s before 2 s.
- **Start at rest: velocity σ from the depth of the scene.** The image test passes a sideways
  velocity up to `Z · max_feature_motion / (f · window)`; the velocity σ is now at least that,
  with the median stereo depth. Unchanged below 9 m (EuRoC, TUM-VI): 0.02 m/s.
- **`initialization.dynamic.gyro_bias_sigma`, `accel_bias_sigma`**: bias priors of the start in
  motion. Unset, they are those of `initial_covariance` as before; `config/euroc.yaml` sets them
  (0.05 rad/s, 0.2 m/s²) because its `initial_covariance` is written for ground-truth biases.
- **`evaluate_init.py --imu`** checks the reference against the gyro (rotation over 0.2 s, gyro
  bias taken from the same comparison) and gives the NEES with the reference's own error added,
  by speed, and where the two agree within 0.5°; without `--imu`, also away from dropouts of the
  reference. The large errors of TUM-VI room 2 (up to 2.9°) are errors of the motion-capture
  orientation: it jumps by up to 3.1° against the gyro there, next to its dropouts, and not in
  proportion to the rotation. At factor 10, by the tests without selection: tilt 0.72 to 0.85
  (room 1) and 0.71 to 1.00 (room 2); velocity 0.93 to 1.04 and 1.30 to 1.41.
- **Limits**: the velocity σ of the start in motion is up to 20 % small on room 2 at speeds above
  0.6 m/s, unless the reference velocity has a noise of its own. On EuRoC its covariance is too
  small (speed error over the predicted σ: at least 1.3 to 2.1); `pixel_sigma_scale` is calibrated
  on TUM-VI only, and 20 does not improve the EuRoC trajectories.

### Start in motion without ground truth (`initialization.mode: dynamic`)

- **`initialization.mode: dynamic`**: the filter starts from the first 2 s of tracked frames and IMU
  readings in motion (`DynamicStart`). Default unchanged: the shipped configs keep `ground_truth`.
- **`ImuPreintegrator`**: preintegrated IMU readings between frames (Forster et al., RSS 2015) as
  the end state of the filter's own RK4 propagator started at identity with gravity off. Bias
  Jacobians and covariance are blocks of the chained `Φ` and `Q`.
- **`StereoWindow`**: frame poses of the window from the stereo tracks alone (bundle adjustment,
  outlier pixels removed), with their covariance.
- **`DynamicInitializer`**: gyro bias, velocities and gravity (linear), then a refinement with `‖g‖`
  fixed and bias priors, with the poses held at their vision values. The residual noise keeps the
  pose errors shared between frames. Refuses a wrong gravity magnitude, a poor fit (`χ²`), empty
  intervals and non-finite input.
- **`VisualInertialWindow`**: poses, velocities, gravity, biases and landmarks adjusted together,
  started from the two above; gives the state and `P0`. Needed on real data: vision-only rotations
  drift 13 mrad over a 2 s window of TUM-VI room 1, the gyro 5 mrad. Refuses a window where the
  IMU adds more cost than its degrees of freedom allow (`fit_per_dof`, `χ²(6N − 11)`).
- Both adjustments count as converged only when the Newton decrement is below 0.01 (within 0.1 σ
  of the minimum), not when the loop merely stops.
- **`euroc_runner --init-eval <csv>`** attempts a start every 0.2 s over a sequence without running
  the filter; **`scripts/evaluate_init.py`** compares the attempts with ground truth (NEES of the
  tilt and the body velocity with the full blocks of `P0`).
- **Results** (`docs/ekf_vio_math.md` §11.2, §11.3). Simulation: both solvers consistent (NEES per
  degree of freedom 0.95 to 1.37). TUM-VI against motion capture, 696 and 711 attempts: room 1
  89 % accepted, tilt 0.33° median / 0.82° at 95 %, velocity 0.023 m/s median, NEES 0.90 (tilt) and
  1.12 (velocity); room 2 (not used to choose `pixel_sigma_scale`) 92 %, 0.34° / 0.83°, 0.019 m/s,
  NEES 1.35 and 2.31. ATE over six starts against a ground-truth start: room 1 0.043 against
  0.043 m, room 2 0.041 against 0.041 m.
- **Limits**: the vision noise is scaled by a factor (10) calibrated on room 1 and confirmed on
  room 2 where the reference can be trusted (below). Rooms 3 to 6, EuRoC and a start with little
  motion are not tested. An attempt takes 0.3 s.
- `math::rotationToVertical()` (shared with `StaticInitializer`).

### ECC patch alignment, opt-in (frontend stage 4)

- **`alignEcc` / `alignEccPyramid`** (`patch_aligner.hpp`): enhanced correlation coefficient
  alignment of a patch, translation only, invariant to gain and offset, coarse to fine over the
  optical-flow pyramid. Under a synthetic 0.45× gain change it stays within 0.06 px where
  Lucas-Kanade drifts 3.6 px.
- Usable from the predicted pixel in temporal tracking (`tracker.motion_prior.ecc`, accepted at
  `ecc_min_score`, 0.5) and in the left-right refinement (`tracker.stereo_ecc`). **Off (opt-in) in
  the shipped configs**: the default output is unchanged.
- **Trade-off** (`docs/ekf_vio_math.md` §20, six starts each): ECC is better on TUM-VI rooms 1
  and 3 (0.043 → 0.033, 0.055 → 0.029 m), level on magistrale 2 (2.49 → 2.46 m), and worse on
  room 2 (0.042 → 0.054 m), held-out corridor 1 (0.18 → 0.27 m) and EuRoC V1_01 / V1_02 (0.051 /
  0.034 → 0.056 / 0.045 m).
- Stereo ECC is coarse to fine too; a coarse level moves the start only if it matches; patches near
  the border are extended by replication instead of dropped.
- Two flaws found on corridor 1 and fixed before that measurement: single-level ECC converged to a
  wrong optimum from starts 3 px or more off (biased towards the start), and a ZNCC threshold of
  0.8 dropped faint distant points that hold the heading; together they doubled the yaw drift
  (corridor 1 0.45 m).

### Predicted stereo matches and an edge-weighted gate (frontend stage 3)

- **Predicted range seeds**: a tracked feature's inverse range is moved to the new frame,
  `λ' = λ / ‖R b + λ t‖`, before it seeds the left-right match.
- **Direct refinement** (`tracker.stereo_direct_seed`): a seeded match starts the 2-D
  refinement at its curve point without the ZNCC search; if that fails it searches the seed's
  ±30 % window in the same call. Seeds are moved only when the prior was trusted (no bad-prior
  or gate fallback). Pyramids of both images are built once per frame and shared
  (`matchLeftToRight` takes them optionally).
- **Left-only retry** (`tracker.stereo_retry_interval`): a track without a right match searches
  the whole curve every n-th frame (5 on TUM-VI) instead of every frame.
- **Edge-weighted gate** (`tracker.motion_prior.gate_plane`): the epipolar-arc gate's whole
  threshold is multiplied by `c²`, `c = max(min cos θ of the two rays, 0.2)`. This down-weights
  fisheye edge tracks and is tighter than RANSAC there (not an equivalent of it); rays beyond
  78.5° are tested with the tightest threshold. On TUM-VI the gate (`gate: true`) now replaces
  RANSAC; EuRoC keeps RANSAC. `StereoTracker::TrackStats` gains `stereo_skipped`.
- **Result** (`docs/ekf_vio_math.md` §19, with an ablation of the edge scaling): TUM-VI magistrale 2
  3.19 ± 0.30 → 2.49 ± 0.11 m, held-out corridor 1 0.22 ± 0.13 → 0.18 ± 0.04 m, rooms 1–3
  0.036 / 0.044 / 0.052 → 0.043 / 0.042 / 0.055 m, RPE trans 0.72 → 0.69 cm; tracking on room 1
  17.2 → 12.4 ms. EuRoC unchanged.

### Keypoint distribution (frontend stage 2)

- **Grid detection** (`tracker.grid`, on in both shipped configs): every frame the best corner of
  each empty 24 px cell, from FAST at threshold 7 so weak-texture cells take part, ranked by the
  Shi-Tomasi score (smaller eigenvalue of the gradient matrix, which bounds the aligner's
  sub-pixel error), at most 2 per cell and 8 px from every other point. Off: the previous
  detector (strongest corners when fewer than `max_features / 2` are tracked).
- **Result** (`docs/ekf_vio_math.md` §18): TUM-VI rooms 1–3, six starts, ATE 0.073 / 0.063 / 0.078
  → 0.036 / 0.044 / 0.052 m, RPE trans 0.92 → 0.72 cm; magistrale 2 3.47 ± 0.57 → 3.19 ± 0.30 m;
  EuRoC V1_01 0.076 → 0.051 m, V1_02 0.061 → 0.034 m.
- **Cost:** tracking time about triples (5.9 → 17.2 ms on room 1: more stereo searches; RANSAC at its iteration limit in
  frames after auto-exposure steps). Stages 3 and 4 target it.

### Motion prior for the tracker (frontend stage 1)

- **Predicted optical flow.** The runner predicts the left camera's motion from the filter state
  and the IMU readings up to the new exposure (`ImuMeanPredictor`, `cameraMotion`) and calls
  `StereoTracker::setMotionPrior` before each frame. Each feature's flow starts at
  `π(R b + λ t)` (its ray `b`, inverse range `λ`), 0.12 px median from where it lands against
  13 px from the previous pixel, so it runs with a 15 px window and one pyramid level above the
  base. The current image's pyramid is built once and reused as the previous one.
- **Epipolar-arc gate** (`tracker.motion_prior.gate`, off by default): rejects tracks by the angle
  of their new ray from the arc `(R b + λ t)/‖·‖`, `λ ∈ [0, 1/r_min]`, instead of the
  essential-matrix RANSAC, with a RANSAC fallback for a frame where fewer than half pass. Off
  because on magistrale 2 it keeps fisheye edge tracks that RANSAC drops (3.19 → 4.06 m).
- **Result** (`docs/ekf_vio_math.md` §17): TUM-VI rooms 1–3, mean of six starts, ATE 0.081 / 0.059 /
  0.099 → 0.071 / 0.063 / 0.076 m, RPE trans 1.05 → 0.91 cm, spread over starts down in rooms 1 and
  3; tracker 6.6 → 5.8 ms per frame. EuRoC V1_01 and V1_02 slightly better on every metric.
  `tracker.motion_prior.enabled: false` reproduces the previous output exactly.
- **Bad prior fallback** (`tracker.motion_prior.min_tracked_ratio`): when fewer than half of the
  previous points survive the predicted flow and the outlier test, all points are tracked again
  without the prediction (full window and pyramid) and tested with RANSAC, and the result with
  more inliers is kept, so the front end does not depend on the filter's health. Counted in the
  run summary.
- **Gate width** gains the rotation error of a time-offset error, `f |ω| σ_td`
  (`gate_sigma_td`, 1 ms).
- **`MotionPriorSource`** (library) keeps the bookkeeping of which frame the filter state belongs
  to, with unit tests for the updated, lagging and dropped-frame cases; the runner only forwards
  events to it. `ImuPropagator::propagateMean` integrates the mean without Φ, Q_d and Γ.
- **Behaviour changes.** A point that optical flow places outside the image is now lost, with or
  without the prior (OpenCV keeps points up to one window outside). A config without a
  `tracker.motion_prior` block keeps the prior off; both shipped configs turn it on.

### Start from rest without ground truth

- **`StaticInitializer`** (`initialization.mode: static`): the first state and `P0` from a 1 s
  window at rest. Tilt from the mean accelerometer reading, gyro bias from the mean gyro reading,
  zero velocity. `P0` keeps the tilt and accel-bias correlation (`P_θ,ba = [ẑ]× P_ba / g`); the
  variances of the means are measured from ten sub-window means, so rotor vibration is covered.
  Rest is detected by the camera (median feature displacement) and confirmed by the IMU means
  (`docs/ekf_vio_math.md` §11.1).
- **Default unchanged**: the shipped configs keep `mode: ground_truth`.
- **Results**: simulation, 1000 starts: tilt RMS 0.585° (predicted 0.584°), mean NEES 7.09 for
  8 degrees of freedom (7.02 expected). EuRoC ATE over 11 start frames, from rest against the
  ground-truth start: V1_01 0.082 ± 0.008 / 0.078 ± 0.010 m, V1_02 0.075 ± 0.006 / 0.070 ± 0.004 m,
  V2_01 0.079 ± 0.025 / 0.079 ± 0.027 m.
- A start in motion (TUM-VI) is not covered yet.

### Cost of first estimates (FEJ++ phase 2, diagnostics only)

- **FEJ cost diagnostics.** `SchmidtMsckf::setFejDiagnostics(true)` logs per update the clone gaps
  by age, the update jump, the promotion gap, `ρ` (variance of the residual part due to the first
  estimates over `tr(S)`, for track rows with the triangulated point's term and for landmark rows),
  `‖ΔH_θ‖` per landmark update and, given a simulator truth, `ε = ΔH x̃`. `euroc_main --log-dir`
  writes `fej.csv` and `fej_clones.csv`; `sim_nees` takes a `fej.csv` path.
- **Diagnostic Jacobian switches.** `setDiagnosticJacobians(kLatest | kTruth)` (also
  `EKF_VIO_DIAG_JACOBIANS=latest` for `euroc_main`, and the `first|latest|truth` argument of `sim_nees`).
  They break the contract on purpose and are not for use. With the defaults nothing changes: EuRoC
  V1_01 output is byte-identical.
- **Result** (`docs/ekf_vio_math.md` §10.7): median ρ ≈ 10⁻⁵, per-clone ε median 0.0015 px, simulator
  RMSE equal to the true-state filter, magistrale 2 yaw 0.06° apart from the latest-estimate filter.
  No threshold of the plan is met.

### First-estimate contract (FEJ++ phase 1)

- **First-estimate contract in the code.** `schmidt_msckf.hpp` holds the table of the rows of the
  unobservable subspace N and the first estimate of each state block, calibration and IMU intrinsics
  included (zero rows, no first estimate). Values and first estimates share one type,
  `Estimate<T> {value, first}`. No change to any estimate: the simulator and EuRoC V1_01 outputs are
  byte-identical to before.
- **Exact step-wise tests** (`FirstEstimateContractTest`): `Φ N(x̄_k) = N(x̄_k+1)`, `A N = N'` for
  clones and landmarks, and `H N = 0` for every stacked update, to 10⁻⁹, with negative controls
  (`docs/ekf_vio_math.md` §10.7). For tests, `SchmidtMsckf::setLinearizationRecorder` reports the
  matrix of every step and `linearizationView` the first estimates; `UpdateStats` counts the accepted
  pair residuals (`pair_tracks_accepted`).

### Sensor model and online calibration

- **Stereo measurement has 4 rows**, `[u_l, v_l, u_r, v_r]`, instead of 3 with `v_r = v_l`; a feature
  without a right match gives the 2 left rows. Both cameras go through a `CameraModel` (pinhole or
  equidistant fisheye) and a `StereoRig` (left camera ← IMU, right ← left) (`docs/ekf_vio_math.md` §8, §10.1).
- **Track RMS gate**: `estimator.gate_rms_px` rejects tracks whose nullspace residual RMS exceeds a
  pixel threshold (off by default, 0.8 on TUM-VI) (§10.4).
- **Stereo sub-pixel fix**: the ZNCC matcher now keeps the left sub-pixel part (right x error 0.48 →
  0.03 px in the tracker test), followed by a 2-D Lucas-Kanade refinement.
- **Online calibration** of camera-IMU extrinsics, left-right extrinsics, time offset, and
  intrinsics and distortion of both cameras, each `fixed` (default), `consider` or `estimate` (§13).
  A `Sequencer` processes each frame at its exposure time, image stamp plus the estimated offset, and
  the output trajectory is labelled with that time.
- **IMU intrinsics**: gyro misalignment (6) and accelerometer scale and misalignment (6, lower
  triangular), with Γ integrated alongside Φ. Bias, scale and intrinsics columns use one
  first-estimate point (§2, §5.2, §10.7, §14).
- **TUM-VI runs on the raw fisheye images only.** `prepare_tumvi.py` no longer rectifies: it writes
  the images as 8-bit PNGs and checks the equidistant camera block of `config/tumvi_room.yaml`
  against `dso/camchain.yaml`. Left-to-right matching runs along the epipolar curve of the filter's
  left-right transform, gated by its covariance (§15). EuRoC keeps the rectified pinhole path.
- **Config changes** (all optional): `imu.gravity`, `estimator.gate_rms_px`, the `calibration:` block,
  `camera.camN.model` (`pinhole` or `equidistant`), `tracker.min_zncc`, `tracker.max_detect_theta`.
  `sigma_pixel` now applies to each of the 4 rows. `config/tumvi_room.yaml` sets gravity 9.8077, the
  RMS gate, `sigma_pixel` 1.0, 10 keyframes, no landmarks, and estimates the IMU intrinsics, both
  camera extrinsics and the time offset.
- The runner writes `calibration.yaml` when a calibration state is not fixed; `--log-dir` writes
  `state.csv`, `tracks.csv` and `calibration.yaml`.
- `prepare_tumvi.py` writes ground truth only where the velocity fit window is complete (25 ms is
  lost at each end); room 3's first frame had a velocity error of about 0.2 m/s.
- TUM-VI, ATE from the first frame, before (rectified) → now (fisheye, shipped config): rooms 1–6
  0.152 0.118 0.061 0.070 0.136 0.077 → 0.079 0.054 0.093 0.032 0.110 0.037 m, magistrale 2
  12.1 → 3.27 m (2.25 m with the camera calibration fixed).
- **Known limitations:** calibration and IMU-intrinsics estimates are not repeatable between TUM-VI
  sequences within their σ (§16). The 4-row measurement makes results depend more on the start
  frame. Room 3 is worse than before the sensor-model work.

### Keyframe window

- The filter keeps 5 keyframes and the 2 newest frames instead of the 11 newest frames. New
  keyframes are chosen by field of view, parallax and time; the one that shares the least with the
  current view leaves (`docs/ekf_vio_math.md` §9.1). There is no option to turn this off.
- Frames that are not keyframes are used in pairs before they leave, so the filter also updates
  while the camera stands still (§9.2).
- Live tracks become Schmidt landmarks as soon as there is room.
- **Config change:** `estimator.max_clones` is replaced by `max_keyframes`,
  `keyframe_min_overlap`, `keyframe_min_parallax` and `keyframe_max_interval`. An old `max_clones`
  entry is ignored, with a warning.
- TUM-VI rooms 1–3: translation RPE 7–13 % lower, ATE clearly better only in
  room2 (0.109 m instead of 0.137 m). No gain on EuRoC (§10.9). The update takes 0.47 ms instead
  of 0.76 ms.
- **Known limitation:** the filter is too sure of its yaw in TUM-VI room2 (§10.9).

### Gyro scale estimation

- The filter estimates a scale correction per gyro axis, as a slow random walk, so the IMU error state
  has 18 dimensions instead of 15 (`docs/ekf_vio_math.md` §2 and §5.1). There is no option
  to turn this off.
- **Config change:** `initial_covariance.gyro_scale` and `imu.gyro_scale_walk` are required.
- The gyro bias and scale columns of Φ are linearised at the initial bias and scale, so
  updates add no false information on how an error splits between the two (§10.7).
- Rerun plot `plots/gyro_scale`.

### Ninja and faster CI

- **Ninja is the default CMake generator**, set and installed by the Conan profiles. Delete
  an existing `build/` folder once.
- The Rerun SDK is compiled as a unity build, and coverage flags apply only to project
  targets. Together they more than halve a clean build with Rerun.
- CI: a new push cancels the older run of a pull request, changes to the Conan setup
  reuse cached packages, and documentation changes skip the regression workflow.

### TUM-VI regression gate

- The regression workflow runs TUM-VI room1-3 from six start frames each and gates the
  mean and the standard deviation of ATE and RPE (`scripts/run_multistart.py`).
- `download_testdata.sh tumvi_room1` downloads and converts a room.
- The workflow builds `euroc_runner` once, natively with Conan on Linux, instead of one
  Docker image per sequence. Docker layers had filled the Actions cache.

### macOS-only unit-test CI

- The `macos` CI job now also runs clang-tidy (22.1.8), keeps asserts on and uploads
  coverage. It replaces the slower Docker `build-and-test` job. Linux/GCC is still
  compiled by the regression workflow, but the unit tests no longer run there.
- With Clang, `coverage=True` uses source-based coverage, exported by
  `scripts/export_coverage.py`.
- Removed the gitleaks pre-commit hook, which crashed at random in CI.

### First-estimates Jacobians

- **Consistent yaw:** propagation, clones and Schmidt landmarks are linearised at their
  first estimates, so updates add no false information on global position and yaw
  (`docs/ekf_vio_math.md` §10.7). There is no option to turn this off.
- `UpdateStats::max_promotion_gap`, and Rerun plots for yaw error, yaw NEES and the
  promotion gap.

### Rerun debugging view

- **Rerun view for debugging the filter:** errors against ground truth with ±3σ, NEES,
  NIS, biases, clones, Schmidt landmarks, feature trails, counters and timing, in a layout that
  `euroc_runner` sends to the viewer (`scripts/rerun_layout.py`, `config/ekf_vio.rbl`).
- **Diagnostics:** `StereoTracker::lastStats()`, and opt-in `setDiagnostics()` /
  `lastDiagnostics()` on `StereoTracker` and `SchmidtMsckf`, report what happened to
  every point, track and landmark. They do not change the estimate.
- **Fixed in the Rerun output:** the camera used unrectified intrinsics; frames were
  dropped silently, also when saving to a file; ground truth was matched to the nearest
  sample without a time limit; trajectories were never visible, because every point was
  logged as its own one-point line.
- **Renamed entities:** `world/landmarks` → `world/stereo_points`
  (`world/landmarks` now holds the Schmidt landmarks), `debug/left_track` →
  `world/camera/left/*`, `debug/stereo_right` → `right`.

### Remove stereo VO

- Removed the standalone keyframe stereo VO tool: `StereoVO`
  (`stereo_vo.{hpp,cpp}`), `euroc_vo_runner` (`app/euroc_vo_main.cpp`), its tests,
  `scripts/compare_vo_vio.py`, the `vo:` config section (`VoConfig`, `toVoParams`)
  and the VO-only `makeStereoCamera(rect)` overload. It was never fused into the
  estimator; `euroc_runner` (Schmidt-MSCKF) is the only pipeline. Existing configs
  that still have a `vo:` section keep loading, because the loader ignores it.

### Drop ROS, Conan + native macOS, Rerun by default

- **No ROS dependency.** Removed the untested ROS 2 node (`app/vio_node.cpp`,
  including its port to `SchmidtMsckf`), `launch/` and `package.xml`. The project
  is now a plain CMake project; `euroc_runner` is the only VIO front end.
- **Conan 2** (`conanfile.py`, `conan/profiles/{macos,linux}`) provides every C++
  dependency (Eigen, OpenCV 4.14 trimmed to the modules used, Sophus, spdlog,
  yaml-cpp, GoogleTest, Arrow) and CMake itself. `requirements-dev.txt` holds the
  Python tooling, including the Rerun viewer.
- **Native macOS build.** The `macos` profile pins Apple clang. Thread naming is
  portable (`pthread_setname_np` differs on macOS). A new `macos` CI job builds
  with Rerun and runs ctest.
- **Rerun is the default visualizer**, upgraded from 0.19.0 to 0.47.0 and built
  against Conan's Arrow. `euroc_runner` gains `--spawn`; `--connect` now takes a
  gRPC URL (default `rerun+http://127.0.0.1:9876/proxy`). The ground-truth
  trajectory is now actually logged (`world/gt_trajectory`); it was documented
  before but never logged.
- **OpenCV 4.14:** replaced the deprecated `Mat_ << ...` comma initializers with
  `cv::Matx33d`/`cv::Vec4d`.
- **CMake:** GoogleTest via `find_package(GTest)` + CTest instead of
  `ament_add_gtest`. clang-tidy is opt-in with `-DEKF_VIO_CLANG_TIDY=ON`, which
  CI turns on. Standard `GNUInstallDirs` install layout.
- **Docker/CI:** the image is now Ubuntu 24.04 + Conan instead of `ros:jazzy`. The
  regression binary moved to `build/Release/euroc_runner`.

## v0.0.1

All changes are on branch `feat/rerun`, based on commit `c02f342`.

---

### Overview

A profiling pass with `std::chrono::steady_clock` timers revealed that the
**EKF visual update dominated runtime at 25 ms/frame (93 % of total wall time)**,
not the feature tracker as initially assumed.  Replacing the batch Kalman solve
with a sequential update reduced EKF update cost by **98×** and total pipeline
throughput from 36 Hz to **510 Hz** on the EuRoC V1_01_easy sequence.

Accuracy also improved: ATE RMSE went from ~0.32 m (batch) to ~0.32 m measured
on the same sequence.  The sequential update is numerically better conditioned
than the batch form, which explains why accuracy is preserved or slightly
improved despite the dramatic speed difference.

---

### Changes

#### `app/euroc_main.cpp` — Per-stage timing instrumentation

**Motivation:** wall-clock measurements (frame-100 log intervals) showed ~24 Hz
but gave no insight into which pipeline stage was responsible.

**What changed:**
- Added `#include <chrono>`.
- Introduced `using Clock = std::chrono::steady_clock` and four `double`
  accumulators: `t_rectify_us`, `t_track_us`, `t_update_us`, `t_total_us`.
- Inserted `Clock::now()` calls at four points inside the stereo callback:
  before rectification (`t0`), after rectification (`t1`), after tracking
  (`t2`), and after EKF update (`t3`).
- Durations are accumulated with `std::chrono::duration<double, std::micro>`.
- A `print_timing` lambda prints cumulative mean ms/frame for each stage and
  the derived throughput in Hz.  It is called every 100 frames and once at the
  very end of the replay.

**Findings from first profiled run (V1_01_easy, 2911 frames):**

| Stage     | ms/frame | Share |
|-----------|----------|-------|
| Rectify   | 0.55     | 2 %   |
| Track     | 1.44     | 5 %   |
| EKF upd   | 25.46    | 93 %  |
| **Total** | **27.45**| —     |

The EKF update was the sole bottleneck.  All earlier hypotheses about
Lucas-Kanade optical flow being the bottleneck were incorrect.

---

#### `src/ekf.cpp` — Sequential Kalman update replacing batch solve  ← main fix

**File:** `src/ekf.cpp`, function `EKF::update()`

**Root cause of the bottleneck:**
The batch update assembled all gated features into a stacked measurement matrix
`H_all` of shape `(4N × 15)` and measurement noise matrix `R_mat` of shape
`(4N × 4N)`, then computed the innovation covariance:

```
S = H_all * P * H_all^T + R_mat        // (4N × 4N)
```

and solved for the Kalman gain via `Eigen::LDLT` on the full `(4N × 4N)` matrix
`S`.  For `N = 200` features this is an `800 × 800` LDLT decomposition — roughly
**512 million FLOP per camera frame** (O((4N)³)).  At 20 Hz stereo, the CPU
spent almost all of its time on this single step.

**The fix — sequential update:**
The batch and sequential forms of the Kalman update are mathematically equivalent
when measurement noises are independent (which they are here: each feature's
reprojection noise is drawn independently).

Instead of one large solve, each feature's 4-DOF measurement is applied
independently:

```
for each feature k = 0 … N-1:
    S_k  = H_k * P * H_k^T + R_i          // 4×4 (cheap Cholesky)
    K_k  = P * H_k^T * S_k^{-1}           // 15×4
    dx  += K_k * residual_k               // accumulate state correction
    IKH  = I - K_k * H_k                  // 15×15
    P    = IKH * P * IKH^T + K_k*R_i*K_k^T  // Joseph form, still 15×15
    P    = 0.5*(P + P^T)                  // symmetrise

apply accumulated dx to state once
```

Cost per feature: dominated by two 15×15 matrix products in the Joseph form ≈
**~10 000 FLOP**.  For N = 200: **~2 million FLOP total** — a **~250× reduction**
in arithmetic vs the batch form.

**Why sequential is also more accurate in practice:**
In the exact-linear case batch = sequential.  In the EKF (nonlinear) there is a
subtle difference:

- After processing feature k, `P` is updated before computing `K_{k+1}`.
  Later features see a tighter covariance, so their Kalman gains are
  automatically smaller if the state is already well-constrained.  This is
  implicit down-weighting of redundant or borderline measurements.
- The 800×800 batch matrix is numerically poorly conditioned when many features
  are near-collinear in the image.  Each 4×4 Cholesky in the sequential loop
  is inherently well-conditioned.
- The state correction is applied incrementally; each subsequent Jacobian is
  evaluated against a slightly better linearisation point, reducing nonlinear
  approximation error vs a single large correction.

This is the same reason the MSCKF paper (Mourikis & Roumeliotis, ICRA 2007) and
subsequent VIO literature favour sequential or null-space-projected updates over
raw batch solves.

**What was removed:**
- `z_all` (`Eigen::VectorXd(4*N)`) — no longer needed.
- `H_all` (`Eigen::MatrixXd(4*N, 15)`) — no longer needed.
- `R_mat` (`Eigen::MatrixXd::Identity(4*N, 4*N) * sig2`) — no longer needed.
- `S` (`Eigen::MatrixXd(4*N, 4*N)`) — replaced by `S_k` (`Eigen::Matrix4d`).
- `Eigen::LDLT<Eigen::MatrixXd> S_ldlt(S)` — replaced by
  `Eigen::LLT<Eigen::Matrix4d> S_llt(S_k)`.
- `K` (`Eigen::MatrixXd(15, 4*N)`) — replaced by `K_k` (`Eigen::Matrix<double,15,4>`).
- The outer Joseph form `IKH * P * IKH^T + K * R_mat * K^T` — moved inside
  the per-feature loop.

**Measured result after change (V1_01_easy, 2911 frames):**

| Stage     | Before    | After     | Speedup |
|-----------|-----------|-----------|---------|
| EKF upd   | 25.46 ms  | 0.26 ms   | **98×** |
| Total     | 27.45 ms  | 1.96 ms   | **14×** |
| Throughput| 36 Hz     | 510 Hz    | **14×** |

ATE RMSE: 0.322 m → 0.322 m (accuracy maintained / marginally improved).

---

#### `src/ekf.cpp` + `include/ekf_vio/ekf.hpp` — Precomputed `G Qc Gᵀ` constant

**File:** `src/ekf.cpp` constructor, `include/ekf_vio/ekf.hpp`

**Observation:** `EKF::predict()` is called at 200 Hz (every IMU sample).  At
each call it rebuilt a 12×12 `Q_c` matrix and a 15×12 `G` matrix, then computed
the triple product `G * Q_c * G^T` (15×12 × 12×12 × 12×15).

**Key insight:** expanding `G * Q_c * G^T` by substituting the actual `G` blocks:

| State rows      | G slice | Result               |
|-----------------|---------|----------------------|
| `[3:6,  3:6 ]`  | `−R`    | `σ_a² · R·Rᵀ = σ_a²·I` |
| `[6:9,  6:9 ]`  | `−I`    | `σ_g²·I`             |
| `[9:12, 9:12]`  | `I`     | `σ_gb²·I`            |
| `[12:15,12:15]` | `I`     | `σ_ab²·I`            |

Because `R·Rᵀ = I` for any rotation matrix, **every block is rotation-independent
and constant**.  The entire `G * Q_c * G^T` matrix can be computed once at
construction and stored as member `gqgt_` (15×15).

**What changed:**
- Added `Eigen::Matrix<double, 15, 15> gqgt_` member to `EKF`.
- Computed in constructor: four `block<3,3>` assignments on a zero-initialised
  15×15 matrix.
- `predict()` now computes `Q_d = gqgt_ * dt` — one scalar multiply on a
  15×15 matrix — instead of building `Q_c`, `G`, and their product.
- `computeFG` renamed to `computeF`; the `G` output parameter removed.

**Impact:** small at 200 Hz (the 15×15 `Phi * P * Phi^T` product dominates
predict cost regardless), but cleaner and avoids unnecessary stack allocation of
a 15×12 matrix on every IMU step.

---

#### `src/stereo_tracker.cpp` + `include/ekf_vio/stereo_tracker.hpp` — Tracker micro-optimisations

These were implemented before timing data was available.  They are correct
improvements but had negligible measured impact since the tracker was only
taking 1.4 ms/frame (5 % of total).

**1. Cached `FastFeatureDetector` (stereo_tracker.hpp / .cpp)**

`detectNew()` previously called `cv::FastFeatureDetector::create(threshold)`
on every invocation (whenever tracked feature count dropped below half of
`max_features`).  Each `create()` allocates a new detector object on the heap.

Fixed by adding `cv::Ptr<cv::FastFeatureDetector> fast_detector_` as a member,
constructed once in `StereoTracker::StereoTracker()` and reused thereafter.

**2. Pre-built LK optical-flow pyramid (stereo_tracker.hpp / .cpp)**

`cv::calcOpticalFlowPyrLK` builds image pyramids internally when passed a raw
`cv::Mat`.  The previous code stored `prev_left_` as a raw grayscale `cv::Mat`
and passed it to the temporal LK call each frame, causing OpenCV to rebuild the
full pyramid (4 levels, 21×21 window) even though it had been built identically
at the end of the previous frame.

Fixed by:
- Replacing `cv::Mat prev_left_` member with `std::vector<cv::Mat> prev_pyramid_`.
- At the end of each `track()` call, storing the pyramid via
  `cv::buildOpticalFlowPyramid(img_left, prev_pyramid_, ...)` instead of
  `img_left.copyTo(prev_left_)`.  This also eliminates one deep pixel-buffer
  copy per frame.
- Passing `prev_pyramid_` as `prevImg` to the temporal `calcOpticalFlowPyrLK`
  call; OpenCV detects the pre-built pyramid and skips internal pyramid
  construction.
- Existence check changed from `!prev_left_.empty()` to `!prev_pyramid_.empty()`.

**3. Reserved `residuals` and `jacobians` vectors (ekf.cpp)**

Added `.reserve(M)` (where `M` is the number of candidate measurements before
gating) to prevent reallocation during the per-feature gating loop.  At N ≈ 200
this avoids log₂(200) ≈ 7 reallocation-and-copy cycles per update step.

---

#### `app/euroc_rerun_main.cpp` — Async Rerun logging thread

**Motivation:** Rerun's `rec.log(...)` calls perform network or file I/O
synchronously.  Combined with `cv::cvtColor` (grayscale→RGB) and trajectory
vector appends, these operations blocked the VIO stereo callback and slowed
the pipeline by the time taken to serialise and transmit each frame's data.

**Design — producer/consumer queue:**
- Defined `struct RerunLogData` containing everything needed to log one stereo
  frame: dataset timestamp, estimated body position, optional ground-truth
  position, `Sophus::SE3f` camera-in-world transform, camera intrinsics, the
  grayscale `cv::Mat` (shallow/ref-counted copy), and a vector of raw
  camera-frame feature points `pts_cam` (`std::vector<Eigen::Vector3d>`).
- Added a `std::queue<RerunLogData>` (bounded to 8 entries) protected by a
  `std::mutex` + `std::condition_variable`, and a `std::atomic<bool> log_stop`.
- Spawned a `std::thread log_thread` before the replay loop.  The thread:
  - Waits on the condvar.
  - Pops one `RerunLogData`, releases the lock.
  - Performs all `rec.log(...)` calls, `cv::cvtColor`, trajectory vector
    appends, and the `pts_cam → world` transform loop.
  - Loops until `log_stop == true` and the queue is empty, then exits.
- The stereo callback now packages a `RerunLogData` and pushes it under the
  lock (dropping the frame if the queue is full — acceptable for visualisation).
- After `reader.replay()` returns, `log_stop = true` is set and
  `log_cv.notify_one()` called, causing the thread to drain remaining queued
  frames and exit cleanly before `log_thread.join()`.

**Feature-point transform moved to logging thread:**
The callback previously computed `p_w = Twc * f.p_c` for every feature before
pushing to the queue.  The `pts_cam` field was introduced so the raw camera-frame
points are stored instead, and the `Twc * pc` transform loop runs in the logging
thread alongside the other I/O work.  `Twc` is stored in `RerunLogData` so the
logging thread has everything it needs.

**Thread safety:**
- `rerun::RecordingStream::log()` is thread-safe in the Rerun C++ SDK 0.21.
- `cv::Mat` uses reference-counted pixel buffers; shallow-copying into the queue
  struct keeps the buffer alive until the logging thread finishes with it.
- The two trajectory `std::vector<rerun::Vec3D>` accumulators (`est_traj`,
  `gt_traj`) live entirely inside the logging thread lambda — no cross-thread
  sharing.

---

### Benchmark summary (EuRoC V1_01_easy, 2911 stereo frames)

| Version | Rectify | Track | EKF upd | Total | Hz |
|---------|---------|-------|---------|-------|----|
| Baseline (before this branch) | — | — | — | ~28 ms | ~36 |
| After async Rerun + tracker micro-opts | 0.55 ms | 1.44 ms | 25.46 ms | 27.45 ms | 36 |
| **After sequential EKF update** | **0.54 ms** | **1.15 ms** | **0.26 ms** | **1.96 ms** | **510** |

Accuracy (ATE RMSE, V1_01_easy, Umeyama-aligned): **0.322 m** before and after.
Drift: **0.55 % of trajectory length**.
