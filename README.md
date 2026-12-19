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
  - [Update Step — Stereo Reprojection](#update-step-stereo-reprojection)
- [Feature Tracker](#feature-tracker)
- [Stereo Visual Odometry](#stereo-visual-odometry)
- [File Layout](#file-layout)
- [Dependencies](#dependencies)
- [Building](#building)
  - [ROS 2 Workspace](#ros-2-workspace-full-build)
  - [Docker](#docker)
- [Running](#running)
  - [ROS 2 Node](#ros-2-node-have-not-tested)
  - [Standalone EuRoC Runner](#standalone-euroc-runner-tested-with-v1_01_easy)
  - [Rerun Visualization](#rerun-visualization-requires--dwith_rerunon)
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

A filter-based **EKF-VIO** system for a **stereo camera + 6-DOF IMU** rig,
written in modern C++20 with Eigen, Sophus, spdlog, and ROS 2.

Includes a standalone **keyframe-based stereo VO** pipeline and offline
evaluation tools for the [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets).

---

## Architecture

```
/imu/data  ──► [EKF PREDICT]  @ ~200 Hz
                     │
/cam/left  ──► [StereoRectifier] ──► [StereoTracker] ──► triangulated features
/cam/right          │                       │
                    │              ┌────────┴──────────┐
                    ▼              ▼                    ▼
              [EKF UPDATE]   [StereoVO]          /vio/odometry
              (tightly-coupled  (keyframe PnP /
               reprojection)     3D-3D alignment)
```

---

## Benchmarks

Measured on **EuRoC V1_01_easy** (2911 stereo frames, 29 120 IMU samples)
running the standalone `euroc_runner` binary (`RelWithDebInfo`, single thread,
no visualisation).

### Runtime — per-stage breakdown

| Stage | ms / frame | Share |
|---|---|---|
| Stereo rectification | 0.54 ms | 28 % |
| Feature tracking (LK + RANSAC + triangulation) | 1.15 ms | 59 % |
| EKF visual update (sequential Kalman) | 0.26 ms | 13 % |
| **Total** | **1.96 ms** | — |
| **Throughput** | **510 Hz** | — |

### Accuracy — EuRoC V1_01_easy

```
====================================================
  EKF-VIO Evaluation Report
====================================================

               Trajectory Statistics
----------------------------------------------------
  GT  trajectory length :    58.5617 m
  Est trajectory length :    58.5617 m
  Scale factor (Umeyama):   1.000000

        ATE — Absolute Trajectory Error [m]
----------------------------------------------------
  RMSE   :   0.302531
  Mean   :   0.272811
  Median :   0.263252
  Std    :   0.130763
  Min    :   0.026047
  Max    :   0.629476

             RPE — Relative Pose Error
----------------------------------------------------
  Trans RMSE  :   0.040809 m
  Trans Mean  :   0.035909 m
  Trans Median:   0.034126 m
  Rot   RMSE  :   0.173929 deg
  Rot   Mean  :   0.132241 deg
  Rot   Median:   0.127442 deg

                       Drift
----------------------------------------------------
  ATE RMSE / GT length :     0.5166 %
====================================================
```

---

## State Vector

The filter maintains a **16-dimensional nominal state** and a
**15-dimensional error state** (used for the covariance matrix):

| Variable | Symbol | Dim | Description |
|---|---|---|---|
| Position | `p` | 3 | World frame (ENU) |
| Velocity | `v` | 3 | World frame |
| Orientation | `q` | 4 | Quaternion, world←body |
| Gyro bias | `b_g` | 3 | Body frame |
| Accel bias | `b_a` | 3 | Body frame |

The **error state** δx ∈ ℝ¹⁵ uses a rotation-vector for orientation error
(SO(3) parameterisation via Sophus), shrinking the quaternion's 4 DOF down to 3.

---

## Mathematics

### Predict Step — RK4 IMU Integration

The IMU drives the filter at ~200 Hz.  Bias-corrected inputs:

```
ω_c = ω_meas − b_g        (angular velocity)
a_c = a_meas − b_a        (specific force)
```

Continuous-time kinematics (nominal state):

```
ṗ = v
v̇ = R_wb · a_c + g        (specific force rotated to world + gravity)
Ṙ = R_wb · [ω_c]×         (rotation ODE on SO(3))
ḃ_g = 0,  ḃ_a = 0         (random-walk biases, driven by noise only)
```

**4th-order Runge-Kutta** integrates the nominal state (p, v, R), the
error-state transition matrix Φ, and the discrete noise matrix Q_d
simultaneously as a single coupled ODE system.  After one IMU interval dt:

```
P_new = Φ · P_old · Φᵀ + Q_d
```

Rotation is integrated exactly on SO(3) via the matrix exponential — no
small-angle approximation.  This gives O(dt⁵) local truncation error on
the state and O(dt⁴) on the covariance, which is more than adequate at 200 Hz.

See the [Mathematical Reference](docs/ekf_vio_math.md#4-predict--full-rk4-integration)
for the complete derivation including the Lyapunov noise ODE, bracketed IMU
interpolation, and all four RK4 stage evaluations.

---

### Update Step (Stereo Reprojection)

For each tracked feature with 3-D position `p_c` in the left-camera frame:

**Left camera projection:**
```
u_l = fx · X/Z + cx
v_l = fy · Y/Z + cy
```

**Right camera projection** (rectified stereo, baseline b):
```
u_r = fx · (X - b)/Z + cx
v_r = v_l                       (epipolar aligned)
```

**Residual:** `z = [u_l, v_l, u_r]ᵀ - h(x)`  (`v_r` duplicates `v_l` under rectified matching)

**Kalman Update (Joseph form for numerical stability):**
```
S = H P Hᵀ + R
K = P Hᵀ S⁻¹
δx  = K · z
P  = (I - KH) P (I - KH)ᵀ + K R Kᵀ
```

State boxplus (orientation via SO(3) exponential map):
```
q  ← expSO3(δθ) ⊗ q
p  ← p + δp
v  ← v + δv
```

---

## Feature Tracker

The `StereoTracker` uses:
1. **FAST** corner detection for new features (masked around existing tracks)
2. **Lucas-Kanade** optical flow for temporal tracking (left_prev → left_curr)
3. **LK flow** for stereo matching (left_curr → right_curr, constrained to same row)
4. **Fundamental matrix RANSAC** for outlier rejection
5. **Stereo triangulation** (rectified formula) for 3-D initialisation

---

## Stereo Visual Odometry

The `StereoVO` module provides a standalone keyframe-based pipeline:
1. Match tracked features against keyframe landmarks by persistent ID
2. Estimate motion via **3D-3D SVD alignment** (Horn's method) with RANSAC
3. Motion sanity check (reject implausible translation/rotation jumps)
4. Keyframe management (spawn new keyframe when tracking ratio drops; keep the old one through a
   single rejected motion, restart from the current frame if rejection persists)

The VO pose can be fused into the EKF via `updateFromPose()` for
loosely-coupled integration.

---

## File Layout

```
ekf-vio/
├── include/ekf_vio/
│   ├── types.hpp              # State, ImuData, Feature, StereoCamera structs
│   ├── math_utils.hpp         # skew(), expSO3(), logSO3(), boxplus() via Sophus
│   ├── ekf.hpp                # EKF class (predict + update)
│   ├── stereo_tracker.hpp     # LK tracking, triangulation, RANSAC
│   ├── stereo_vo.hpp          # Keyframe-based stereo VO
│   ├── stereo_rectifier.hpp   # Stereo rectification from calibration config
│   ├── euroc_reader.hpp       # EuRoC MAV dataset reader
│   ├── config.hpp             # YAML config loader (camera, IMU, tracker, VO, EKF)
│   └── logging.hpp            # Thin spdlog wrapper
├── src/
│   ├── ekf.cpp                # EKF predict + update implementations
│   ├── stereo_tracker.cpp     # LK tracking, triangulation, RANSAC
│   ├── stereo_vo.cpp          # Keyframe VO (PnP / 3D-3D alignment)
│   ├── stereo_rectifier.cpp   # OpenCV stereo rectification
│   └── euroc_reader.cpp       # CSV parsing + timeline merge
├── app/
│   ├── vio_node.cpp           # ROS 2 VIO node
│   ├── euroc_main.cpp         # Standalone EuRoC runner (EKF-VIO; Rerun optional)
│   └── euroc_vo_main.cpp      # Standalone EuRoC runner (VO-only)
├── test/
│   ├── ekf_test.cpp           # EKF unit tests (GTest)
│   ├── stereo_tracker_test.cpp
│   ├── stereo_vo_test.cpp
│   └── regression/
│       └── baselines.json     # RPE regression thresholds per sequence
├── config/
│   └── euroc.yaml             # Parameters for EuRoC dataset
├── launch/
│   └── vio.launch.py          # ROS 2 launch file
├── scripts/
│   ├── evaluate_euroc.py      # ATE/RPE evaluation + trajectory plots
│   ├── check_regression.py    # RPE regression gate (used by CI)
│   ├── download_testdata.sh   # Download EuRoC sequences for regression CI
│   ├── compare_vo_vio.py      # Compare VO vs VIO trajectories
│   └── vio_observer.py        # Live CPU/RSS monitor for a running VIO process
├── docs/
│   ├── ekf_vio_math.md        # Complete mathematical reference
│   └── results/               # RPE/ATE plots and trajectory CSVs
├── Dockerfile                 # Multi-stage: deps → build → release → test → dev
├── CMakeLists.txt
├── package.xml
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
| ROS 2 Jazzy | — | `rclcpp`, `sensor_msgs`, `cv_bridge`, `tf2_ros`, etc. |
| Rerun C++ SDK | 0.19.0 (optional) | Live trajectory + feature visualization (`-DWITH_RERUN=ON`, fetched automatically via CMake FetchContent) |

---

## Building

### ROS 2 Workspace (full build)

```bash
# 1. Place in your ROS 2 workspace
cd ~/ros2_ws/src
git clone https://github.com/hellovuong/ekf-vio.git

# 2. Install dependencies
sudo apt install \
  ros-jazzy-cv-bridge ros-jazzy-message-filters ros-jazzy-tf2-ros \
  libeigen3-dev libopencv-dev libspdlog-dev libyaml-cpp-dev

# 3. Install Sophus (header-only, not in Ubuntu apt repos)
git clone --depth 1 --branch 1.22.10 https://github.com/strasdat/Sophus.git /tmp/sophus
cmake -S /tmp/sophus -B /tmp/sophus/build -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF
sudo cmake --build /tmp/sophus/build --target install

# 4. Build
cd ~/ros2_ws
colcon build --packages-select ekf_vio --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash

# Optional: build with Rerun visualization support (downloads SDK automatically)
colcon build --packages-select ekf_vio \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DWITH_RERUN=ON
```

### Docker

The Dockerfile is multi-stage (`deps` → `build` → `release` → `test` → `dev`):

| Target | Build type | Use case |
|--------|-----------|----------|
| `build` | Debug + coverage | Unit-test CI |
| `release` | Release, no coverage | Regression / benchmarks |
| `test` | Debug + coverage | Runs GTest suite + lcov |
| `dev` | — | Local development (nvim, rosdep) |

```bash
# Local development (default target — includes nvim, rosdep, etc.)
docker build -t ekf-vio-dev .
docker run -it --rm -v $(pwd):/workspace/src/ekf-vio ekf-vio-dev

# Build + test only (same as CI unit-test job)
docker build --target test -t ekf-vio-test .

# Optimised build for regression / profiling
docker build --target release -t ekf-vio:release .
```

---

## Running

### ROS 2 Node (Have not tested)

```bash
# Terminal 1 — launch VIO
ros2 launch ekf_vio vio.launch.py config:=src/ekf_vio/config/euroc.yaml

# Terminal 2 — play bag
ros2 bag play MH_01_easy.bag

# Terminal 3 — visualise
rviz2
# Add: TF, Odometry (/vio/odometry), Image (/camera/left/image_raw)
```

### Standalone EuRoC Runner (Tested with V1_01_easy)

```bash
# EKF-VIO (IMU + stereo)
./install/lib/ekf_vio/euroc_runner /path/to/MH_01_easy config/euroc.yaml

# VO-only (stereo, no IMU)
./install/lib/ekf_vio/euroc_vo_runner /path/to/MH_01_easy config/euroc.yaml
```

Both runners output `euroc_traj.csv` for evaluation.

### Rerun Visualization (requires `-DWITH_RERUN=ON`)

```bash
# Stream live to Rerun desktop app (Linux, same machine)
./install/lib/ekf_vio/euroc_runner /path/to/V1_01_easy config/euroc.yaml \
  --connect 127.0.0.1:9876

# Save to file for replay anywhere (cross-platform)
./install/lib/ekf_vio/euroc_runner /path/to/V1_01_easy config/euroc.yaml \
  --save-rerun-file ekf_vio.rrd
```

Logged channels: GT trajectory (green), EKF trajectory (red), body position (blue), left camera image, 2D feature tracks, 3D landmarks in world frame.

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

# Compare VO vs VIO
python3 scripts/compare_vo_vio.py vo_traj.csv vio_traj.csv gt_data.csv
```

---

## Testing

Tests use Google Test via `ament_cmake_gtest`:

```bash
cd ~/ros2_ws
colcon build --packages-select ekf_vio --cmake-args -DBUILD_TESTING=ON
colcon test --packages-select ekf_vio --return-code-on-test-failure
colcon test-result --verbose
```

---

## Tuning Guide

| Parameter | Effect | Start value |
|---|---|---|
| `sigma_gyro` | Trust IMU gyro | 1.7e-4 rad/s/√Hz |
| `sigma_accel` | Trust IMU accel | 2e-3 m/s²/√Hz |
| `sigma_pixel` | Trust visual measurements | 1.5 px |
| `max_features` | More = more robust, slower | 200–400 |
| Initial `P` | Filter convergence speed | Identity × 1e-6 |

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
- **gitleaks** — secret scanning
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
# Run clang-tidy (requires compile_commands.json)
colcon build --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
clang-tidy -p build/ekf_vio src/*.cpp
```

### CI

GitHub Actions runs on every push/PR to `main`:

| Workflow | Trigger | What it does |
|----------|---------|--------------|
| `ci.yml` | push / PR | `docker build --target test` — builds (Debug + coverage) and runs GTest suite |
| `ci.yml` | push / PR | **lint** — all pre-commit hooks |
| `regression.yml` | push / PR / Monday 03:00 UTC / manual | `docker build --target release` — runs `euroc_runner` on EuRoC sequences, gates on RPE baselines |

Docker layer caching (`type=gha`) keeps subsequent CI runs fast.

The regression workflow can be triggered manually from the GitHub Actions UI
("Run workflow") with an optional sequence selector and an "Update baseline"
checkbox to pin new RPE values after an intentional improvement.

---

## Known Limitations & Next Steps

- **No loop closure** — drift accumulates over long runs.  Add a pose-graph backend (e.g. g2o / GTSAM).
- **Linearisation errors** — For aggressive motion consider an **MSCKF** (multi-state constraint) or **iSAM2**.
- **Initialisation** — Currently sets identity attitude or uses ground truth.  Add a proper static initialiser that averages the first N IMU readings to estimate gravity direction.
- **Camera-IMU calibration** — Use `kalibr` to get accurate `T_cam_imu` and time-offset.
- **Rolling shutter** — If your camera has a rolling shutter, add per-row time correction.

---

## License

BSD 3-Clause — see [LICENSE](LICENSE).
