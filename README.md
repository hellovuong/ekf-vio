# EKF Visual-Inertial Odometry

[![CI](https://github.com/hellovuong/ekf-vio/actions/workflows/ci.yml/badge.svg)](https://github.com/hellovuong/ekf-vio/actions/workflows/ci.yml)
[![codecov](https://codecov.io/github/hellovuong/ekf-vio/graph/badge.svg?token=D3YZ4MI6M4)](https://codecov.io/github/hellovuong/ekf-vio)

Filter-based visual-inertial odometry for a **stereo camera and a 6-DOF IMU**. The estimator is a
**Schmidt-MSCKF**: a multi-state constraint Kalman filter over a window of keyframes and the newest
frames, with optional Schmidt ("consider") landmarks for features that outlive the window.

- One path for raw pinhole (radtan, EuRoC) and fisheye (equidistant, TUM-VI) stereo images
- Starts at rest or in motion without ground truth
- Optional online calibration of the IMU, the camera extrinsics and intrinsics, and the time offset
- C++23 with Eigen, Sophus and OpenCV; no ROS. Builds on macOS and Linux with Conan
- Live view and recordings in [Rerun](https://rerun.io)

[![Watch the demo](https://img.youtube.com/vi/1o1soGQvovo/maxresdefault.jpg)](https://youtu.be/1o1soGQvovo)

**Contents:** [Results](#results) · [Quick start](#quick-start) · [Running](#running) ·
[How it works](#how-it-works) · [Configuration](#configuration) · [Development](#development) ·
[Limitations](#limitations)

**More documentation:** [Mathematical Reference](docs/ekf_vio_math.md) ·
[Benchmarks](docs/benchmarks.md) · [Rerun viewer](docs/rerun_viewer.md) · [Changelog](CHANGELOG.md)

## Results

Mean ATE RMSE in metres on the 20 indoor TUM-VI sequences, stereo, without loop closure:

| Sequences | Ours | OpenVIO | OpenVINS |
|---|---|---|---|
| Rooms 1–6 | 0.032 | 0.047 | 0.062 |
| Corridors 1–5 | 0.175 | 0.269 | 0.548 |
| Slides 1–3 | 0.327 | 0.657 | 1.193 |
| Magistrales 1–6 | 0.709 | 1.969 | 2.743 |

Ours is the mean of two to four runs per sequence with `config/tumvi_room.yaml` and `initialization.mode: auto` (no
ground truth at the start), aligned in SE(3). The other columns are averages of published tables. OpenVINS was
aligned in yaw and translation only; with that alignment our corridor mean is 0.200 and the others change by at most
3 %. Our config was chosen on TUM-VI, so the lead may be smaller on new data. [Benchmarks](docs/benchmarks.md) has
every sequence, six more systems, the sources, confidence intervals, EuRoC and the runtime.

## Quick start

You need a C++23 compiler (GCC 13 or Apple clang 17: `build-essential` on Ubuntu 24.04, Xcode Command Line
Tools on macOS) and Python 3.10 or newer. Conan provides the libraries and CMake.

```bash
git clone https://github.com/hellovuong/ekf-vio.git && cd ekf-vio

# Python tools: Conan, the Rerun viewer, evaluation scripts
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# C++ dependencies (the first run builds OpenCV and Arrow, about 15 min)
conan install . -pr:a conan/profiles/macos --build=missing   # Linux: conan/profiles/linux

# Build and test
source build/Release/generators/conanbuild.sh                # puts Conan's CMake on PATH
cmake --preset conan-release
cmake --build --preset conan-release
ctest --preset conan-release --output-on-failure

# Run a EuRoC sequence (1 GB download) and evaluate it
bash scripts/download_testdata.sh V1_01_easy
./build/Release/euroc_runner ~/.cache/ekf-vio-data/V1_01_easy config/euroc.yaml
python3 scripts/evaluate_euroc.py --est euroc_traj.csv \
  --gt ~/.cache/ekf-vio-data/V1_01_easy/mav0/state_groundtruth_estimate0/data.csv \
  --out results/V1_01_easy
```

On a PC, `-DEKF_VIO_ARCH=x86-64-v3` (AVX2) or `native` at `cmake --preset` makes the filter about a quarter faster. The
default runs on every machine of the architecture. The results differ by rounding.

Options for `conan install`, passed as `-o "&:<option>=<value>"`:

| Option | Default | Effect |
|---|---|---|
| `with_rerun` | `True` | Rerun visualisation. `False` builds without Rerun and Arrow |
| `with_profiler` | `True` | easy_profiler blocks |
| `with_tests` | `True` | Unit tests and the `sim_nees` simulator tool |
| `coverage` | `False` | Coverage instrumentation (llvm-cov with Clang, gcov with GCC) |

- **Debug build** (dependencies stay in Release): add `-s "&:build_type=Debug"` and use the `conan-debug` presets.
- **Old build folder made with Makefiles**: delete `build/` once. The profiles use Ninja, and CMake cannot
  switch generators in place.
- **macOS**: the profile pins Apple clang, because a Homebrew LLVM on `PATH` mixes libc++ headers.

**Docker** (Ubuntu 24.04). Targets: `release` (optimised), `test` (Debug, unit tests, coverage), `viz` (with
Rerun) and `dev` (default, with an editor):

```bash
docker build --target test -t ekf-vio-test .
```

## Running

```
euroc_runner <sequence> [config] [options]
```

The runner reads a sequence in EuRoC format and writes the trajectory to `euroc_traj.csv`. Run it from the
repository root, because the default paths are relative.

| Option | Effect |
|---|---|
| `--spawn` | Open a Rerun viewer and stream to it |
| `--connect [url]` | Stream to a running viewer |
| `--save-rerun-file [file]` | Save a recording (default `ekf_vio.rrd`); never drops frames |
| `--layout <file.rbl>` | Use another viewer layout |
| `--debug` | Debug log, right image and the outcome of every feature in Rerun |
| `--profile [file]` | Write an easy_profiler capture (default `ekf_vio.prof`), opened with `profiler_gui` |
| `--log-dir <dir>` | Write the state, tracks, first-estimate diagnostics and calibration of the run |
| `--init-eval <file>` | Attempt a start in motion throughout the sequence, for `scripts/evaluate_init.py` |

If any calibration block is not `fixed`, the final estimates go to `calibration.yaml`. The tabs, plots and
colours of the viewer are explained in the [Rerun viewer guide](docs/rerun_viewer.md). The viewer must have
the version of the SDK (0.47.0), which `requirements-dev.txt` installs.

### TUM-VI

The runner works on the raw 512 × 512 fisheye images. Download, convert and run a room (1.7 GB download):

```bash
bash scripts/download_testdata.sh tumvi_room1
./build/Release/euroc_runner ~/.cache/ekf-vio-data/tumvi_room1 config/tumvi_room.yaml
python3 scripts/evaluate_euroc.py --est euroc_traj.csv \
  --gt ~/.cache/ekf-vio-data/tumvi_room1/mav0/state_groundtruth_estimate0/data.csv \
  --out results/tumvi_room1 --max-dt 0.06
```

`--max-dt 0.06` is needed because the converted ground truth is sampled at the 20 Hz image times. To convert a
[TUM-VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) export you already have:

```bash
python3 scripts/prepare_tumvi.py --src /path/to/dataset-room1_512_16 \
  --dst ~/.cache/ekf-vio-data/tumvi_room1
# Optional: IMU temperature, for the accelerometer temperature term
python3 scripts/tumvi_temperature.py --seq room1 --dst ~/.cache/ekf-vio-data/tumvi_room1
```

### Hilti 2026

The recordings of the [Hilti-Trimble SLAM Challenge 2026](https://huggingface.co/datasets/Hilti-Research/hilti-trimble-slam-challenge-2026)
are ROS 2 bags. The converter reads them without ROS and halves the images:

```bash
python3 scripts/prepare_hilti.py --bag rosbag.db3 --calibration kalibr_imucam_chain.yaml \
  --dst ~/.cache/ekf-vio-data/hilti_f2_1028_r2   # optional: --ground-truth <poses>.txt
./build/Release/euroc_runner ~/.cache/ekf-vio-data/hilti_f2_1028_r2 config/hilti_2026.yaml
```

The run needs no ground truth. The lens calibration is estimated while it runs (§13.4).

### Comparing changes

The error depends on the start frame, so one run says little about a change. Compare the mean and spread over
several starts, as CI does:

```bash
python3 scripts/run_multistart.py --runner build/Release/euroc_runner \
  --data ~/.cache/ekf-vio-data/tumvi_room1 --config config/tumvi_room.yaml --out results/tumvi_room1
python3 scripts/check_regression.py --metrics results/tumvi_room1/metrics.csv \
  --baselines test/regression/baselines.json --sequence tumvi_room1
```

On Linux, `python3 scripts/vio_observer.py` shows the CPU and memory use of a running `euroc_runner`.

## How it works

```
IMU ─────► [Sequencer] ─────► [Predict: RK4] ───────────┐
            orders by          ~200 Hz                  │
            exposure time                               ▼
              ▲                                 [Schmidt-MSCKF] ──► pose, calibration
              │                                  │      ▲
stereo ──► [StereoTracker] ◄── predicted motion ─┘      │
images      optical flow,                               │
            left-right match ───── feature tracks ──────┘
```

The section numbers refer to the [Mathematical Reference](docs/ekf_vio_math.md).

**State** (§1). The IMU error state has 18 dimensions: position, velocity, orientation (a rotation vector,
perturbed on the right), gyro bias, accelerometer bias and gyro scale. The covariance is ordered

```
[ IMU 18 | IMU intrinsics 15 | camera calibration 29 | clones 6N | landmarks 3M ]
```

where the two optional blocks are present only if something in them is not `fixed`. The camera calibration has
29 states for one stereo pair, in general 1 + 14 per camera (§8.1).

**Predict** (§2–6). The readings are corrected for bias, scale, misalignment and temperature,

```
ω = (I + D_g)(ω_meas − b_g),      a = (I + D_a)(a_meas − b_a − ΔT k_a)
ṗ = v,      v̇ = R a + g,      Ṙ = R [ω]×
```

and RK4 integrates the state, the transition matrix Φ and the process noise Q_d together, so that
`P ← Φ P Φᵀ + Q_d`. The rotation is integrated on SO(3).

**Track** (§15, 17–22). The filter predicts the camera motion to the next frame, and Lucas-Kanade flow starts
at the predicted pixels. A track is matched against its first patch, warped by the predicted motion, with the
flow as fallback. Outliers are rejected by the angle to the epipolar arc of the predicted motion. New FAST
corners, spread over a grid, are the ones that add most to the motion estimate. Left-right matching searches
the epipolar curve through the raw images.

**Update** (§9–10). Every frame clones the current pose. The window keeps the 2 newest frames and up to
`max_keyframes` keyframes, chosen by overlap, parallax and age. When a track ends or a keyframe that saw it
leaves, the filter

1. triangulates the point over all its views and linearises them: `r = H_x δx + H_f δp_f + n`;
2. projects onto the left nullspace of `H_f`, which removes the point: `r_o = H_o δx + n_o`;
3. gates the track with a χ² test and an optional limit on the residual RMS;
4. stacks the accepted tracks, compresses them by QR and applies one Kalman update.

Long tracks can become Schmidt landmarks: their uncertainty counts in every update, but their position is
never corrected. All Jacobians use first estimates, which keeps global position and yaw unobservable (§10.7).

**Start** (§11). `initialization.mode` selects `ground_truth` (the default in the shipped configs), `static`
(1 s at rest), `dynamic` (2 s in motion) or `auto`, which runs both and takes the first that succeeds. `held` uses
only the IMU, for a device that is held nearly still before the first image (§11.5).

## Configuration

| File | For |
|---|---|
| `config/euroc.yaml` | EuRoC, raw radtan pinhole pair |
| `config/tumvi_room.yaml` | TUM-VI, raw fisheye pair with the dataset calibration |
| `config/hilti_2026.yaml` | Hilti-Trimble SLAM Challenge 2026, two rolling-shutter fisheyes back to back |

The parameters that matter most:

| Parameter | Effect | EuRoC | TUM-VI |
|---|---|---|---|
| `imu.noise_gyro` | Gyro white noise [rad/s/√Hz] | 1.7e-4 | 1.6e-4 |
| `imu.noise_accel` | Accelerometer white noise [m/s²/√Hz] | 2.0e-3 | 2.8e-3 |
| `imu.gravity` | Local gravity [m/s²] | 9.81 | 9.8077 |
| `estimator.sigma_pixel` | Pixel noise per coordinate; larger trusts vision less | 1.5 | 1.0 |
| `estimator.max_keyframes` | Keyframes in the window | 5 | 10 |
| `estimator.max_landmarks` | Schmidt landmarks; 0 = window only | 20 | 0 |
| `estimator.gate_rms_px` | Reject tracks with a larger residual RMS [px]; 0 = off | 0 | 0.5 |
| `estimator.shift_gate_min_range` | Beyond this range [m], reject tracks whose stereo and motion depth disagree; 0 = off | 0 | 5 |
| `estimator.min_update_tracks` | Skip an update with fewer accepted residuals; 0 = off | 5 | 5 |
| `tracker.max_features` | More is slower | 150 | 150 |
| `initial_covariance` | Must match the accuracy of a ground-truth start | tight | tight pose, loose biases |

Take the IMU noise from an Allan variance analysis (e.g. `kalibr` or `imu_utils`). The comments in the config
files explain the other keys. A key that the runner does not know is ignored with a warning.

**Cameras.** `camera.units` lists the cameras to use, each as a stereo pair or alone. `[[0, 1]]`, the default, is
the pair cam0 and cam1; `[[0], [1]]` uses the same two as single cameras, for a rig whose views do not overlap;
`[[0, 1], [2], [3]]` adds two more. Camera N needs the blocks `cam<N>` and `T_BS<N>` and the folder `mav0/cam<N>`.
A rolling shutter needs `readout` in `cam<N>`, the time from the first to the last row in seconds (§8.2).
`tracker.max_features` counts per unit. Without a pair the filter cannot start in motion (§8.1, §11.5).

**Live map.** `map.max_points: 100` keeps long tracks in the filter as points and finds them again, also after a
break and in another camera, so a return to a known place removes drift. For rigs of single cameras;
off unless set (§24).

**Auxiliary IMUs.** `imu.auxiliary: [1, 2]` adds the IMUs in `mav0/imu1` and `mav0/imu2` to the base IMU `imu0`.
IMU N needs a block `imu<N>` inside `imu:` with its pose `T_BS` (IMU N to base IMU). The noise values default to
those of the base IMU, and `time_offset` and the priors `sigma_*` are optional. The filter estimates the pose,
the time offset, the biases and the gyro scale of each. They help mainly while the cameras see nothing (§23).

**Online calibration.** Each block under `calibration:` is `fixed`, `consider` (its uncertainty is used, its
value is kept) or `estimate`: `imu_intrinsics`, `imu_extrinsics`, `stereo_extrinsics`, `time_offset`,
`intrinsics` and `distortion`. The EuRoC config estimates the two extrinsics and the time offset, the TUM-VI
config also the IMU intrinsics, and the Hilti config all blocks of its single cameras.
These states have no process noise and become overconfident on real data, so check an estimated block against
ground truth (§13, §16).

## Development

| Path | Content |
|---|---|
| `include/ekf_vio/`, `src/` | The library: filter, tracker, camera models, initialisers |
| `app/` | `euroc_runner`: command line, run loop, analysis logs, Rerun |
| `test/` | Unit tests, the simulator (`sim/`) and the regression baselines |
| `scripts/` | Data preparation, evaluation and the viewer layout |
| `config/`, `conan/profiles/` | Run configurations and compiler profiles |
| `docs/` | Documentation, and the slides published on GitHub Pages (`index.html`) |

```bash
pre-commit install                                             # clang-format, whitespace, license header
pre-commit run --all-files
cmake --preset conan-release -DEKF_VIO_CLANG_TIDY=ON           # clang-tidy as part of the build
```

GitHub Actions runs on every pull request and on pushes to `main`:

| Workflow | What it does |
|---|---|
| `ci.yml` | macOS build with clang-tidy, unit tests, coverage; pre-commit hooks |
| `regression.yml` | Linux/GCC build, then accuracy limits on EuRoC V1_01 and V1_02 and on TUM-VI rooms 1–3 (six starts each). Also every Monday. Skipped if only `docs/` or Markdown files change |

After an intended change of accuracy, start `regression.yml` by hand with "Update baseline".

## Limitations

- **No loop closure.** Drift accumulates over long runs.
- **Overconfident on real data.** The errors on TUM-VI are larger than the covariance says, and calibration
  states differ between sequences by many times their σ (§10.8, §16).
- **Tracking errors are not white.** They are heavy-tailed, correlated in time and between the left and right
  image, while the filter assumes independent noise.
- **Landmarks are short-lived.** The tracker cannot recognise a feature it has lost, so Schmidt landmarks do
  not reduce long-term drift.
- **Fisheye edges** seem to carry a systematic error. The outlier gate is strict there for now (§19).
- **Rolling shutter only for single cameras.** A stereo pair must have a global shutter (§8.2).

## License

BSD 3-Clause, see [LICENSE](LICENSE).
