# Benchmarks

Measured with `euroc_runner` (Release, no visualisation) and `scripts/evaluate_euroc.py` (RPE over 10
frames). Each section says which state of the code and which start it used. The experiments behind
single design choices are in the [Mathematical Reference](ekf_vio_math.md).

- [TUM-VI: comparison with published filter-based VIO](#tum-vi-comparison-with-published-filter-based-vio)
- [TUM-VI: refitted right camera](#tum-vi-refitted-right-camera)
- [TUM-VI: reference patches and selection by information](#tum-vi-reference-patches-and-selection-by-information)
- [TUM-VI: stricter track gate](#tum-vi-stricter-track-gate)
- [TUM-VI: sensor model](#tum-vi-sensor-model)
- [EuRoC: one path with TUM-VI](#euroc-one-path-with-tum-vi)
- [EuRoC: Schmidt-MSCKF against the former EKF](#euroc-schmidt-msckf-against-the-former-ekf)
- [Runtime per stage](#runtime-per-stage)

## TUM-VI: comparison with published filter-based VIO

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

## TUM-VI: refitted right camera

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

## TUM-VI: reference patches and selection by information

The front end of sections 21 and 22 of the [Mathematical Reference](ekf_vio_math.md) with 150 features, against
`main` at `f69ad45` with 300. `config/tumvi_room.yaml`, `initialization.mode: auto`, dataset calibration. ATE RMSE
in metres, SE(3), mean ± standard deviation over runs. Run 0 is the plain run; each other run drops a random 5 %
of the new corners, to show the run-to-run spread.

| Sequence | Before | After | Ratio | Runs |
|---|---|---|---|---|
| room1 | 0.045 ± 0.001 | 0.039 ± 0.001 | 0.86 | 4 / 2 |
| room2 | 0.039 ± 0.002 | 0.037 ± 0.002 | 0.95 | 3 / 2 |
| room3 | 0.061 ± 0.002 | 0.038 ± 0.000 | 0.63 | 3 / 2 |
| room4 | 0.023 ± 0.002 | 0.020 ± 0.000 | 0.88 | 2 / 2 |
| room5 | 0.075 ± 0.003 | 0.045 ± 0.003 | 0.59 | 2 / 2 |
| room6 | 0.029 ± 0.002 | 0.011 ± 0.001 | 0.39 | 2 / 2 |
| corridor1 | 0.386 ± 0.047 | 0.174 ± 0.017 | 0.45 | 3 / 2 |
| corridor2 | 0.174 ± 0.014 | 0.153 ± 0.048 | 0.88 | 2 / 2 |
| corridor3 | 0.270 ± 0.041 | 0.270 ± 0.063 | 1.00 | 2 / 2 |
| corridor4 | 0.072 ± 0.000 | 0.065 ± 0.003 | 0.91 | 2 / 2 |
| corridor5 | 0.345 ± 0.149 | 0.175 ± 0.047 | 0.51 | 2 / 2 |
| slides1 | 0.314 ± 0.032 | 0.234 ± 0.011 | 0.74 | 3 / 2 |
| slides2 | 0.680 ± 0.125 | 0.366 ± 0.093 | 0.54 | 2 / 2 |
| slides3 | 1.297 ± 0.187 | 0.581 ± 0.023 | 0.45 | 3 / 2 |
| magistrale1 | 2.116 ± 0.316 | 1.415 ± 0.116 | 0.67 | 2 / 2 |
| magistrale2 | 0.577 ± 0.097 | 0.852 ± 0.168 | 1.48 | 6 / 6 |
| magistrale3 | 0.435 ± 0.099 | 0.651 ± 0.085 | 1.50 | 6 / 6 |
| magistrale4 | 1.286 ± 0.060 | 0.549 ± 0.208 | 0.43 | 2 / 2 |
| magistrale5 | 1.061 ± 0.015 | 0.500 ± 0.109 | 0.47 | 3 / 6 |
| magistrale6 | 0.873 ± 0.282 | 0.733 ± 0.043 | 0.84 | 3 / 2 |
| outdoors5 (1.2 km) | 8.97 ± 0.55 | 5.69 ± 1.71 | 0.63 | 3 / 2 |

ATE ratio, geometric mean over sequences with a 95 % bootstrap interval:

| | Sequences | Ratio | Better on |
|---|---|---|---|
| Rooms | 6 | 0.69 (0.52–0.85) | 6 |
| Corridors | 5 | 0.71 (0.53–0.94) | 4, corridor 3 equal |
| Slides | 3 | 0.56 (0.45–0.74) | 3 |
| Magistrales | 6 | 0.79 (0.54–1.20) | 4 |
| Outdoors 5 | 1 | 0.63 | 1 |
| All | 21 | 0.70 (0.60–0.83) | 18 |
| Not used to choose the settings | 12 | 0.71 (0.57–0.87) | 10 |

- The feature count was chosen on rooms 1–3, corridor 1, slides 1 and 3, magistrales 2 and 5 and outdoors 5. The
  other 12 sequences were run once the settings were fixed.
- Outside the rooms the ground truth covers only the start and the end, so the ATE there is mostly end drift.
- **Magistrales 2 and 3 get about 50 % worse** (six runs each). The cause is not known. On magistrale 2, parts of the
  big hall come out 2 to 5 % longer than before; there is no ground truth in the hall, so which length is right is
  not known. The refitted right camera does not remove the difference. The parts, tested alone with a prototype (2 to
  3 runs each): 150 features chosen by grid 1.45 m, 150 chosen by information 0.79 m, reference patches with 300
  features chosen by grid 0.88 m. The longer path comes with the reference patches.
- Single runs on the magistrales mislead: a difference of one feature grows to tenths of a metre by the end.
- Time per frame on room 1, one thread, mean of 3 runs on an Apple M5 (ARM): tracking 3.61 to 1.52 ms, update 1.89 to
  1.29 ms, total 5.51 to 2.81 ms. About 1.8 of the factor 2.4 in tracking comes from having fewer features. Measured
  at `4f38787`, before the last fixes of this change.

## TUM-VI: stricter track gate

`estimator.gate_rms_px` 0.5 against 0.8 px, everything else as in `config/tumvi_room.yaml`,
`initialization.mode: auto`, dataset calibration. ATE RMSE in metres, SE(3), mean ± standard deviation over runs;
each run after the first drops a random 5 % of the new corners.

| Sequence | 0.8 px | 0.5 px | Ratio | Runs |
|---|---|---|---|---|
| room1 | 0.038 ± 0.002 | 0.044 ± 0.001 | 1.14 | 3 / 2 |
| room2 | 0.037 ± 0.001 | 0.033 ± 0.003 | 0.90 | 3 / 2 |
| room3 | 0.038 ± 0.000 | 0.040 ± 0.002 | 1.04 | 2 / 2 |
| room4 | 0.020 ± 0.000 | 0.020 ± 0.000 | 1.00 | 2 / 2 |
| room5 | 0.045 ± 0.003 | 0.044 ± 0.001 | 0.99 | 2 / 2 |
| room6 | 0.011 ± 0.001 | 0.011 ± 0.000 | 1.00 | 2 / 2 |
| corridor1 | 0.169 ± 0.015 | 0.122 ± 0.011 | 0.72 | 3 / 2 |
| corridor2 | 0.163 ± 0.040 | 0.271 ± 0.026 | 1.67 | 4 / 4 |
| corridor3 | 0.270 ± 0.063 | 0.298 ± 0.041 | 1.10 | 2 / 2 |
| corridor4 | 0.061 ± 0.007 | 0.047 ± 0.005 | 0.76 | 3 / 2 |
| corridor5 | 0.175 ± 0.047 | 0.135 ± 0.003 | 0.77 | 2 / 2 |
| slides1 | 0.238 ± 0.010 | 0.233 ± 0.045 | 0.98 | 3 / 2 |
| slides2 | 0.394 ± 0.081 | 0.317 ± 0.026 | 0.81 | 3 / 2 |
| slides3 | 0.581 ± 0.023 | 0.431 ± 0.087 | 0.74 | 2 / 2 |
| magistrale1 | 1.524 ± 0.228 | 1.122 ± 0.102 | 0.74 | 4 / 4 |
| magistrale2 | 0.852 ± 0.168 | 0.790 ± 0.057 | 0.93 | 6 / 2 |
| magistrale3 | 0.651 ± 0.085 | 0.652 ± 0.115 | 1.00 | 6 / 2 |
| magistrale4 | 0.509 ± 0.172 | 0.391 ± 0.117 | 0.77 | 4 / 4 |
| magistrale5 | 0.500 ± 0.109 | 0.451 ± 0.233 | 0.90 | 6 / 2 |
| magistrale6 | 0.720 ± 0.068 | 0.851 ± 0.124 | 1.18 | 4 / 4 |
| outdoors5 | 5.689 ± 1.712 | 5.159 ± 0.402 | 0.91 | 2 / 2 |

| Geometric mean of the ratios | Sequences | Ratio (95 % bootstrap over sequences) | Better on |
|---|---|---|---|
| Rooms | 6 | 1.01 (0.95–1.07) | 3 |
| Corridors | 5 | 0.95 (0.75–1.30) | 3 |
| Slides | 3 | 0.84 (0.74–0.98) | 3 |
| Magistrales | 6 | 0.91 (0.80–1.03) | 4 |
| All, with outdoors 5 | 21 | 0.94 (0.86–1.02) | 14 |

- **The gain over all sequences is not established**: the interval includes 1. The gate was the best of nine
  settings tried on magistrale 1, so that sequence is not an independent test; without it the mean ratio is 0.95.
- On magistrale 1 the end error is mostly heading, which builds up slowly over 770 s. It is 3.4–6.3° at 0.8 px (four
  runs) and 2.8–3.8° at 0.5 px (four runs). ATE falls steadily with the gate: 1.52, 1.28, 1.12 and 1.06 m at 0.8,
  0.65, 0.5 and 0.4 px.
- **Corridor 2 gets 67 % worse** (four runs each, no overlap) and magistrale 6 18 %. The reason is not known.
- 0.4 px is worse than 0.5 px on five of the six sequences where both were run (corridors 1 and 2, slides 2
  and 3, magistrales 1 and 4).
- `config/tumvi_refit.yaml` gets the same value, but was not run with it.

## TUM-VI: sensor model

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
settings or start frames, so its numbers rank configurations only roughly. Details and the analysis are in the [Mathematical Reference](ekf_vio_math.md), sections 13–16.

## EuRoC: one path with TUM-VI

EuRoC used to be rectified first and matched along the image rows, with a tracker of its own. It now runs on the raw
images through the tracker, matcher and tracker settings of TUM-VI (`config/euroc.yaml`: 150 features by information,
reference patches, epipolar gate). Whole sequences from ground truth, mean over four start frames (0, 2, 4 and 8
frames dropped):

| Sequence | ATE before | ATE now | Ratio | RPE trans before / now | RPE rot before / now |
|---|---|---|---|---|---|
| V1_01_easy | 0.051 m | **0.046 m** | 0.90 | 2.26 / 2.27 cm | 0.234° / 0.232° |
| V1_02_medium | **0.042 m** | 0.048 m | 1.13 | 1.99 / 2.13 cm | 0.144° / 0.109° |
| V1_03_difficult | 0.073 m | **0.043 m** | 0.59 | 2.00 / 1.82 cm | 0.133° / 0.128° |
| V2_01_easy | 0.057 m | **0.041 m** | 0.72 | 1.09 / 1.10 cm | 0.121° / 0.107° |
| V2_02_medium | 0.103 m | **0.039 m** | 0.38 | 1.53 / 1.17 cm | 0.165° / 0.158° |

The geometric mean of the ATE ratios is 0.70. The five recordings are few, and the settings below were chosen on
them. The machine hall sequences and V2_03 were not run.

**The calibration must be estimated.** With the calibration of the data set fixed, only 9 % (V2_01) and 6 % (V2_02) of
the features find a right match, against 71–81 % in V1, and the ATE is 0.075 and 0.097 m (start 0). The filter puts
the left-right rotation of both V2 recordings 3.7 mrad about the baseline away from the data set's value, 1.7 px at
the image centre, and 0.2 mrad in V1. Start 0 and 4, geometric mean of the ATE ratios to the former path:

| Estimated | ATE ratio | RPE rot ratio |
|---|---|---|
| left-right | 0.75 | 0.88 |
| **left-right, camera-IMU, time offset** (shipped) | 0.69 | 0.90 |
| and IMU intrinsics, as on TUM-VI | 0.76 | 1.01 |

The former path had its calibration fixed, so this compares the shipped settings of the two, not the front ends alone.

## EuRoC: Schmidt-MSCKF against the former EKF

Started from ground truth. These runs predate the frontend work: with the motion prior and grid
detection the ATE on the 60 s subsets is 0.051 m (V1_01) and 0.034 m (V1_02), one run each
([math](ekf_vio_math.md), section 18).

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

## Runtime per stage

V1_01_easy on a cloud VM, single thread, before the frontend work. Tracking on TUM-VI room 1 now takes
12.4 ms per frame ([math](ekf_vio_math.md), section 19).

| Stage | ms / frame |
|---|---|
| Stereo rectification (since removed) | 1.7 ms |
| Feature tracking (LK + RANSAC + triangulation) | 6.0 ms |
| MSCKF update (11 clones, ≤ 20 landmarks) | 3.3 ms |
| **Total** | **11 ms (90 Hz)** |

Without landmarks the update takes 2.5 ms.

These numbers are from the former window of the 11 newest frames. On an Apple-silicon Mac
the update takes 0.47 ms per frame with the keyframe window and took 0.76 ms before (TUM-VI rooms 1–3).

The former EKF update cost 0.26 ms on a faster desktop (total 1.96 ms there); the stage
shares above are the comparable figure.
