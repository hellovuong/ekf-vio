# Benchmarks

Results of the current code, measured with `euroc_runner` (Release, no visualisation) and
`scripts/evaluate_euroc.py` (RPE over 10 frames). The experiments behind single design choices are in the
[Mathematical Reference](ekf_vio_math.md), and older results are in the git history of this page.

- [TUM-VI](#tum-vi)
- [EuRoC](#euroc)
- [Runtime](#runtime)

## TUM-VI

ATE RMSE in metres, without loop closure. Ours: `config/tumvi_room.yaml` with `initialization.mode: auto` (no ground
truth at the start), stereo at 512 px, dataset calibration, mean over the runs. The SE(3) column also gives the
standard deviation. The first run is the plain one; each other run drops a random 5 % of the new corners. The other
systems are published filters, copied from their papers.

| Sequence | Ours, SE(3) | Ours, yaw-only | Runs | OpenVIO [1] | OpenVINS [2] | KSF [2] | SchurVINS [3] | Voxel-SVIO [4] | SP-VINS(O) [4] | Sphere-VIO [5] | ROVIO [6] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| room1 | 0.044 ± 0.001 | 0.044 | 2 | 0.034 | 0.06 | 0.05 | 0.048 | 0.07 | 0.05 | 0.043 | 0.16 |
| room2 | 0.033 ± 0.003 | 0.033 | 2 | 0.041 | 0.07 | 0.07 | 0.160 | 0.07 | 0.07 | 0.190 | 0.33 |
| room3 | 0.040 ± 0.002 | 0.041 | 2 | 0.064 | 0.08 | 0.07 | 0.066 | 0.06 | 0.07 | 0.118 | 0.15 |
| room4 | 0.020 ± 0.000 | 0.021 | 2 | 0.028 | 0.04 | 0.04 | 0.049 | 0.05 | 0.03 | 0.031 | 0.09 |
| room5 | 0.044 ± 0.001 | 0.047 | 2 | 0.068 | 0.08 | 0.10 | 0.054 | 0.09 | 0.07 | 0.066 | 0.12 |
| room6 | 0.011 ± 0.000 | 0.011 | 2 | 0.049 | 0.04 | 0.03 | 0.021 | 0.04 | 0.02 | 0.063 | 0.05 |
| corridor1 | 0.122 ± 0.011 | 0.170 | 2 | 0.241 | 0.47 | 0.79 | 0.329 | 0.29 | 0.19 | 0.247 | 0.47 |
| corridor2 | 0.271 ± 0.026 | 0.293 | 4 | 0.341 | 1.07 | 0.46 | 0.285 | 0.22 | 0.58 | 0.135 | 0.75 |
| corridor3 | 0.298 ± 0.041 | 0.336 | 2 | 0.381 | 0.47 | 0.74 | 0.555 | 0.26 | 0.34 | 0.373 | 0.85 |
| corridor4 | 0.047 ± 0.005 | 0.055 | 2 | 0.121 | 0.41 | 0.12 | 0.162 | 0.07 | 0.08 | 0.192 | 0.13 |
| corridor5 | 0.135 ± 0.003 | 0.144 | 2 | 0.262 | 0.32 | 0.42 | 0.274 | 0.25 | 0.24 | 0.213 | 2.09 |
| slides1 | 0.233 ± 0.045 | 0.236 | 2 | 0.325 | 0.84 | 1.26 |  |  |  |  | 13.73 |
| slides2 | 0.317 ± 0.026 | 0.342 | 2 | 0.496 | 1.08 | 1.34 |  |  |  |  | 0.81 |
| slides3 | 0.431 ± 0.087 | 0.433 | 2 | 1.149 | 1.66 | 2.86 |  |  |  |  | 4.68 |
| magistrale1 | 1.122 ± 0.102 | 1.132 | 4 | 2.441 | 3.40 | 1.73 |  |  |  |  | 4.52 |
| magistrale2 | 0.790 ± 0.057 | 0.790 | 2 | 1.230 | 2.40 | 10.18 |  |  |  |  | 13.43 |
| magistrale3 | 0.652 ± 0.115 | 0.655 | 2 | 2.354 | 2.32 | 1.09 |  |  |  |  | 14.80 |
| magistrale4 | 0.391 ± 0.117 | 0.397 | 4 | 2.311 | 3.50 | 8.10 |  |  |  |  | 39.73 |
| magistrale5 | 0.451 ± 0.233 | 0.452 | 2 | 1.392 | 2.98 | 1.81 |  |  |  |  | 3.47 |
| magistrale6 | 0.851 ± 0.124 | 0.869 | 4 | 2.084 | 1.86 | 2.10 |  |  |  |  | diverged |

Outdoors 5, 1.2 km: 5.159 ± 0.402 m (2 runs), not reported by these papers.

"Ours, yaw-only" aligns yaw and translation instead of the full rotation; compare it with [2], which does the same.
[1], [5] and [6] use SE(3); [3] and [4] do not state their alignment. [1] and [6] state 512 px input, the others do
not state it. An empty cell was not reported.

Ratio of our ATE to theirs, as a geometric mean over the shared sequences (below 1: ours is lower), with a 95 %
bootstrap interval over sequences. [2] is compared with our yaw-only column, the rest with SE(3):

| Published filter (stereo) | Sequences | Ratio | Ours lower on |
|---|---|---|---|
| OpenVIO [1] | 20 | 0.51 (0.41–0.63) | 19 |
| OpenVINS [2] | 20 | 0.34 (0.27–0.42) | 20 |
| KSF [2] | 20 | 0.33 (0.24–0.44) | 20 |
| SchurVINS [3] | 11 | 0.51 (0.38–0.65) | 11 |
| Voxel-SVIO [4] | 11 | 0.58 (0.45–0.75) | 9 |
| SP-VINS(O) [4] | 11 | 0.62 (0.55–0.69) | 11 |
| Sphere-VIO [5] | 11 | 0.51 (0.33–0.77) | 9 |
| ROVIO [6] | 19 | 0.14 (0.09–0.22) | 19 |

- Our settings were chosen on TUM-VI, so the lead may be smaller on new data.
- Most sequences have two runs, and the intervals do not cover the spread between runs.
- Outside the rooms the ground truth covers only the start and the end, so the ATE there is mostly end drift.

Sources: [1] [OpenVIO, Table IV](https://arxiv.org/abs/2610.41671) ·
[2] [KSF, Table XII](https://arxiv.org/abs/2012.15170) (also the source of the OpenVINS column) ·
[3] [SchurVINS, Table 2](https://openaccess.thecvf.com/content/CVPR2024/papers/Fan_SchurVINS_Schur_Complement-Based_Lightweight_Visual_Inertial_Navigation_System_CVPR_2024_paper.pdf) ·
[4] [SP-VINS, Table II](https://arxiv.org/abs/2511.18756) (it quotes Voxel-SVIO) ·
[5] [Sphere-VIO, Table II](https://arxiv.org/abs/2606.29910) ·
[6] [TUM VI benchmark, Table IV](https://arxiv.org/abs/1804.06120)

## EuRoC

`config/euroc.yaml`, whole sequences on the raw images, started from ground truth. Mean over four start frames (0, 2,
4 and 8 frames dropped):

| Sequence | ATE RMSE | RPE trans | RPE rot |
|---|---|---|---|
| V1_01_easy | 0.046 m | 2.27 cm | 0.232° |
| V1_02_medium | 0.048 m | 2.13 cm | 0.109° |
| V1_03_difficult | 0.043 m | 1.82 cm | 0.128° |
| V2_01_easy | 0.041 m | 1.10 cm | 0.107° |
| V2_02_medium | 0.039 m | 1.17 cm | 0.158° |

The settings were chosen on these five recordings. The machine hall sequences and V2_03 were not run.

## Runtime

TUM-VI room 1 on an Apple M5 (ARM), one thread, mean of three runs, before the track gate was tightened from 0.8 to
0.5 px:

| Stage | Time per frame |
|---|---|
| Tracking | 1.52 ms |
| Filter update | 1.29 ms |
| **Total** | **2.81 ms** |
