# Rerun viewer context

How `euroc_runner` shows the VIO pipeline in [Rerun](https://rerun.io), what each view
means, and how to change it. Written for people and for AI assistants working on this
project.

## Files

| File | Role |
|---|---|
| `app/run_options.cpp` | Parses the options |
| `app/euroc_runner.cpp` | Fills one `VioFrame` per stereo frame |
| `app/rerun_logger.{hpp,cpp}` | All Rerun calls; runs on its own thread |
| `scripts/rerun_layout.py` | Defines the tabs and writes `config/ekf_vio.rbl` |
| `config/ekf_vio.rbl` | Generated layout, sent to the viewer at startup. Do not edit by hand |
| `include/ekf_vio/stereo_tracker.hpp` | `lastStats()`, `setDiagnostics()`, `lastDiagnostics()` |
| `include/ekf_vio/schmidt_msckf.hpp` | The same for the filter, plus `lastLandmarkDiagnostics()` |

## Running

Use a Rerun viewer of the same version as the C++ SDK (0.47.0), e.g. the one installed by
`requirements-dev.txt`. Check with `rerun --version`: an older `rerun` may come first on
`PATH`. Run from the repository root, because the layout path is relative.

```bash
# Save to a file, then open it
build/Release/euroc_runner <dataset_dir> config/euroc.yaml --save-rerun-file ekf_vio.rrd --debug
rerun ekf_vio.rrd

# Stream live to a viewer that is already running
rerun &
build/Release/euroc_runner <dataset_dir> config/euroc.yaml --connect --debug
```

| Option | Effect |
|---|---|
| `--save-rerun-file [file]` | Write a recording (default `ekf_vio.rrd`). Keeps every frame |
| `--connect [url]` | Stream to a running viewer (default `rerun+http://127.0.0.1:9876/proxy`). Drops frames if the viewer is too slow |
| `--spawn` | Start the `rerun` found on `PATH` and stream to it |
| `--layout <file.rbl>` | Use another layout |
| `--debug` | Add per-feature outcomes and the right image, and set the log level to debug |

For TUM-VI room sequences, convert them with `scripts/prepare_tumvi.py` and use
`config/tumvi_room.yaml`. Room1 takes about 300 MB, or 590 MB with `--debug`.

If the viewer already holds an older `ekf_vio` recording it may keep the old layout. Open
`config/ekf_vio.rbl` in it once to fix that.

## Tabs

| Tab | Question it answers |
|---|---|
| Overview | Is it working? 3D world, feature trails, NIS, NEES, feature count |
| Vision | What did the tracker and the filter do with each feature, and why? |
| Consistency | Is the error within what the filter believes? |
| State | Are the biases and the speed plausible? |
| Update | How much did the filter use, how far did it move, and how long did it take? |

There are two timelines: `stable_time` (dataset time) and `frame` (stereo frame number). Use
`frame` to step through single frames.

## Entities

| Entity | Content |
|---|---|
| `world/est_trajectory`, `world/gt_trajectory` | Estimate (red), ground truth (green) |
| `world/clones` | Poses in the window: keyframes, the 2 newest frames, and one that may wait to leave |
| `world/position_3sigma` | 3σ ellipsoid of the current position |
| `world/landmarks`, `world/landmarks/sigma3` | Schmidt landmarks and their 3σ ellipsoids (cyan) |
| `world/stereo_points` | Tracker's triangulated points of this frame. Not filter states |
| `world/camera/left` | Rectified left image with its pinhole |
| `world/camera/left/trails` | Last 15 positions of each track: blue is new, yellow is 30+ frames old |
| `world/camera/left/points`, `lost` | Tracker points kept and lost (lost needs `--debug`) |
| `world/camera/left/tracks` | What the filter did with each finished track (`--debug`) |
| `world/camera/left/landmarks` | Landmark observations this frame (`--debug`) |
| `right`, `right/{matches,disparity}` | Right image and stereo matches (`--debug`) |
| `plots/...` | Time series, see below |
| `info/config`, `info/legend` | Config used for the run, colour legend |

Trajectories are logged as one segment per frame. The layout accumulates them with a
visible time range, so in a view without that setting only the last segment shows.

### Colours with `--debug`

| Colour | Tracker point | Filter track | Landmark |
|---|---|---|---|
| green | tracked | accepted | |
| blue | new | | |
| cyan | | | accepted |
| red | optical flow lost | χ² rejected | χ² rejected, landmark dropped |
| magenta | RANSAC outlier | behind camera | behind camera, landmark dropped |
| orange | no stereo match | triangulation failed | |
| yellow | disparity out of range | | |
| brown | depth out of range | | |
| gray | | too short | |

Hover over a point for its id, outcome and, where it was gated, γ, dof and residual. The line
on a track or landmark runs from the measured pixel to where the filter predicted it. It is
often too short to see.

### Plots

| Path under `plots/` | Meaning |
|---|---|
| `position_error/{x,y,z}` | Ground truth − estimate [m], world frame, with ±3σ |
| `rotation_error/{x,y,z}` | `Log(R̂ᵀ R_gt)` [deg], body frame, with ±3σ |
| `nees/{position,orientation}` | `eᵀ P⁻¹ e`. Expect about 3 |
| `yaw_error` | Error of the rotation about gravity [deg], with ±3σ. `rotation_error` is in body axes, so it does not show this directly |
| `yaw_nees` | Yaw error² / variance. Expect about 1 |
| `nis_per_dof` | Normalised innovation² per degree of freedom. Expect about 1 |
| `gyro_bias`, `accel_bias` | Estimate with ±3σ, plus ground truth if the dataset has it |
| `gyro_scale` | Gyro scale correction [%] with ±3σ. It should settle; a steady drift means it absorbs other errors |
| `speed/{estimate,ground_truth}` | Speed [m/s] |
| `correction/{position_mm,rotation_mdeg}` | How far the visual update moved the state |
| `tracker/{output,detected}` | Features passed to the filter, new corners |
| `tracker_losses/*` | Points lost, by cause |
| `filter_tracks/{processed,triangulated,accepted}` | Finished tracks |
| `landmarks/{active,promoted,accepted,removed}` | Schmidt landmarks |
| `promotion_gap_mm` | Largest distance this frame between a new landmark's estimate and the triangulated point its Jacobians use. Only logged in frames with a promotion |
| `filter_rows` | Residual rows in the update |
| `timing_ms/{rectify,track,update}` | Time per stage |
| `dropped_frames` | Frames a live viewer was too slow for, in total |

Ground truth is interpolated between the two samples around the frame. Gaps over 0.06 s are
skipped, so the error and NEES plots have holes there.

## Reading the plots

| What you see | What it suggests |
|---|---|
| Error outside ±3σ, NEES far above its expected value | The filter is overconfident |
| NIS/dof far below 1 | Residuals are smaller than `sigma_pixel` predicts. Only accepted features count, so it is biased slightly low |
| Many red tracks or landmarks | Outliers, or a wrong state prediction |
| Many RANSAC or optical flow losses | Fast motion, blur or low texture |
| Landmarks often removed | The tracker loses features soon after they outlive the window |
| Large corrections | IMU prediction and vision disagree |
| Yaw error grows with the number of turns | Gyro scale error that the estimate `s_g` does not absorb |
| Yaw ±3σ shrinks below its initial width | The filter gains false yaw information. First-estimates Jacobians should prevent this (`docs/ekf_vio_math.md` §10.7) |
| Promotion gap above about 20 mm | A poorly triangulated landmark. The median is below 1 mm |

**Do not lower `sigma_pixel` just because NIS/dof is low.** On V1_01, NIS/dof is 0.12–0.14 at
1.5 px, yet 0.6–0.8 px diverges (see [benchmarks.md](benchmarks.md)). Tracking errors are
heavy-tailed and correlated in time, so NIS alone does not give the right noise level.

On TUM-VI room1 the position error reaches about 0.2 m, outside its 3σ bounds, and yaw error
reaches about 4.5°. Yaw NEES is mostly far above 1, mainly
because of a gyro scale error (`docs/ekf_vio_math.md` §10.8).

## Changing the viewer

**Add a plot**

1. If the value is new, add a field to `VioFrame` and fill it in `euroc_runner.cpp`.
2. Log it in `logFilterPlots()` or `logCounters()` under `plots/<group>/<name>`.
3. Add `plot("Title", "<group>")` to a tab in `scripts/rerun_layout.py`.
4. Run `python3 scripts/rerun_layout.py` and commit the new `config/ekf_vio.rbl` with it.

Run step 4 after changing the Rerun version too.

**Rules to keep**

- Logging must not change the estimate. `euroc_traj.csv` must be byte-identical when headless,
  saving, saving with `--debug` and streaming live.
- The logger thread never reads the estimator or the tracker. `VioFrame` holds copies.
- The core library (`include/`, `src/`) has no Rerun dependency. Diagnostics there are off by
  default.
- The project must also build with `-DWITH_RERUN=OFF`.
- Images are PNG, because the project's OpenCV is built without a JPEG encoder.

In the covariance, the IMU error state is `[δp, δv, δθ, δb_g, δb_a, δs_g]` (18), followed by the
IMU intrinsics (15) and the camera calibration (29) if they are not all `fixed`, 6 per clone and 3 per
landmark. Without the two optional blocks, landmark `j` starts at `18 + 6N + 3j`, with `N` clones.

## Using it from an AI assistant

Rerun includes an MCP server, which lets an assistant inspect and control the viewer. For
Claude Code:

```bash
claude mcp add rerun -- /absolute/path/to/.venv/bin/rerun mcp
```

Start the viewer, then have the assistant connect to `http://127.0.0.1:9876`. It can list the
entities, move the time cursor and take screenshots. For background checks, run a second
viewer with `rerun --headless --port 9899 <file.rrd>` so that an open one is not disturbed.

## Not verified

The viewer has only been checked on TUM-VI room1. EuRoC is untested, including the
ground-truth bias curves, since TUM-VI has no bias ground truth.
