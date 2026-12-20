#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""
Convert a TUM-VI sequence (512x512, EuRoC export) into input for euroc_runner.

Usage:
    python3 scripts/prepare_tumvi.py \
        --src /path/to/dataset-room1_512_16 \
        --dst ~/.cache/ekf-vio-data/tumvi_room1

The images stay the raw fisheye images: the runner models the equidistant
(Kannala-Brandt) pair directly (config/tumvi_room.yaml).  Two things are
converted:

1. The 16-bit images are written as 8-bit PNGs, converted as the runner's own
   image reader would, which halves the size of the converted sequence.
   The script checks the camera block of the config against dso/camchain.yaml
   and refuses to run if they disagree.

2. Ground truth is raw 120 Hz mocap (position + orientation only), while the
   runner initialises from a 17-column EuRoC state. The mocap is interpolated
   at the camera timestamps, so the ground truth is sampled at 20 Hz; pass
   evaluate_euroc.py --max-dt 0.06 so it accepts one frame between samples.
   Velocity comes from a local quadratic fit; biases are unknown and written as
   zero. Frames that fall in a mocap gap longer than --max-gap get no ground
   truth.

Needs numpy, PyYAML and OpenCV (pip install -r requirements-dev.txt).
"""

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

SIZE = (512, 512)
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "tumvi_room.yaml"


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def load_calibration(path):
    """Intrinsics, distortion and T_BS (sensor->body, as EuRoC) of both cameras."""
    with open(path) as f:
        chain = yaml.safe_load(f)
    cams = []
    for name in ("cam0", "cam1"):
        c = chain[name]
        if c["distortion_model"] != "equidistant" or list(c["resolution"]) != list(SIZE):
            sys.exit(f"[ERROR] {path}: expected a 512x512 equidistant {name}")
        cams.append({"intrinsics": list(c["intrinsics"]),
                     "distortion": list(c["distortion_coeffs"]),
                     "T_BS": np.linalg.inv(np.array(c["T_cam_imu"]))})
    return cams


def check_config(path, cams):
    with open(path) as f:
        cam = yaml.safe_load(f)["camera"]
    same = (cam["image_width"], cam["image_height"]) == SIZE
    for key, c in (("cam0", cams[0]), ("cam1", cams[1])):
        cfg = cam[key]
        same &= cfg.get("model") == "equidistant"
        same &= np.allclose([cfg["fx"], cfg["fy"], cfg["cx"], cfg["cy"]], c["intrinsics"])
        same &= np.allclose(cfg["distortion"], c["distortion"])
    for key, c in (("T_BS0", cams[0]), ("T_BS1", cams[1])):
        same &= np.allclose(np.reshape(cam[key], (4, 4)), c["T_BS"], atol=1e-7)
    if not same:
        print(f"[ERROR] {path} does not match this sequence's calibration. Expected "
              "model: equidistant and:", file=sys.stderr)
        for key, c in (("cam0", cams[0]), ("cam1", cams[1])):
            print(f"{key}: intrinsics {c['intrinsics']}, distortion {c['distortion']}",
                  file=sys.stderr)
        print(f"T_BS0: {cams[0]['T_BS'].ravel().tolist()}\n"
              f"T_BS1: {cams[1]['T_BS'].ravel().tolist()}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def convert_image(job):
    src, dst = job
    # The same conversion the runner applies to a 16-bit image (scale by 1/256 with
    # rounding), so the converted sequence gives it exactly the pixels of the original.
    img = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"cannot read {src}")
    if not cv2.imwrite(dst, img, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise RuntimeError(f"cannot write {dst}")


def _init_worker():
    cv2.setNumThreads(1)


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

def read_csv(path):
    """Rows of an EuRoC-style CSV as (int64 ns timestamps, remaining columns)."""
    with open(path) as f:
        rows = [line.strip().split(",") for line in f
                if line.strip() and not line.startswith("#")]
    return np.array([int(r[0]) for r in rows], dtype=np.int64), [r[1:] for r in rows]


VELOCITY_HALF_WINDOW = 3  # mocap samples on each side of the velocity fit (120 Hz: 25 ms)


def fit_velocity(t, p, half_window=VELOCITY_HALF_WINDOW):
    """Slope at each sample of a quadratic fitted to its neighbours.

    Within half_window samples of either end the window is one-sided and the slope is an
    extrapolation, which amplifies the mocap noise: the first sample of room 3 is about
    1 mm off and gets 0.18 m/s instead of about 0.02 m/s.  ground_truth_at leaves out
    those edges.
    """
    v = np.zeros_like(p)
    for i in range(len(t)):
        lo, hi = max(0, i - half_window), min(len(t), i + half_window + 1)
        dt = t[lo:hi] - t[i]
        A = np.stack([np.ones_like(dt), dt, dt * dt], axis=1)
        v[i] = np.linalg.lstsq(A, p[lo:hi], rcond=None)[0][1]
    return v


def slerp(qa, qb, w):
    d = np.sum(qa * qb, axis=1, keepdims=True)
    qb = np.where(d < 0, -qb, qb)
    th = np.arccos(np.clip(np.abs(d), 0.0, 1.0))
    s = np.sin(th)
    near = s < 1e-9
    s = np.where(near, 1.0, s)
    q = np.where(near, (1 - w) * qa + w * qb,
                 (np.sin((1 - w) * th) * qa + np.sin(w * th) * qb) / s)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def ground_truth_at(stamps, mocap_csv, max_gap):
    ts, cols = read_csv(mocap_csv)
    x = np.array(cols, dtype=float)
    p, q = x[:, :3], x[:, 3:7] / np.linalg.norm(x[:, 3:7], axis=1, keepdims=True)
    # Subtract the epoch as integers: ns since 1970 do not fit a double.
    t = (ts - ts[0]) * 1e-9
    v = fit_velocity(t, p)

    tc = (stamps - ts[0]) * 1e-9
    hi = np.clip(np.searchsorted(t, tc), 1, len(t) - 1)
    lo = hi - 1
    gap = t[hi] - t[lo]
    # Only where the velocity fit is centred (see fit_velocity)
    k = VELOCITY_HALF_WINDOW
    ok = (tc >= t[k]) & (tc <= t[-1 - k]) & (gap <= max_gap)
    w = ((tc - t[lo]) / gap)[:, None]
    state = np.hstack([(1 - w) * p[lo] + w * p[hi], slerp(q[lo], q[hi], w),
                       (1 - w) * v[lo] + w * v[hi]])
    return stamps[ok], state[ok]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Convert TUM-VI to euroc_runner input.")
    ap.add_argument("--src", required=True, type=Path, help="dataset-*_512_16 directory")
    ap.add_argument("--dst", required=True, type=Path, help="output directory")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                    help="runner config to check against the calibration")
    ap.add_argument("--max-gap", type=float, default=0.02,
                    help="longest mocap gap to interpolate across [s] (default: 0.02)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()

    check_config(args.config, load_calibration(args.src / "dso" / "camchain.yaml"))

    src, dst = args.src / "mav0", args.dst / "mav0"
    jobs = []
    for cam, name in enumerate(("cam0", "cam1")):
        (dst / name / "data").mkdir(parents=True, exist_ok=True)
        text = (src / name / "data.csv").read_text()
        (dst / name / "data.csv").write_text(text)
        stamps, cols = read_csv(src / name / "data.csv")
        files = [c[0].strip() for c in cols]
        jobs += [(str(src / name / "data" / f), str(dst / name / "data" / f)) for f in files]
        if cam == 0:
            cam0_stamps = stamps
    with Pool(args.jobs, initializer=_init_worker) as pool:
        pool.map(convert_image, jobs, chunksize=50)

    (dst / "imu0").mkdir(parents=True, exist_ok=True)
    (dst / "imu0" / "data.csv").write_text((src / "imu0" / "data.csv").read_text())

    stamps, state = ground_truth_at(cam0_stamps, src / "mocap0" / "data.csv", args.max_gap)
    gt_dir = dst / "state_groundtruth_estimate0"
    gt_dir.mkdir(parents=True, exist_ok=True)
    with open(gt_dir / "data.csv", "w") as f:
        f.write("#timestamp [ns],p_x,p_y,p_z,q_w,q_x,q_y,q_z,v_x,v_y,v_z,"
                "bw_x,bw_y,bw_z,ba_x,ba_y,ba_z\n")
        for ts, s in zip(stamps, state):
            f.write(f"{ts}," + ",".join(f"{a:.10f}" for a in s) + ",0,0,0,0,0,0\n")

    print(f"[INFO] {args.dst}: {len(cam0_stamps)} stereo frames, "
          f"{len(stamps)} with ground truth")


if __name__ == "__main__":
    main()
