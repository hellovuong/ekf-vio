#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""
Convert a TUM-VI sequence (512x512, EuRoC export) into input for euroc_runner.

Usage:
    python3 scripts/prepare_tumvi.py \
        --src /path/to/dataset-room1_512_16 \
        --dst ~/.cache/ekf-vio-data/tumvi_room1

Two things stop euroc_runner from reading TUM-VI directly:

1. The lenses are equidistant fisheye, while StereoRectifier only models radtan.
   The images are resampled here into a rectified pinhole pair (f = 200 px,
   same image size), so the runner's own rectification is an identity map.
   The matching camera block is in config/tumvi_room.yaml; this script
   recomputes it from dso/camchain.yaml and refuses to run if they disagree.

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
FOCAL = 200.0
CENTER = 255.5
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "tumvi_room.yaml"


# ---------------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------------

def rectifying_rotations(R, t):
    """Split the relative rotation in half, then turn the x axis onto the baseline.

    (R, t) maps cam0 points to cam1. cv2.fisheye.stereoRectify is avoided
    because it picks its own focal length and is unreliable for wide lenses.
    """
    half = cv2.Rodrigues(-cv2.Rodrigues(R)[0] / 2)[0]
    u = half @ t
    u = u / np.linalg.norm(u)
    axis = np.cross(u, [np.sign(u[0]), 0.0, 0.0])
    s = np.linalg.norm(axis)
    W = cv2.Rodrigues(axis / s * np.arcsin(s))[0] if s > 1e-12 else np.eye(3)
    return W @ half.T, W @ half


def load_calibration(path):
    with open(path) as f:
        chain = yaml.safe_load(f)
    cams = []
    for name in ("cam0", "cam1"):
        c = chain[name]
        if c["distortion_model"] != "equidistant" or list(c["resolution"]) != list(SIZE):
            sys.exit(f"[ERROR] {path}: expected a 512x512 equidistant {name}")
        fx, fy, cx, cy = c["intrinsics"]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        cams.append((K, np.array(c["distortion_coeffs"]), np.array(c["T_cam_imu"])))
    (K0, D0, T0), (K1, D1, T1) = cams

    T10 = T1 @ np.linalg.inv(T0)
    R0r, R1r = rectifying_rotations(T10[:3, :3], T10[:3, 3])
    t_rect = R1r @ T10[:3, 3]
    if not (np.allclose(R0r, R1r @ T10[:3, :3], atol=1e-9)
            and np.allclose(t_rect[1:], 0.0, atol=1e-9) and t_rect[0] < 0):
        sys.exit("[ERROR] rectification failed: baseline is not along +x")

    P = np.array([[FOCAL, 0, CENTER], [0, FOCAL, CENTER], [0, 0, 1.0]])
    maps = [cv2.fisheye.initUndistortRectifyMap(K, D, R, P, SIZE, cv2.CV_32FC1)
            for K, D, R in ((K0, D0, R0r), (K1, D1, R1r))]

    # Extrinsics of the rectified pair, as sensor->body like EuRoC's T_BS.
    T_rect = np.eye(4)
    T_rect[:3, :3] = R0r
    T_rect = T_rect @ T0
    shift = np.eye(4)
    shift[0, 3] = t_rect[0]
    return maps, np.linalg.inv(T_rect), np.linalg.inv(shift @ T_rect)


def check_config(path, T_BS0, T_BS1):
    with open(path) as f:
        cam = yaml.safe_load(f)["camera"]
    same = (cam["image_width"], cam["image_height"]) == SIZE
    for c in (cam["cam0"], cam["cam1"]):
        same &= np.allclose([c["fx"], c["fy"], c["cx"], c["cy"]],
                            [FOCAL, FOCAL, CENTER, CENTER])
        same &= np.allclose(c["distortion"], 0.0)
    for key, T in (("T_BS0", T_BS0), ("T_BS1", T_BS1)):
        same &= np.allclose(np.reshape(cam[key], (4, 4)), T, atol=1e-7)
    if not same:
        print(f"[ERROR] {path} does not match this sequence's calibration. Expected:",
              file=sys.stderr)
        print(f"T_BS0: {T_BS0.ravel().tolist()}\nT_BS1: {T_BS1.ravel().tolist()}",
              file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def convert_image(job):
    src, dst, cam = job
    img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"cannot read {src}")
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    out = cv2.remap(img, *_maps[cam], cv2.INTER_LINEAR)
    if not cv2.imwrite(dst, out, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise RuntimeError(f"cannot write {dst}")


def _init_worker(maps):
    global _maps
    _maps = maps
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
    ap.add_argument("--raw", action="store_true",
                    help="keep the raw fisheye images (links, no rectification), for "
                         "config/tumvi_room_raw.yaml")
    args = ap.parse_args()

    maps, T_BS0, T_BS1 = load_calibration(args.src / "dso" / "camchain.yaml")
    if not args.raw:
        check_config(args.config, T_BS0, T_BS1)

    src, dst = args.src / "mav0", args.dst / "mav0"
    jobs = []
    for cam, name in enumerate(("cam0", "cam1")):
        (dst / name / "data").mkdir(parents=True, exist_ok=True)
        text = (src / name / "data.csv").read_text()
        (dst / name / "data.csv").write_text(text)
        stamps, cols = read_csv(src / name / "data.csv")
        files = [c[0].strip() for c in cols]
        jobs += [(str(src / name / "data" / f), str(dst / name / "data" / f), cam)
                 for f in files]
        if cam == 0:
            cam0_stamps = stamps
    if args.raw:
        for src_img, dst_img, _ in jobs:
            if not os.path.lexists(dst_img):
                os.symlink(os.path.abspath(src_img), dst_img)
    else:
        with Pool(args.jobs, initializer=_init_worker, initargs=(maps,)) as pool:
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
