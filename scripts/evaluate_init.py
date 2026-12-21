#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""
Errors of the dynamic start against ground truth, over every attempt of a sequence.

    euroc_runner <sequence> <config> --init-eval init.csv     # the filter does not run
    python3 scripts/evaluate_init.py --init init.csv \
        --gt <sequence>/mav0/state_groundtruth_estimate0/data.csv

Compared are quantities that do not depend on the yaw of the world, which a start cannot
observe: the tilt (angle between the estimated and the true direction of world z in the body
frame) and the velocity in the body frame.  The predicted sigmas are the largest eigenvalue
of each block, so "ratio" (RMS of error / sigma, per degree of freedom) is 1 for a consistent
start and slightly below 1 when the block is not isotropic.

Needs numpy.
"""

import argparse
import csv
import sys

import numpy as np

STATUS = {0: "accepted", 1: "bad input", 2: "not converged", 3: "too little motion",
          4: "IMU does not fit"}


def rotation(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load(init_path, gt_path, max_dt):
    gt = np.loadtxt(gt_path, delimiter=",", skiprows=1)
    gt_t = gt[:, 0] * 1e-9
    rows, counts = [], {}
    with open(init_path) as f:
        for r in csv.DictReader(f):
            status = int(r["status"]) if r["vision_ok"] == "1" else -1
            name = STATUS.get(status, "no visual poses" if status < 0 else "start values refused")
            counts[name] = counts.get(name, 0) + 1
            if status != 0:
                continue
            t = float(r["stamp"])
            i = int(np.argmin(np.abs(gt_t - t)))
            if abs(gt_t[i] - t) > max_dt:
                continue
            R_gt = rotation(*gt[i, 4:8])
            R = rotation(*(float(r[k]) for k in ("qw", "qx", "qy", "qz")))
            v = np.array([float(r[k]) for k in ("vx", "vy", "vz")])
            tilt = np.degrees(np.arccos(np.clip(R.T[:, 2] @ R_gt.T[:, 2], -1.0, 1.0)))
            dv = np.linalg.norm(R_gt.T @ gt[i, 8:11] - R.T @ v)
            rows.append((tilt, dv, np.degrees(float(r["tilt_sigma"])), float(r["velocity_sigma"]),
                         float(r["solve_ms"]),
                         *(float(r[k]) for k in ("bgx", "bgy", "bgz", "bax", "bay", "baz"))))
    return np.array(rows), counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--init", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--max-dt", type=float, default=0.03,
                        help="largest gap to a ground-truth sample [s] (default: 0.03)")
    args = parser.parse_args()

    rows, counts = load(args.init, args.gt, args.max_dt)
    total = sum(counts.values())
    print(f"attempts: {total}  " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    if len(rows) == 0:
        print("[ERROR] no accepted attempt with ground truth", file=sys.stderr)
        return 1
    tilt, dv, tilt_sigma, v_sigma, ms = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
    print(f"accepted with ground truth: {len(rows)}")
    print(f"tilt      median {np.median(tilt):.2f}  95% {np.percentile(tilt, 95):.2f}  "
          f"max {tilt.max():.2f} deg   predicted sigma median {np.median(tilt_sigma):.2f} deg   "
          f"ratio {np.sqrt(np.mean((tilt / tilt_sigma) ** 2) / 2):.2f}")
    print(f"velocity  median {np.median(dv):.3f}  95% {np.percentile(dv, 95):.3f}  "
          f"max {dv.max():.3f} m/s   predicted sigma median {np.median(v_sigma):.3f} m/s   "
          f"ratio {np.sqrt(np.mean((dv / v_sigma) ** 2) / 3):.2f}")
    print("gyro bias  mean [{:.4f} {:.4f} {:.4f}]  spread [{:.4f} {:.4f} {:.4f}] rad/s".format(
        *rows[:, 5:8].mean(0), *rows[:, 5:8].std(0)))
    print("accel bias mean [{:.3f} {:.3f} {:.3f}]  spread [{:.3f} {:.3f} {:.3f}] m/s2".format(
        *rows[:, 8:11].mean(0), *rows[:, 8:11].std(0)))
    print(f"time per attempt: median {np.median(ms):.0f} ms, 90% {np.percentile(ms, 90):.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
