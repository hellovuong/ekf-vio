#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""
Errors of the dynamic start against ground truth, over every attempt of a sequence.

    euroc_runner <sequence> <config> --init-eval init.csv     # the filter does not run
    python3 scripts/evaluate_init.py --init init.csv \
        --gt <sequence>/mav0/state_groundtruth_estimate0/data.csv

Compared are quantities that do not depend on the yaw of the world, which a start cannot
observe, each with its full covariance from the (dv, dtheta) block of P0 in the file:

    tilt      z = R^T e_z, the direction of world z in the body.  With R_true = R Exp(dtheta),
              dz = [z]x dtheta and Cov = [z]x P_tt [z]x^T, of rank 2 (the yaw drops out).
    velocity  v_b = R^T v.  dv_b = R^T dv + [v_b]x dtheta, Cov = A P A^T with A = [R^T, [v_b]x].

NEES = e^T Cov^+ e, divided by its degrees of freedom (2 and 3), has mean 1 for a consistent
start.  Attempts overlap (a 2 s window every 0.2 s), so the number of independent windows is
about the covered time over the window length; the interval printed for the mean uses that
number, n: 1 +- 1.96 sqrt(2 / (dof n)).  --gt-velocity-sigma adds the noise of the reference
velocity to the velocity covariance.

Needs numpy.
"""

import argparse
import csv
import sys

import numpy as np

STATUS = {0: "accepted", 1: "bad input", 2: "not converged", 3: "too little motion",
          4: "vision and IMU disagree"}


def rotation(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def covariance(r):
    """The (dv, dtheta) block of P0, 6 x 6, from its upper triangle."""
    P = np.zeros((6, 6))
    for i in range(6):
        for j in range(i, 6):
            P[i, j] = P[j, i] = float(r[f"P{i + 3}{j + 3}"])
    return P


def load(init_path, gt_path, max_dt, gt_velocity_sigma):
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
            z, z_gt = R.T[:, 2], R_gt.T[:, 2]
            v_b = R.T @ v
            e_v = R_gt.T @ gt[i, 8:11] - v_b
            tilt = np.degrees(np.arccos(np.clip(z @ z_gt, -1.0, 1.0)))
            P = covariance(r)
            C_z = skew(z) @ P[3:, 3:] @ skew(z).T
            A = np.hstack([R.T, skew(v_b)])
            C_v = A @ P @ A.T + gt_velocity_sigma ** 2 * np.eye(3)
            e_z = z_gt - z
            nees_tilt = e_z @ np.linalg.pinv(C_z, rcond=1e-9, hermitian=True) @ e_z / 2.0
            nees_v = e_v @ np.linalg.solve(C_v, e_v) / 3.0
            rows.append((tilt, np.linalg.norm(e_v), np.degrees(float(r["tilt_sigma"])),
                         float(r["velocity_sigma"]), float(r["solve_ms"]),
                         *(float(r[k]) for k in ("bgx", "bgy", "bgz", "bax", "bay", "baz")),
                         nees_tilt, nees_v, float(r["fit_per_dof"]), t))
    return np.array(rows), counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--init", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--max-dt", type=float, default=0.03,
                        help="largest gap to a ground-truth sample [s] (default: 0.03)")
    parser.add_argument("--gt-velocity-sigma", type=float, default=0.0,
                        help="noise of the ground-truth velocity per axis [m/s] (default: 0)")
    parser.add_argument("--window", type=float, default=2.0,
                        help="window length [s], for the number of independent windows")
    args = parser.parse_args()

    rows, counts = load(args.init, args.gt, args.max_dt, args.gt_velocity_sigma)
    total = sum(counts.values())
    print(f"attempts: {total}  " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    if len(rows) == 0:
        print("[ERROR] no accepted attempt with ground truth", file=sys.stderr)
        return 1
    tilt, dv, tilt_sigma, v_sigma, ms = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
    print(f"accepted with ground truth: {len(rows)}")
    n_eff = max(1.0, (rows[:, 14].max() - rows[:, 14].min()) / args.window)
    print(f"tilt      median {np.median(tilt):.2f}  95% {np.percentile(tilt, 95):.2f}  "
          f"max {tilt.max():.2f} deg   predicted sigma median {np.median(tilt_sigma):.2f} deg")
    print(f"velocity  median {np.median(dv):.3f}  95% {np.percentile(dv, 95):.3f}  "
          f"max {dv.max():.3f} m/s   predicted sigma median {np.median(v_sigma):.3f} m/s")
    print(f"independent windows: about {n_eff:.0f}")
    for name, col, dof in (("tilt", 11, 2), ("velocity", 12, 3)):
        half = 1.96 * np.sqrt(2.0 / (dof * n_eff))
        print(f"NEES per dof, {name:8s}  mean {rows[:, col].mean():.2f}  "
              f"median {np.median(rows[:, col]):.2f}   "
              f"consistent: {1 - half:.2f} to {1 + half:.2f}")
    fit = rows[:, 13]
    print(f"fit per dof (cost added by the IMU)  mean {fit.mean():.2f}  "
          f"median {np.median(fit):.2f}  95% {np.percentile(fit, 95):.2f}")
    print("gyro bias  mean [{:.4f} {:.4f} {:.4f}]  spread [{:.4f} {:.4f} {:.4f}] rad/s".format(
        *rows[:, 5:8].mean(0), *rows[:, 5:8].std(0)))
    print("accel bias mean [{:.3f} {:.3f} {:.3f}]  spread [{:.3f} {:.3f} {:.3f}] m/s2".format(
        *rows[:, 8:11].mean(0), *rows[:, 8:11].std(0)))
    print(f"time per attempt: median {np.median(ms):.0f} ms, 90% {np.percentile(ms, 90):.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
