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

With --imu the reference itself is checked: its rotation from 0.2 s before to 0.2 s after each
attempt is compared with the integrated gyro readings, which are good to a few hundredths of a
degree over that time once their bias, taken from the same comparison, is removed.  Three
versions of the NEES follow from it, none of which uses the estimate to judge the reference:

  - all attempts, with the reference's own error added to the covariance per attempt (the
    smaller of the two disagreements, squared, over 3 per axis): no threshold;
  - the same by speed, since a threshold drops fast windows more often than slow ones;
  - only the attempts where the two agree within --max-reference-deviation.

Without --imu, attempts within 0.5 s of a dropout of the reference (an interval above 1.5
times its usual spacing) are also left out once: that needs neither the IMU nor the estimate.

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


def exp_so3(w):
    angle = np.linalg.norm(w)
    if angle < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / angle)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def log_so3(R):
    angle = np.arccos(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return 0.5 * axis if angle < 1e-9 else angle / (2.0 * np.sin(angle)) * axis


class ReferenceCheck:
    """Rotation of the reference between two of its samples against the integrated gyro.

    The gyro bias is taken from the same comparison: over a span dt the bias b turns the
    integrated rotation by b dt, so the median of (reference - gyro) / dt over the sequence is
    b, per axis.  (EuRoC: 0.08 rad/s, 0.9 deg over 0.2 s; left in, it would hide everything.)
    """

    def __init__(self, imu_path, gt_t, gt_q, span, max_dt):
        imu = np.loadtxt(imu_path, delimiter=",", skiprows=1)
        self.t, self.w = imu[:, 0] * 1e-9, imu[:, 1:4]
        self.gt_t, self.gt_q, self.span, self.max_dt = gt_t, gt_q, span, max_dt
        self.bias = np.zeros(3)
        rates = []
        for i in range(0, len(gt_t), max(1, len(gt_t) // 400)):
            d = self.difference(i, 1.0)
            if d is not None:
                rates.append(d[0] / d[1])
        if len(rates) >= 20:
            self.bias = np.median(np.array(rates), axis=0)

    def gyro_rotation(self, t0, t1):
        ts = np.linspace(t0, t1, max(2, int(round((t1 - t0) / 0.0025))) + 1)
        w = np.stack([np.interp(ts, self.t, self.w[:, k]) for k in range(3)], axis=1) - self.bias
        R = np.eye(3)
        for i in range(len(ts) - 1):
            R = R @ exp_so3(0.5 * (w[i] + w[i + 1]) * (ts[i + 1] - ts[i]))
        return R

    def difference(self, i, sign):
        """(rotation vector gyro -> reference, dt) from sample i over the span, or None."""
        target = self.gt_t[i] + sign * self.span
        j = int(np.argmin(np.abs(self.gt_t - target)))
        if abs(self.gt_t[j] - target) > self.max_dt:
            return None
        a, b = min(i, j), max(i, j)
        if self.gt_t[a] < self.t[0] or self.gt_t[b] > self.t[-1]:
            return None
        d_ref = rotation(*self.gt_q[a]).T @ rotation(*self.gt_q[b])
        d_gyro = self.gyro_rotation(self.gt_t[a], self.gt_t[b])
        # d_gyro Exp(-b dt) = d_ref to first order, so Log(d_ref^T d_gyro) = b dt
        return log_so3(d_ref.T @ d_gyro), self.gt_t[b] - self.gt_t[a]

    def deviation(self, i):
        """Disagreement [deg] over the spans before and after reference sample i: (largest,
        smallest).  An error of sample i itself is in both spans, one of a neighbour in one
        only, so the smallest is the estimate of the error at i and the largest is the gate."""
        found = []
        for sign in (-1.0, 1.0):
            d = self.difference(i, sign)
            if d is not None:
                found.append(np.degrees(np.linalg.norm(d[0])))
        return (max(found), min(found)) if found else (np.nan, np.nan)


def covariance(r):
    """The (dv, dtheta) block of P0, 6 x 6, from its upper triangle."""
    P = np.zeros((6, 6))
    for i in range(6):
        for j in range(i, 6):
            P[i, j] = P[j, i] = float(r[f"P{i + 3}{j + 3}"])
    return P


def load(init_path, gt_path, max_dt, gt_velocity_sigma, imu_path=None, span=0.2):
    gt = np.loadtxt(gt_path, delimiter=",", skiprows=1)
    gt_t = gt[:, 0] * 1e-9
    check = ReferenceCheck(imu_path, gt_t, gt[:, 4:8], span, max_dt) if imu_path else None
    # Dropouts of the reference: intervals well above its usual spacing
    gt_dt = np.diff(gt_t)
    gaps = gt_t[:-1][gt_dt > 1.5 * np.median(gt_dt)]
    gap_ends = gaps + gt_dt[gt_dt > 1.5 * np.median(gt_dt)]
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
            # The same with the reference's own attitude error eps added: it turns z by
            # [z]x eps and the body velocity by [v_b]x eps, with variance dev^2 / 3 per axis
            dev_max, dev_min = check.deviation(i) if check else (0.0, 0.0)
            var = np.radians(dev_min) ** 2 / 3.0 if np.isfinite(dev_min) else np.nan
            nees_tilt_ref = nees_v_ref = np.nan
            if np.isfinite(var):
                C_zr = C_z + var * skew(z) @ skew(z).T
                C_vr = C_v + var * skew(v_b) @ skew(v_b).T
                nees_tilt_ref = e_z @ np.linalg.pinv(C_zr, rcond=1e-9, hermitian=True) @ e_z / 2.0
                nees_v_ref = e_v @ np.linalg.solve(C_vr, e_v) / 3.0
            near_gap = bool(np.any((gaps < t + 0.5) & (gap_ends > t - 0.5)))
            rows.append((tilt, np.linalg.norm(e_v), np.degrees(float(r["tilt_sigma"])),
                         float(r["velocity_sigma"]), float(r["solve_ms"]),
                         *(float(r[k]) for k in ("bgx", "bgy", "bgz", "bax", "bay", "baz")),
                         nees_tilt, nees_v, float(r["fit_per_dof"]), t, dev_max,
                         nees_tilt_ref, nees_v_ref, np.linalg.norm(gt[i, 8:11]), near_gap))
    return np.array(rows), counts, (check.bias if check else np.zeros(3))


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
    parser.add_argument("--imu", help="IMU readings (EuRoC imu0/data.csv), to check the reference")
    parser.add_argument("--max-reference-deviation", type=float, default=0.5,
                        help="reference against gyro over 0.2 s [deg] (default: 0.5)")
    args = parser.parse_args()

    rows, counts, bias = load(args.init, args.gt, args.max_dt, args.gt_velocity_sigma, args.imu)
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
    def nees(sel, n, cols=(11, 12)):
        for name, col, dof in (("tilt", cols[0], 2), ("velocity", cols[1], 3)):
            half = 1.96 * np.sqrt(2.0 / (dof * n))
            print(f"NEES per dof, {name:8s}  mean {rows[sel, col].mean():.2f}  "
                  f"median {np.median(rows[sel, col]):.2f}   "
                  f"consistent: {1 - half:.2f} to {1 + half:.2f}")

    everything = np.ones(len(rows), dtype=bool)
    nees(everything, n_eff)
    away = rows[:, 19] == 0
    if not away.all() and away.sum() >= 10:
        print(f"more than 0.5 s from a dropout of the reference: {away.sum()} of {len(rows)}")
        nees(away, max(1.0, n_eff * away.mean()))
    if args.imu:
        dev = rows[:, 15]
        good = dev <= args.max_reference_deviation  # False where it could not be checked
        print("gyro bias from the reference: [{:.4f} {:.4f} {:.4f}] rad/s".format(*bias))
        print(f"reference against the gyro over 0.2 s: median {np.nanmedian(dev):.2f}  "
              f"90% {np.nanpercentile(dev, 90):.2f}  max {np.nanmax(dev):.2f} deg;  "
              f"within {args.max_reference_deviation} deg: {good.sum()} of {len(rows)}")
        worst = np.argsort(-tilt)[:5]
        print("largest tilt errors (reference deviation): "
              + ", ".join(f"{tilt[i]:.2f} ({dev[i]:.2f})" for i in worst))
        checked = np.isfinite(rows[:, 16])
        if checked.sum() >= 10:
            print("all attempts, the reference's own error added to the covariance "
                  f"({checked.sum()} of {len(rows)} could be checked):")
            nees(checked, max(1.0, n_eff * checked.mean()), (16, 17))
            print("  by speed [m/s]:  n,  share within the gate,  NEES tilt / velocity as above,"
                  "  and within the gate with P0 alone")
            speed = rows[:, 18]
            for lo, hi in ((0.0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, np.inf)):
                k = checked & (speed >= lo) & (speed < hi)
                if k.sum() < 5:
                    continue
                kg = k & good
                gated = (f"{rows[kg, 11].mean():.2f} / {rows[kg, 12].mean():.2f}"
                         if kg.sum() >= 5 else "-")
                print(f"  {lo:.1f} to {hi:.1f}:  {k.sum():4d}  {100 * kg.sum() / k.sum():3.0f} %  "
                      f"{rows[k, 16].mean():.2f} / {rows[k, 17].mean():.2f}   {gated}")
        if good.sum() >= 10:
            print("where the reference agrees with the gyro: "
                  f"tilt median {np.median(tilt[good]):.2f}  "
                  f"95% {np.percentile(tilt[good], 95):.2f}  max {tilt[good].max():.2f} deg, "
                  f"velocity median {np.median(dv[good]):.3f}  "
                  f"95% {np.percentile(dv[good], 95):.3f} m/s")
            nees(good, max(1.0, n_eff * good.mean()))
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
