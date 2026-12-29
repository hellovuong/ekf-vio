#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""
Put a trajectory in the frame of a building floorplan (Hilti-Trimble SLAM Challenge 2026, Localization).

Usage:
    ./build/Release/euroc_runner <sequence> config/hilti_2026.yaml --log-dir log
    python3 scripts/align_floorplan.py \
        --trajectory euroc_traj.csv --tracks log/tracks.csv \
        --calibration kalibr_imucam_chain.yaml --floorplan floor_2.png \
        --start-poses init_gt_poses.csv --name floor_2_2025-10-28_run_2 \
        --out floor_2_2025-10-28_run_2.txt

1. The published start pose of cam0 (about 5 s into the recording) fixes position and heading.  Roll and
   pitch stay those of the filter, which sees gravity.
2. The points that the filter triangulated on its way are matched to the walls of the floorplan, which
   gives a slowly varying planar correction (docs/ekf_vio_math.md §24).  Without --floorplan this step
   is left out.

--refined-trajectory replaces the path by a more accurate one of the same recording, for example from an
offline refinement.  The points move with it, and its correction may vary less.

The output holds the pose of cam0 at 100 Hz in the TUM format.  --ground-truth prints the score of the
challenge before and after step 2; the ground truth is used for nothing else.
Needs numpy, SciPy, PyYAML and OpenCV (pip install -r requirements-dev.txt).
"""

import argparse
import csv
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # small systems: threads only cost time

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree

RATE = 100.0           # Hz of the output
PIXEL = 0.01           # m, floorplan pixel; its bottom-left corner is the origin
SCORE_FROM = 10005.0   # s, the challenge scores from here
SCORE_DECAY = 0.46051701859880917  # 1/m


@dataclass
class Params:
    """Chosen on the five unscored recordings; the result depends weakly on them (§24)."""
    grid: float = 0.02            # m, cell of the distance field
    knot_interval: float = 3.0    # s between corrections; linear in between
    walk_yaw: float = 0.12        # deg/√s, random walk of the heading correction
    walk_position: float = 0.03   # m/√s, random walk of the position correction
    walk_scale: float = 0.0       # 1/√s, random walk of the scale correction; 0 = no scale
    scale_sigma: float = 0.005    # size of the scale correction, independent every scale_time
    scale_time: float = 20.0      # s
    start_yaw: float = 0.7        # deg, σ of the start pose
    start_position: float = 0.03  # m
    point_sigma: float = 0.05     # m, distance of a wall point from the drawn wall
    point_weight: float = 0.1     # < 1, because neighbouring points share their errors
    scales: tuple = (0.25, 0.15, 0.1)  # m, robust kernel, from wide to narrow
    step: float = 15.0            # s by which the matched part of the path grows
    iterations: int = 8
    min_height: float = -0.6      # m, relative to the camera: no floor
    max_height: float = 1.6       # m: no ceiling
    min_depth: float = 0.3        # m
    max_depth: float = 8.0        # m
    min_observations: int = 4
    max_rms: float = 0.5          # px
    cell: float = 0.05            # m, keep one point per cell and knot interval
    support_height: float = 0.0   # m: points whose neighbours in plan span less count less; 0 = off
    support_radius: float = 0.1   # m, neighbours in plan
    support_time: float = 20.0    # s, seen within this time
    support_weight: float = 0.1   # weight of a point without support


# For a refined path: it drifts several times less than that of the filter, so a scale error can be told
# from drift.  Points on tall structure keep the scale from following material on the floor.
REFINED = {"walk_yaw": 0.03, "walk_position": 0.008, "walk_scale": 0.001, "support_height": 0.6,
           "point_weight": 0.2}


# ---------------------------------------------------------------------------
# Rotations, quaternions [x, y, z, w]
# ---------------------------------------------------------------------------

def multiply(a, b):
    a, b = np.broadcast_arrays(a, b)
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv),
                           aw * bw - np.sum(av * bv, axis=-1, keepdims=True)], axis=-1)


def conjugate(q):
    return q * [-1, -1, -1, 1]


def rotate(q, v):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    t = 2 * np.cross(q[..., :3], v)
    return v + q[..., 3:] * t + np.cross(q[..., :3], t)


def quaternion(R):
    """Quaternion of a rotation matrix (largest-eigenvalue form)."""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
                  [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    return np.linalg.eigh(K)[1][:, -1]


def about_z(yaw):
    yaw = np.asarray(yaw, float)
    zero = np.zeros_like(yaw)
    return np.stack([zero, zero, np.sin(yaw / 2), np.cos(yaw / 2)], axis=-1)


def heading_of(q):
    """Angle of the rotation about z that is closest to q."""
    return 2 * np.arctan2(q[2], q[3])


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def load_camera_path(trajectory, calibration):
    """IMU poses 't, p, q_wxyz' -> times, positions and quaternions of cam0 at RATE."""
    chain = yaml.safe_load(Path(calibration).read_text().replace("%YAML:1.0", "#", 1))
    T_ci = np.array(chain["cam0"]["T_cam_imu"])
    imu = np.loadtxt(trajectory, delimiter=",")
    q = imu[:, [5, 6, 7, 4]]
    flips = np.cumprod(np.r_[1, np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1, 1)])
    q = q * flips[:, None]  # neighbours on the same side, so they can be interpolated
    t = np.arange(np.ceil(imu[0, 0] * RATE), np.floor(imu[-1, 0] * RATE) + 1) / RATE
    p, q = interpolate(t, imu[:, 0], imu[:, 1:4]), interpolate(t, imu[:, 0], q)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return t, p + rotate(q, -T_ci[:3, :3].T @ T_ci[:3, 3]), multiply(q, quaternion(T_ci[:3, :3].T))


def interpolate(t, times, values):
    return np.stack([np.interp(t, times, column) for column in values.T], axis=-1)


def load_start_pose(path, name):
    """Row 'name, floorplan, t, x, y, z, qx, qy, qz, qw' of init_gt_poses.csv."""
    with open(path) as f:
        for row in csv.reader(f):
            if row and row[0].strip() == name:
                return np.array(row[2:10], float)
    sys.exit(f"[ERROR] {path} has no recording {name}")


def load_points(path, params):
    """Accepted points of the filter: rows t, x, y, z."""
    with open(path) as f:
        names = f.readline().lstrip("# ").strip().split(",")
    wanted = ("t", "x", "y", "z", "observations", "outcome", "depth", "rms")
    if missing := set(wanted) - set(names):
        sys.exit(f"[ERROR] {path} has no column {', '.join(sorted(missing))}: rerun euroc_runner")
    d = np.loadtxt(path, delimiter=",", usecols=[names.index(k) for k in wanted], ndmin=2)
    observations, outcome, depth, rms = d[:, 4:].T
    return d[(outcome == 0) & (observations >= params.min_observations) & (rms < params.max_rms)
             & (depth > params.min_depth) & (depth < params.max_depth), :4]


def carry_points(points, old, new):
    """Moves points from one path (t, p, q) to another: each keeps its place in the camera that saw it."""
    times = np.clip(points[:, 0], max(old[0][0], new[0][0]), min(old[0][-1], new[0][-1]))
    (p0, q0), (p1, q1) = ((interpolate(times, t, p), interpolate(times, t, q)) for t, p, q in (old, new))
    turn = multiply(q1 / np.linalg.norm(q1, axis=1, keepdims=True),
                    conjugate(q0 / np.linalg.norm(q0, axis=1, keepdims=True)))
    return np.column_stack([points[:, 0], p1 + rotate(turn, points[:, 1:] - p0)])


def wall_distance(path, params):
    """Distance [m] to the nearest wall surface; row 0 of the result is y = 0."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        sys.exit(f"[ERROR] cannot read {path}")
    walls = (cv2.flip(image, 0) < 128).astype(np.uint8)
    surface = cv2.morphologyEx(walls, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    distance = cv2.distanceTransform(1 - surface, cv2.DIST_L2, 5) * PIXEL
    scale = PIXEL / params.grid
    distance = cv2.resize(np.minimum(distance, 3.0), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(distance, (0, 0), 1.0)


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def anchor(t, p, q, start):
    """Moves positions and quaternions so that the path passes the start pose with its heading."""
    p0, q0 = interpolate(start[0], t, p), interpolate(start[0], t, q)
    yaw = heading_of(multiply(start[4:], conjugate(q0 / np.linalg.norm(q0))))
    turn = about_z(yaw)
    return lambda x: rotate(turn, x - p0) + start[1:4], multiply(turn, q)


def sample(field, xy, grid):
    """Bilinear value and gradient of the field; outside it the distance is large and flat."""
    u = xy / grid - 0.5
    i = np.floor(u).astype(int)
    rows, cols = field.shape
    inside = (i >= 0).all(axis=1) & (i[:, 0] < cols - 1) & (i[:, 1] < rows - 1)
    i[~inside] = 0
    (a, b), (x, y) = (u - i).T, i.T
    f00, f10, f01, f11 = field[y, x], field[y, x + 1], field[y + 1, x], field[y + 1, x + 1]
    value = (f00 * (1 - a) + f10 * a) * (1 - b) + (f01 * (1 - a) + f11 * a) * b
    gradient = np.stack([(f10 - f00) * (1 - b) + (f11 - f01) * b,
                         (f01 - f00) * (1 - a) + (f11 - f10) * a], axis=1) / grid
    return np.where(inside, value, 9.0), gradient * inside[:, None]


class Correction:
    """Planar correction x(t) = (dx, dy, yaw, s), linear between knots.

    A point q seen at time t moves to  (1 + s) Rz(yaw) (q - m(t)) + m(t) + (dx, dy)  with m(t) the
    position of the camera, so yaw and scale change the view and the shift moves the camera.
    """

    def __init__(self, t, p, interval):
        self.t, self.p = t, p[:, :2]
        self.knots = np.linspace(t[0], t[-1], max(2, int(np.ceil((t[-1] - t[0]) / interval)) + 1))
        self.x = np.zeros((len(self.knots), 4))

    def camera(self, t):
        return interpolate(t, self.t, self.p)

    def at(self, t):
        return interpolate(t, self.knots, self.x)

    def segment(self, t):
        """Index of the knot before t and the fraction of the way to the next."""
        j = np.clip(np.searchsorted(self.knots, t) - 1, 0, len(self.knots) - 2)
        return j, np.clip((t - self.knots[j]) / np.diff(self.knots)[j], 0, 1)

    def apply(self, t, q):
        x, m = self.at(t), self.camera(t)
        c, s = (1 + x[:, 3]) * np.cos(x[:, 2]), (1 + x[:, 3]) * np.sin(x[:, 2])
        dx, dy = (q - m).T
        return np.stack([c * dx - s * dy, s * dx + c * dy], axis=1) + m + x[:, :2]


def prior_information(correction, start_time, params):
    """Information matrix of the correction: random walk between the knots and the start pose."""
    n = len(correction.knots)
    J = np.zeros((5 * n + 4, 4 * n))
    dt = np.diff(correction.knots)
    path = np.diff(correction.camera(correction.knots), axis=0)
    walk_scale = max(params.walk_scale, 1e-7)  # 1e-7 keeps the scale at zero
    for i in range(n - 1):
        a, b = 4 * i, 4 * (i + 1)
        w_yaw = 1 / (np.radians(params.walk_yaw) * np.sqrt(dt[i]))
        w_pos = 1 / (params.walk_position * np.sqrt(dt[i]))
        w_scale = 1 / (walk_scale * np.sqrt(dt[i]))
        J[a + 2, [b + 2, a + 2]] = w_yaw, -w_yaw
        J[a + 3, [b + 3, a + 3]] = w_scale, -w_scale
        # Heading and scale errors turn and stretch the path between the knots
        for d, turn in ((0, -path[i, 1]), (1, path[i, 0])):
            J[a + d, [b + d, a + d]] = w_pos, -w_pos
            J[a + d, [b + 2, a + 2]] = -w_pos * turn / 2
            J[a + d, [b + 3, a + 3]] = -w_pos * path[i, d] / 2
    j, f = correction.segment(start_time)
    # The scale is zero at the start up to a walk of 10 s
    for d, sigma in enumerate((params.start_position, params.start_position, np.radians(params.start_yaw),
                               walk_scale * np.sqrt(10.0))):
        J[4 * n + d, [4 * j + d, 4 * j + 4 + d]] = (1 - f) / sigma, f / sigma
    for i in range(n):
        J[4 * n + 4 + i, 4 * i + 3] = np.sqrt(params.knot_interval / params.scale_time) / params.scale_sigma
    return J.T @ J


def structure_weights(points, params):
    """1 for points on tall structure (walls, columns), support_weight for the rest."""
    if params.support_height <= 0:
        return np.ones(len(points))
    tree = cKDTree(np.column_stack([points[:, 1:3] / params.support_radius, points[:, 0] / params.support_time]))
    tall = [np.ptp(points[near, 3]) > params.support_height for near in tree.query_ball_point(tree.data, 1.0)]
    return np.where(tall, 1.0, params.support_weight)


def match_walls(t, p, points, field, start_time, params):
    """Correction of the anchored path (t, p) that puts the points [t, x, y, z] on the walls."""
    correction = Correction(t, p, params.knot_interval)
    height = points[:, 3] - np.interp(points[:, 0], t, p[:, 2])
    points = points[(height > params.min_height) & (height < params.max_height)]
    # One point per cell and knot interval, so that a textured spot does not outvote a wall
    cells = np.column_stack([np.round(points[:, 1:4] / params.cell),
                             np.floor((points[:, 0] - t[0]) / params.knot_interval)]).astype(int)
    points = points[np.unique(cells, axis=0, return_index=True)[1]]
    weights = structure_weights(points, params)
    prior = prior_information(correction, start_time, params)
    n = len(correction.knots)

    def refine(times, q, weight, scale):
        j, f = correction.segment(times)
        m = correction.camera(times)
        for _ in range(params.iterations):
            moved = correction.apply(times, q)
            distance, g = sample(field, moved, params.grid)
            # Geman-McClure kernel, cut off at three times its scale
            w = weight * params.point_weight / params.point_sigma**2 * (scale**2 / (scale**2 + distance**2))**2
            w[distance > 3 * scale] = 0
            arm = moved - m - correction.at(times)[:, :2]
            row = np.column_stack([g, g[:, 1] * arm[:, 0] - g[:, 0] * arm[:, 1], np.sum(g * arm, axis=1)])
            J = np.hstack([row * (1 - f)[:, None], row * f[:, None]])
            H, b = prior.copy(), prior @ correction.x.ravel()
            for k in np.unique(j):
                s, at = j == k, slice(4 * k, 4 * k + 8)
                Jw = J[s] * w[s, None]
                H[at, at] += Jw.T @ J[s]
                b[at] += Jw.T @ distance[s]
            step = -np.linalg.solve(H, b)
            correction.x += step.reshape(n, 4)
            if np.abs(step).max() < 1e-3:
                break

    # Outwards from the start pose: every step adds a few seconds, whose correction the random walk
    # predicts from the part matched so far.  The kernel can then be narrow from the beginning.
    end = start_time
    while end < t[-1]:
        end = min(end + params.step, t[-1])
        seen = points[:, 0] <= end
        for scale in params.scales:
            refine(points[seen, 0], points[seen, 1:3], weights[seen], scale)
    distance = [sample(field, xy, params.grid)[0]
                for xy in (points[:, 1:3], correction.apply(points[:, 0], points[:, 1:3]))]
    print(f"{len(points)} points, within 10 cm of a wall: {np.mean(distance[0] < 0.1):.0%} before, "
          f"{np.mean(distance[1] < 0.1):.0%} after; largest correction "
          f"{np.hypot(*correction.x[:, :2].T).max():.2f} m, {np.degrees(np.abs(correction.x[:, 2]).max()):.1f} deg, "
          f"{100 * np.abs(correction.x[:, 3]).max():.1f} % of scale")
    return correction


def score(t, p, truth):
    """Challenge score, RMSE and maximum of the horizontal error [m]."""
    truth = truth[truth[:, 0] >= SCORE_FROM]
    error = np.hypot(*(interpolate(truth[:, 0], t, p[:, :2]) - truth[:, 1:3]).T)
    return 100 * np.exp(-SCORE_DECAY * error).mean(), np.sqrt(np.mean(error**2)), error.max()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trajectory", type=Path, required=True, help="euroc_traj.csv of the run")
    parser.add_argument("--refined-trajectory", type=Path, help="more accurate path, same format")
    parser.add_argument("--tracks", type=Path, help="tracks.csv of the run (--log-dir)")
    parser.add_argument("--calibration", type=Path, required=True, help="kalibr_imucam_chain.yaml of the dataset")
    parser.add_argument("--start-poses", type=Path, required=True, help="init_gt_poses.csv of the dataset")
    parser.add_argument("--name", required=True, help="recording, as in the start pose file")
    parser.add_argument("--floorplan", type=Path, help="floorplan mask (PNG, 1 cm per pixel, walls dark)")
    parser.add_argument("--ground-truth", type=Path, help="only to print the score")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.floorplan and not args.tracks:
        parser.error("--floorplan needs --tracks")

    params = replace(Params(), **REFINED) if args.refined_trajectory else Params()
    start = load_start_pose(args.start_poses, args.name)
    filtered = load_camera_path(args.trajectory, args.calibration)
    path = load_camera_path(args.refined_trajectory, args.calibration) if args.refined_trajectory else filtered
    t, p, q = path
    if not t[0] <= start[0] <= t[-1]:
        sys.exit(f"[ERROR] the start pose at {start[0]:.3f} s is outside the trajectory")
    move, q = anchor(t, p, q, start)
    p = move(p)
    truth = np.loadtxt(args.ground_truth) if args.ground_truth else None
    if truth is not None:
        print("start pose only: score {:.1f}, RMSE {:.3f} m, max {:.2f} m".format(*score(t, p, truth)))
    if args.floorplan:
        points = load_points(args.tracks, params)
        if args.refined_trajectory:
            points = carry_points(points, filtered, path)
        points[:, 1:] = move(points[:, 1:])
        correction = match_walls(t, p, points, wall_distance(args.floorplan, params), start[0], params)
        x = correction.at(t)
        p = np.column_stack([p[:, :2] + x[:, :2], p[:, 2]])
        q = multiply(about_z(x[:, 2]), q)
        if truth is not None:
            print("with the walls:  score {:.1f}, RMSE {:.3f} m, max {:.2f} m".format(*score(t, p, truth)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.out, np.column_stack([t, p, q]), fmt=["%.6f"] * 4 + ["%.8f"] * 4)


if __name__ == "__main__":
    main()
