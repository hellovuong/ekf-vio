#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""
Convert a recording of the Hilti-Trimble SLAM Challenge 2026 into input for euroc_runner.

Usage:
    python3 scripts/prepare_hilti.py \
        --bag /path/to/floor_2/2025-10-28/run_2/rosbag/rosbag.db3 \
        --calibration /path/to/kalibr_imucam_chain.yaml \
        --ground-truth /path/to/floor_2_2025-10-28_run_2.txt \
        --dst ~/.cache/ekf-vio-data/hilti_f2_1028_r2

Run it with config/hilti_2026.yaml.

1. Both cameras are decoded at half size (736x720) in grey and written as PNG.
   The script checks the camera block of the config against the dataset's
   calibration file and refuses to run if they disagree.

2. The ground truth (optional) is the pose of cam0.  It is moved to the IMU with the
   calibrated extrinsics, and the velocity comes from a local quadratic fit;
   biases are unknown and written as zero.

The bag is read with sqlite3, so ROS 2 is not needed.
Needs numpy, PyYAML and OpenCV (pip install -r requirements-dev.txt).
"""

import argparse
import itertools
import sqlite3
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

CAMERAS = ("cam0", "cam1")
SHAPE = (720, 736)  # rows, columns after halving
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "hilti_2026.yaml"


def load_yaml(path):
    """The dataset files start with OpenCV's '%YAML:1.0', which is not a valid directive."""
    return yaml.safe_load(Path(path).read_text().replace("%YAML:1.0", "#", 1))


def check_config(chain, config):
    """Stops if the camera block of the config is not the dataset calibration at half size."""
    camera = config["camera"]
    for i, name in enumerate(CAMERAS):
        fx, fy, cx, cy = chain[name]["intrinsics"]
        # Halving averages pixels 2k and 2k+1, whose common centre is 2k + 0.5
        want = [fx / 2, fy / 2, (cx + 0.5) / 2 - 0.5, (cy + 0.5) / 2 - 0.5,
                *chain[name]["distortion_coeffs"]]
        have = [camera[name][k] for k in ("fx", "fy", "cx", "cy")] + camera[name]["distortion"]
        T_bs = np.linalg.inv(np.array(chain[name]["T_cam_imu"]))
        if not (np.allclose(want, have, rtol=0, atol=1e-6)
                and np.allclose(T_bs.ravel(), camera[f"T_BS{i}"], rtol=0, atol=1e-6)):
            sys.exit(f"[ERROR] {name}: the config and the calibration file disagree")


# ---------------------------------------------------------------------------
# Bag (CDR messages in sqlite)
# ---------------------------------------------------------------------------

def stamp(message):
    """Header stamp [ns]; it follows the 4-byte CDR header."""
    sec, nsec = struct.unpack_from("<iI", message, 4)
    return sec * 10**9 + nsec


def messages(db, topic):
    row = db.execute("select id from topics where name = ?", (topic,)).fetchone()
    if row is None:
        sys.exit(f"[ERROR] the bag has no topic {topic}")
    return (m for (m,) in db.execute(
        "select data from messages where topic_id = ? order by timestamp", row))


def imu_reading(message):
    """sensor_msgs/Imu: orientation 4 + covariance 9, gyro 3 + 9, accelerometer 3 + 9."""
    frame_id_length = struct.unpack_from("<I", message, 12)[0]
    end = 16 + frame_id_length
    start = 4 + (end - 4 + 7) // 8 * 8  # doubles are aligned to 8 bytes after the CDR header
    v = struct.unpack_from("<37d", message, start)
    return (stamp(message), *v[13:16], *v[25:28])


def write_image(job):
    path, message = job
    cv2.setNumThreads(1)
    jpeg = np.frombuffer(message[message.index(b"\xff\xd8\xff"):], np.uint8)
    image = cv2.imdecode(jpeg, cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if image is None or image.shape != SHAPE:
        raise RuntimeError(f"{path}: expected a {SHAPE[1]}x{SHAPE[0]} image after halving")
    if not cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise RuntimeError(f"cannot write {path}")


def convert_camera(db, name, dst, pool):
    out = dst / name
    (out / "data").mkdir(parents=True, exist_ok=True)
    stamps = []

    def jobs():
        for message in messages(db, f"/{name}/image_raw/compressed"):
            stamps.append(stamp(message))
            yield str(out / "data" / f"{stamps[-1]}.png"), message

    pending = jobs()
    while batch := list(itertools.islice(pending, 200)):  # bounds the memory
        list(pool.map(write_image, batch, chunksize=10))
    (out / "data.csv").write_text(
        "#timestamp [ns],filename\n" + "".join(f"{s},{s}.png\n" for s in stamps))
    return len(stamps)


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

def rotations(q):
    """Rotation matrices of unit quaternions [x, y, z, w]."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                    axis=1).reshape(-1, 3, 3)


def multiply(a, b):
    """Quaternion products a * b, [x, y, z, w]."""
    av, aw, bv, bw = a[:, :3], a[:, 3:], b[:, :3], b[:, 3:]
    return np.hstack([aw * bv + bw * av + np.cross(av, bv),
                      aw * bw - np.sum(av * bv, axis=1, keepdims=True)])


def quaternion(R):
    """Unit quaternion [x, y, z, w] of a rotation matrix (largest-eigenvalue form)."""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
                  [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    return np.linalg.eigh(K)[1][:, -1]


def convert_ground_truth(path, T_cam_imu, dst, half_window=4):
    """Rows 't x y z qx qy qz qw' of cam0 become EuRoC states of the IMU."""
    gt = np.loadtxt(path)
    t = gt[:, 0]
    p = gt[:, 1:4] + rotations(gt[:, 4:8]) @ T_cam_imu[:3, 3]
    q_ci = quaternion(T_cam_imu[:3, :3])
    q = multiply(gt[:, 4:8] / np.linalg.norm(gt[:, 4:8], axis=1, keepdims=True),
                 np.tile(q_ci, (len(t), 1)))
    out = dst / "state_groundtruth_estimate0"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "data.csv", "w") as f:
        f.write("#timestamp [ns],p[3],q_wxyz[4],v[3],b_g[3],b_a[3]\n")
        for i in range(half_window, len(t) - half_window):
            w = slice(i - half_window, i + half_window + 1)
            v = np.polyfit(t[w] - t[i], p[w], 2)[1]  # slope at t_i
            row = (*p[i], q[i, 3], *q[i, :3], *v, *np.zeros(6))
            f.write(",".join([str(round(t[i] * 1e9)), *(f"{x:.9f}" for x in row)]) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bag", type=Path, required=True, help="rosbag.db3 of the recording")
    parser.add_argument("--calibration", type=Path, required=True,
                        help="kalibr_imucam_chain.yaml of the dataset")
    parser.add_argument("--ground-truth", type=Path, help="pose file of the recording")
    parser.add_argument("--dst", type=Path, required=True, help="output folder")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--jobs", type=int, default=4, help="processes that decode images")
    args = parser.parse_args()

    if not args.bag.is_file():
        sys.exit(f"[ERROR] no such bag: {args.bag}")
    chain = load_yaml(args.calibration)
    check_config(chain, load_yaml(args.config))
    dst = args.dst.expanduser() / "mav0"
    (dst / "imu0").mkdir(parents=True, exist_ok=True)

    db = sqlite3.connect(f"file:{args.bag}?mode=ro", uri=True)
    imu = [imu_reading(m) for m in messages(db, "/imu/data_raw")]
    (dst / "imu0" / "data.csv").write_text(
        "#timestamp [ns],w[3] [rad/s],a[3] [m/s^2]\n"
        + "".join(",".join(map(repr, row)) + "\n" for row in imu))
    print(f"imu0: {len(imu)} readings")
    with ProcessPoolExecutor(args.jobs) as pool:
        for name in CAMERAS:
            print(f"{name}: {convert_camera(db, name, dst, pool)} images")
    if args.ground_truth:
        convert_ground_truth(args.ground_truth, np.array(chain["cam0"]["T_cam_imu"]), dst)


if __name__ == "__main__":
    main()
