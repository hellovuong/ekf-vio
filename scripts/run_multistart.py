#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""
Run euroc_runner on a converted TUM-VI room from several start frames and write the
mean and the spread of the metrics, ready for check_regression.py.

Runs are deterministic, but the error depends on where the filter starts, so a
single run says little about a filter change.

Usage:
    python3 scripts/run_multistart.py \
        --runner build/Release/euroc_runner \
        --data   ~/.cache/ekf-vio-data/tumvi_room1 \
        --config config/tumvi_room.yaml \
        --out    results/tumvi_room1
"""

import argparse
import csv
import os
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Metrics whose standard deviation over the starts is written as <metric>_start_std.
SPREAD = ("ate_rmse", "rpe_trans_rmse", "rpe_rot_rmse_deg")
EVALUATE = Path(__file__).resolve().parent / "evaluate_euroc.py"


def make_sequence(src: Path, dst: Path, skip: int) -> None:
    """Link src into dst, leaving out the first `skip` stereo frames."""
    for item in ("imu0", "state_groundtruth_estimate0", "cam0/data", "cam1/data"):
        link = dst / "mav0" / item
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(src / "mav0" / item, target_is_directory=True)
    for cam in ("cam0", "cam1"):
        header, *rows = (src / "mav0" / cam / "data.csv").read_text().splitlines(True)
        (dst / "mav0" / cam / "data.csv").write_text("".join([header, *rows[skip:]]))


def run_start(args, skip: int) -> dict[str, float]:
    out = args.out / f"start{skip}"
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("euroc_traj.csv", "metrics.csv"):
        (out / stale).unlink(missing_ok=True)
    # One thread per run: the runs themselves are parallel.
    env = {**os.environ, "OPENCV_FOR_THREADS_NUM": "1", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory() as tmp, open(out / "run.log", "w") as log:
        make_sequence(args.data, Path(tmp), skip)
        for cmd in (
            [args.runner, tmp, args.config],
            # The converted ground truth is at 20 Hz, hence --max-dt 0.06.
            [sys.executable, EVALUATE, "--est", "euroc_traj.csv", "--out", ".", "--no-plot",
             "--gt", args.data / "mav0/state_groundtruth_estimate0/data.csv",
             "--max-dt", "0.06", "--rpe-skip-gaps"],
        ):
            subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=log, check=True)
    with open(out / "metrics.csv") as f:
        return {row["metric"]: float(row["value"]) for row in csv.DictReader(f)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Average euroc_runner over start frames.")
    for name in ("--runner", "--data", "--config", "--out"):
        parser.add_argument(name, required=True, type=lambda p: Path(p).expanduser().resolve())
    parser.add_argument("--starts", type=int, nargs="+", default=[0, 2, 4, 6, 8, 10],
                        help="stereo frames to drop at the start of each run")
    parser.add_argument("--jobs", type=int, default=1, help="runs at the same time (default: 1)")
    args = parser.parse_args()

    # A failed run must not leave older results for check_regression.py to pass.
    (args.out / "metrics.csv").unlink(missing_ok=True)

    runs, failed = {}, False
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = {skip: pool.submit(run_start, args, skip) for skip in args.starts}
        for skip, future in futures.items():
            try:
                m = runs[skip] = future.result()
            except subprocess.CalledProcessError as e:
                print(f"[FAIL] start {skip}: exit code {e.returncode}", file=sys.stderr)
                print((args.out / f"start{skip}" / "run.log").read_text()[-3000:], file=sys.stderr)
                failed = True
                continue
            print(f"start {skip:2d}: ATE {m['ate_rmse']:.4f} m, RPE {m['rpe_trans_rmse']:.5f} m"
                  f" / {m['rpe_rot_rmse_deg']:.4f} deg, {int(m['num_associated'])} poses")
    if failed:
        return 1

    # Mean over the starts, but the smallest pose count: no run may stop early.
    with open(args.out / "metrics.csv", "w") as f:
        f.write("metric,value\n")
        for key in next(iter(runs.values())):
            values = [m[key] for m in runs.values()]
            value = min(values) if key == "num_associated" else sum(values) / len(values)
            f.write(f"{key},{value:.8f}\n")
            if key in SPREAD and len(values) > 1:
                f.write(f"{key}_start_std,{statistics.stdev(values):.8f}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
