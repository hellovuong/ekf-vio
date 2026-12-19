#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""
Viewer layout for euroc_runner recordings (entities: see app/rerun_logger.hpp).

euroc_runner loads the generated file at startup. Run this again after editing
the layout or after changing the Rerun version:

    python3 scripts/rerun_layout.py                  # writes config/ekf_vio.rbl
    python3 scripts/rerun_layout.py -o other.rbl
"""

import argparse
from pathlib import Path

import rerun.blueprint as rrb

LEFT = "/world/camera/left"
WHOLE_PAST = rrb.VisibleTimeRanges(
    [
        rrb.VisibleTimeRange(
            timeline,
            start=rrb.TimeRangeBoundary.infinite(),
            end=rrb.TimeRangeBoundary.cursor_relative(),
        )
        for timeline in ("stable_time", "frame")
    ]
)


def world() -> rrb.Spatial3DView:
    return rrb.Spatial3DView(
        name="World",
        origin="/world",
        # The 2D overlays belong to the image views
        contents=["/world/**", f"- {LEFT}/**", f"+ {LEFT}"],
        # Trajectories are logged one segment per frame
        overrides={
            "/world/est_trajectory": WHOLE_PAST,
            "/world/gt_trajectory": WHOLE_PAST,
        },
    )


def left(name: str, *overlays: str) -> rrb.Spatial2DView:
    contents = [LEFT] + [f"{LEFT}/{o}/**" for o in overlays]
    return rrb.Spatial2DView(name=name, origin=LEFT, contents=contents)


def right() -> rrb.Spatial2DView:
    return rrb.Spatial2DView(name="Right: stereo matches (--debug)", origin="/right")


def plot(name: str, *paths: str, y_range=None) -> rrb.TimeSeriesView:
    return rrb.TimeSeriesView(
        name=name,
        origin="/plots",
        contents=[f"/plots/{p}/**" for p in paths],
        axis_y=rrb.ScalarAxis(range=y_range) if y_range else None,
    )


def per_axis(title: str, group: str) -> rrb.Vertical:
    return rrb.Vertical(*[plot(f"{title} {a}", f"{group}/{a}") for a in "xyz"], name=title)


def layout() -> rrb.Blueprint:
    overview = rrb.Horizontal(
        world(),
        rrb.Vertical(
            left("Left: tracks", "trails", "points"),
            plot("NIS / dof (expect 1)", "nis_per_dof", y_range=(0.0, 2.0)),
            plot("NEES (expect 3)", "nees", y_range=(0.0, 50.0)),
            plot("Features", "tracker"),
            row_shares=[3, 1, 1, 1],
        ),
        column_shares=[3, 2],
        name="Overview",
    )
    vision = rrb.Vertical(
        rrb.Horizontal(
            left("Left: tracker outcome", "trails", "points", "lost"),
            right(),
            left("Left: filter tracks and landmarks (--debug)", "tracks", "landmarks"),
        ),
        rrb.Horizontal(
            plot("Features", "tracker"),
            plot("Points lost, by cause", "tracker_losses"),
            rrb.TextDocumentView(name="Legend", origin="/info/legend"),
        ),
        row_shares=[3, 2],
        name="Vision",
    )
    consistency = rrb.Vertical(
        rrb.Horizontal(
            per_axis("Position error [m]", "position_error"),
            per_axis("Rotation error [deg]", "rotation_error"),
        ),
        rrb.Horizontal(
            plot("Yaw error [deg]", "yaw_error"),
            plot("Yaw NEES (expect 1)", "yaw_nees", y_range=(0.0, 10.0)),
            plot("NEES (expect 3)", "nees", y_range=(0.0, 50.0)),
            plot("NIS / dof (expect 1)", "nis_per_dof", y_range=(0.0, 2.0)),
        ),
        row_shares=[3, 1],
        name="Consistency",
    )
    state = rrb.Vertical(
        rrb.Horizontal(
            per_axis("Gyro bias [rad/s]", "gyro_bias"),
            per_axis("Accel bias [m/s2]", "accel_bias"),
            per_axis("Gyro scale correction [%]", "gyro_scale"),
        ),
        plot("Speed [m/s]", "speed"),
        row_shares=[3, 1],
        name="State",
    )
    update = rrb.Grid(
        plot("Feature tracks", "filter_tracks"),
        plot("Schmidt landmarks", "landmarks"),
        plot("Landmark promotion gap [mm]", "promotion_gap_mm"),
        plot("Residual rows", "filter_rows"),
        plot("Correction: position [mm], rotation [mdeg]", "correction"),
        plot("Time per stage [ms]", "timing_ms"),
        plot("Frames dropped by the viewer link", "dropped_frames"),
        rrb.TextDocumentView(name="Config", origin="/info/config"),
        name="Update",
    )
    return rrb.Blueprint(
        rrb.Tabs(overview, vision, consistency, state, update, active_tab=0),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline="stable_time"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the Rerun layout for euroc_runner.")
    default = Path(__file__).resolve().parent.parent / "config" / "ekf_vio.rbl"
    parser.add_argument("-o", "--output", type=Path, default=default)
    args = parser.parse_args()
    layout().save("ekf_vio", args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
