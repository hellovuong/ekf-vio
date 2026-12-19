#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause

"""Export clang source-based coverage as an lcov file (macOS, build with coverage=True).

    LLVM_PROFILE_FILE="$PWD/build/Release/profraw/%p.profraw" ctest --preset conan-release
    python3 scripts/export_coverage.py --build build/Release --out coverage.info

Covers include/ and src/. llvm-cov does not know the LCOV_EXCL_START/STOP markers,
so lines between them are dropped here.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def excluded_lines(source: Path) -> set[int]:
    """Line numbers between LCOV_EXCL_START and LCOV_EXCL_STOP, markers included."""
    excluded, active = set(), False
    for number, line in enumerate(source.read_text().splitlines(), start=1):
        active = active or "LCOV_EXCL_START" in line
        if active:
            excluded.add(number)
        if "LCOV_EXCL_STOP" in line:
            active = False
    return excluded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", type=Path, default=Path("build/Release"))
    parser.add_argument("--out", type=Path, default=Path("coverage.info"))
    args = parser.parse_args()

    profiles = sorted((args.build / "profraw").glob("*.profraw"))
    binaries = sorted(args.build.glob("*_test"))
    if not profiles or not binaries:
        print(f"no profiles or test binaries in {args.build}", file=sys.stderr)
        return 1

    profdata = args.build / "coverage.profdata"
    subprocess.run(
        ["xcrun", "llvm-profdata", "merge", "-sparse", *profiles, "-o", profdata], check=True
    )
    objects = [arg for binary in binaries for arg in ("-object", binary)]
    report = subprocess.run(
        ["xcrun", "llvm-cov", "export", "-format=lcov", "-skip-functions", "-skip-branches",
         f"-instr-profile={profdata}", *objects[1:], ROOT / "include", ROOT / "src"],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout

    out, source, lines = [], None, {}
    total = hit = 0
    for record in report.splitlines():
        if record.startswith("SF:"):
            source, lines = Path(record[3:]), {}
        elif record.startswith("DA:"):
            number, count = record[3:].split(",")[:2]
            lines[int(number)] = int(count)
        elif record == "end_of_record":
            skip = excluded_lines(source)
            kept = {n: c for n, c in lines.items() if n not in skip}
            covered = sum(c > 0 for c in kept.values())
            out.append(f"SF:{source.relative_to(ROOT)}")
            out += [f"DA:{n},{c}" for n, c in sorted(kept.items())]
            out += [f"LF:{len(kept)}", f"LH:{covered}", "end_of_record"]
            total += len(kept)
            hit += covered

    if total == 0:
        print("llvm-cov reported no lines for include/ and src/", file=sys.stderr)
        return 1
    args.out.write_text("\n".join(out) + "\n")
    print(f"lines: {100 * hit / total:.1f}% ({hit} of {total}) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
