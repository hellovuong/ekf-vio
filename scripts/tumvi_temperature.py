#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""Read the IMU temperature of a TUM-VI sequence from its raw rosbag.

The EuRoC export drops the temperature.  The raw bags carry it in every /imu0 message (the
first off-diagonal entry of orientation_covariance, in °C).  The bags are 5-40 GB, so this
reads only what it needs over HTTP range requests: the bag index, the index of every chunk,
and a few /imu0 messages per chunk (about 5 Hz, plenty for a temperature that changes over
minutes).  Uncompressed bags only (all TUM-VI raw bags are).

Writes <dst>/mav0/imu0/temperature.csv:  timestamp [ns] (bag receive time, within ~1 ms of
the exported IMU stamps), temperature [°C].  EurocReader interpolates it onto the IMU samples.

    python3 scripts/tumvi_temperature.py --seq room1 --dst ~/data/tumvi/room1
"""

import argparse
import concurrent.futures as cf
import pathlib
import struct
import sys
import urllib.request

BASE = "https://cdn2.vision.in.tum.de/tumvi/raw/dataset-{seq}.bag"
OP_MSG_DATA, OP_INDEX_DATA, OP_CHUNK_INFO, OP_CONNECTION = 2, 4, 6, 7


def fetch(url: str, start: int, stop: int) -> bytes:
    """Bytes [start, stop) of url, with retries."""
    err = None
    for _ in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if r.status == 206 and len(data) == stop - start:
                return data
            err = RuntimeError(f"HTTP {r.status}, {len(data)} of {stop - start} bytes")
        except OSError as e:
            err = e
    raise RuntimeError(f"range {start}-{stop} of {url} failed: {err}")


def parse_header(h: bytes) -> dict:
    fields, i = {}, 0
    while i < len(h):
        (n,) = struct.unpack_from("<I", h, i)
        key, value = h[i + 4 : i + 4 + n].split(b"=", 1)
        fields[key.decode()] = value
        i += 4 + n
    return fields


def records(buf: bytes):
    """Complete (header, data) records of a rosbag 2.0 byte range."""
    i = 0
    while i + 4 <= len(buf):
        (hl,) = struct.unpack_from("<I", buf, i)
        if i + 8 + hl > len(buf):
            return
        h = parse_header(buf[i + 4 : i + 4 + hl])
        (dl,) = struct.unpack_from("<I", buf, i + 4 + hl)
        ds = i + 8 + hl
        if ds + dl > len(buf):
            return
        yield h, buf[ds : ds + dl]
        i = ds + dl


def u32(b: bytes) -> int:
    return struct.unpack("<I", b)[0]


def u64(b: bytes) -> int:
    return struct.unpack("<Q", b)[0]


def read_temperature(url: str, per_chunk: int, workers: int):
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    head = fetch(url, 0, 4096 + 13)
    if head[:13] != b"#ROSBAG V2.0\n":
        raise RuntimeError(f"{url}: not a rosbag 2.0")
    (hl,) = struct.unpack_from("<I", head, 13)
    index_pos = u64(parse_header(head[17 : 17 + hl])["index_pos"])

    imu_conn, chunk_pos = None, []
    for h, d in records(fetch(url, index_pos, size)):
        op = h["op"][0]
        if op == OP_CONNECTION and h["topic"] == b"/imu0":
            imu_conn = u32(h["conn"])
        elif op == OP_CHUNK_INFO:
            chunk_pos.append(u64(h["chunk_pos"]))
    if imu_conn is None:
        raise RuntimeError(f"{url}: no /imu0 topic")
    chunk_pos.sort()
    ends = [*chunk_pos[1:], index_pos]

    def chunk(i: int):
        start, end = chunk_pos[i], ends[i]
        h0 = fetch(url, start, start + 512)
        (hl,) = struct.unpack_from("<I", h0, 0)
        ch = parse_header(h0[4 : 4 + hl])
        if ch["compression"] != b"none":
            raise RuntimeError(f"{url}: compressed chunk ({ch['compression'].decode()})")
        (dl,) = struct.unpack_from("<I", h0, 4 + hl)
        data_start = start + 8 + hl
        offsets = []  # (receive time ns, offset in the chunk data) of the /imu0 messages
        for h, d in records(fetch(url, data_start + dl, end)):
            if h["op"][0] == OP_INDEX_DATA and u32(h["conn"]) == imu_conn:
                for k in range(u32(h["count"])):
                    sec, nsec, off = struct.unpack_from("<IIi", d, 12 * k)
                    offsets.append((sec * 10**9 + nsec, off))
        out = []
        for t, off in offsets[:: max(1, len(offsets) // per_chunk)][:per_chunk]:
            for h, d in records(fetch(url, data_start + off, data_start + off + 1024)):
                if h["op"][0] != OP_MSG_DATA:
                    continue
                # sensor_msgs/Imu: header (seq, stamp, frame_id), orientation (4 d),
                # orientation_covariance (9 d), ...
                (frame_len,) = struct.unpack_from("<I", d, 12)
                p = 16 + frame_len + 4 * 8
                out.append((t, struct.unpack_from("<d", d, p + 8)[0]))
                break
        return out

    samples = []
    with cf.ThreadPoolExecutor(workers) as ex:
        for part in ex.map(chunk, range(len(chunk_pos))):
            samples += part
    samples.sort()
    return samples


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seq", required=True, help="sequence name, e.g. room1 or magistrale2")
    ap.add_argument("--dst", required=True, type=pathlib.Path, help="converted sequence folder")
    ap.add_argument("--per-chunk", type=int, default=3, help="messages read per bag chunk")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    url = BASE.format(seq=args.seq)
    samples = read_temperature(url, args.per_chunk, args.workers)
    if not samples:
        print(f"{url}: no temperature samples", file=sys.stderr)
        return 1
    out = args.dst / "mav0" / "imu0" / "temperature.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write("#timestamp [ns],temperature [degC]\n")
        for t, temp in samples:
            f.write(f"{t},{temp:.6f}\n")
    span = (samples[-1][0] - samples[0][0]) * 1e-9
    print(
        f"{out}: {len(samples)} samples over {span:.0f} s, "
        f"{samples[0][1]:.2f} -> {samples[-1][1]:.2f} degC"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
