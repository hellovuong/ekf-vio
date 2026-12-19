#!/usr/bin/env python3
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""Extract one member of a remote ZIP over HTTP range requests.

The EuRoC archives are grouped per environment (~6 GB each) while the
regression job needs one sequence (~0.7-1.2 GB). Reading the ZIP's central
directory and the one member through range requests downloads only that
member.

Usage:
    fetch_zip_member.py URL MEMBER OUTPUT

Exits non-zero if the server does not support range requests, the member is
missing, or the download fails after retries.
"""

import io
import shutil
import sys
import time
import urllib.request
import zipfile

CHUNK = 16 << 20  # 16 MiB per range request
RETRIES = 4


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file object backed by HTTP range requests."""

    def __init__(self, url: str) -> None:
        super().__init__()
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            # Follow redirects once and keep the final URL (CDN) for ranges.
            self.url = r.url
            self.size = int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges", "bytes") == "none":
                raise RuntimeError(f"server does not support range requests: {url}")
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(RETRIES):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise RuntimeError(f"expected HTTP 206, got {r.status}")
                    return r.read()
            except Exception as exc:  # noqa: BLE001 - retried, then re-raised
                if attempt == RETRIES - 1:
                    raise
                wait = 2 ** (attempt + 1)
                print(f"[WARN] range {start}-{end} failed ({exc}); retry in {wait}s", file=sys.stderr)
                time.sleep(wait)
        raise AssertionError("unreachable")

    def readinto(self, b) -> int:
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = self._get(self.pos, end)
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    url, member, output = sys.argv[1:]
    raw = HttpRangeFile(url)
    with zipfile.ZipFile(io.BufferedReader(raw, buffer_size=CHUNK)) as z:
        info = z.getinfo(member)  # KeyError if missing
        print(f"[INFO] {member}: {info.file_size / 1e6:.0f} MB of {raw.size / 1e9:.1f} GB archive")
        with z.open(info) as src, open(output, "wb") as dst:
            shutil.copyfileobj(src, dst, length=CHUNK)
    return 0


if __name__ == "__main__":
    sys.exit(main())
