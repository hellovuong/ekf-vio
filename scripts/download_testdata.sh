#!/usr/bin/env bash
# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
#
# Download EuRoC MAV and TUM-VI room sequences for regression testing.
# Data is cached in ~/.cache/ekf-vio-data to avoid re-downloading on repeated runs.
#
# Usage:
#   ./scripts/download_testdata.sh [sequence ...]
#
# Examples:
#   ./scripts/download_testdata.sh                         # default: V1_01_easy
#   ./scripts/download_testdata.sh V1_01_easy V1_02_medium
#   ./scripts/download_testdata.sh tumvi_room1             # also converts it
#
# TUM-VI rooms (tumvi_room1 ... tumvi_room6) are 1.7 GB each to download and about
# 550 MB once converted; the original is deleted. They need numpy, PyYAML and OpenCV.
#
# EuRoC comes from the ETH Research Collection
# (https://www.research-collection.ethz.ch/entities/researchdata/bcaf173e-5dac-484b-bc37-faf97a594f1f),
# with a Hugging Face mirror as fallback. Both hold one ~6 GB ZIP per environment, of which only the
# requested sequence (0.7-1.2 GB) is fetched (HTTP range requests, scripts/fetch_zip_member.py).
#
# Output layout in cache dir:
#   ~/.cache/ekf-vio-data/
#     V1_01_easy/
#       mav0/
#         cam0/data/          ← left images
#         cam1/data/          ← right images
#         imu0/data.csv
#         state_groundtruth_estimate0/data.csv

set -euo pipefail

CACHE_DIR="${EKF_VIO_DATA_DIR:-$HOME/.cache/ekf-vio-data}"

# Sources of the ZIP of Vicon Room $1, in the order to try
vicon_urls() {
  case "$1" in
    1) echo "https://www.research-collection.ethz.ch/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/download" ;;
    2) echo "https://www.research-collection.ethz.ch/bitstreams/ea12bc01-3677-4b4c-853d-87c7870b8c44/download" ;;
  esac
  echo "https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/vicon_room$1.zip"
}

# TUM-VI 512x512 EuRoC exports, each with an .md5 next to it.
TUMVI_BASE="https://cdn2.vision.in.tum.de/tumvi/exported/euroc/512_16"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SEQUENCES=("${@:-V1_01_easy}")

mkdir -p "$CACHE_DIR"

# This script must also run on stock macOS: bash 3.2, and curl but no wget.
fetch() {
  curl --fail --location --silent --show-error --retry 4 --output "$2" "$1"
}

download_tumvi() {
  local seq="$1" dest="$2"
  local name="dataset-${seq#tumvi_}_512_16"
  local tmp="$CACHE_DIR/_${seq}"

  rm -rf "$tmp"
  mkdir -p "$tmp"
  fetch "$TUMVI_BASE/$name.tar.md5" "$tmp/$name.tar.md5"
  fetch "$TUMVI_BASE/$name.tar" "$tmp/$name.tar"
  local want got
  want="$(cut -d' ' -f1 "$tmp/$name.tar.md5")"
  got="$(openssl dgst -md5 -r "$tmp/$name.tar" | cut -d' ' -f1)"
  if [[ "$got" != "$want" ]]; then
    echo "[ERROR] $name.tar: md5 $got, expected $want" >&2
    return 1
  fi
  tar -xf "$tmp/$name.tar" -C "$tmp"
  rm "$tmp/$name.tar"
  # Convert next to the target, so an interrupted run leaves no partial sequence.
  python3 "$SCRIPT_DIR/prepare_tumvi.py" --src "$tmp/$name" --dst "$tmp/converted"
  # The export has no IMU temperature: read it from the raw bag (range requests, < 1 min)
  python3 "$SCRIPT_DIR/tumvi_temperature.py" --seq "${seq#tumvi_}" --dst "$tmp/converted"
  mkdir -p "$dest"
  mv "$tmp/converted/mav0" "$dest/mav0"
  rm -rf "$tmp"
}

download_euroc() {
  local seq="$1" dest="$2"
  local room="${seq:1:1}"
  local member="vicon_room$room/$seq/$seq.zip"
  local seq_zip="$CACHE_DIR/_$seq.zip"
  local url
  for url in $(vicon_urls "$room"); do
    echo "[INFO] Fetching $member from $url ..."
    if python3 -I "$SCRIPT_DIR/fetch_zip_member.py" "$url" "$member" "$seq_zip"; then
      mkdir -p "$dest"
      unzip -q "$seq_zip" -d "$dest"
      rm -f "$seq_zip"
      return 0
    fi
    echo "[WARN] Download from $url failed" >&2
  done
  rm -f "$seq_zip"
  echo "[ERROR] Could not download $seq from any source" >&2
  return 1
}

download_sequence() {
  local seq="$1"
  local dest="$CACHE_DIR/$seq"

  if [[ -d "$dest/mav0" ]]; then
    echo "[SKIP] $seq already cached at $dest"
    return 0
  fi

  echo "[INFO] Downloading $seq ..."
  case "$seq" in
    tumvi_*) download_tumvi "$seq" "$dest" ;;
    V1_* | V2_*) download_euroc "$seq" "$dest" ;;
    *)
      echo "[ERROR] Unknown sequence: $seq" >&2
      return 1
      ;;
  esac
  echo "[DONE] $seq -> $dest"
}

for seq in "${SEQUENCES[@]}"; do
  download_sequence "$seq"
done

echo ""
echo "All requested sequences ready in: $CACHE_DIR"
echo "Paths:"
for seq in "${SEQUENCES[@]}"; do
  echo "  $seq  ->  $CACHE_DIR/$seq"
done
