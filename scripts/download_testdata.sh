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
# The script prefers trimmed 60-second subsets (~150 MB, hosted on this
# repo's GitHub Releases as v0-testdata) for CI speed.
# Set USE_ASL=1 to download the full sequences from the ETH Research Collection
# (https://www.research-collection.ethz.ch/entities/researchdata/bcaf173e-5dac-484b-bc37-faf97a594f1f).
# Note: the ETH collection serves grouped ZIPs (~5–12 GB per environment);
# only the requested sequence's ZIP is fetched from them (HTTP range requests,
# scripts/fetch_zip_member.py), with a Hugging Face mirror as fallback.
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
USE_ASL="${USE_ASL:-0}"

# GitHub Release hosting trimmed 60-second subsets (~150 MB each, zstd-compressed)
# Update this tag when test data is re-published.
GH_RELEASE_BASE="https://github.com/hellovuong/ekf-vio/releases/download/v0-testdata"

# Official ETH Research Collection (grouped ZIPs — one ZIP per environment).
# Source: https://www.research-collection.ethz.ch/entities/researchdata/bcaf173e-5dac-484b-bc37-faf97a594f1f
# Each ZIP contains all sequences for that environment; only the requested
# sequence's ZIP is read out of it with range requests.
#   Vicon Room 1 (~5.7 GB): V1_01_easy … V1_03_difficult
#   Vicon Room 2 (~5.7 GB): V2_01_easy … V2_03_difficult
eth_group_url() {
  case "$1" in
    vicon_room1) echo "https://www.research-collection.ethz.ch/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/download" ;;
    vicon_room2) echo "https://www.research-collection.ethz.ch/bitstreams/ea12bc01-3677-4b4c-853d-87c7870b8c44/download" ;;
  esac
}

# Mirror of the same group ZIPs (identical layout), used when the ETH server
# is unavailable — it returned HTTP 500 for vicon_room1 in Dec 2026.
mirror_group_url() {
  case "$1" in
    vicon_room1) echo "https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/vicon_room1.zip" ;;
    vicon_room2) echo "https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/vicon_room2.zip" ;;
  esac
}

# TUM-VI 512x512 EuRoC exports, each with an .md5 next to it.
TUMVI_BASE="https://cdn2.vision.in.tum.de/tumvi/exported/euroc/512_16"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

seq_to_group() {
  case "$1" in
    V1_*) echo "vicon_room1" ;;
    V2_*) echo "vicon_room2" ;;
    *) echo "" ;;
  esac
}

DEFAULT_SEQUENCES=(V1_01_easy)
SEQUENCES=("${@:-${DEFAULT_SEQUENCES[@]}}")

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

download_sequence() {
  local seq="$1"
  local dest="$CACHE_DIR/$seq"

  if [[ -d "$dest/mav0" ]]; then
    echo "[SKIP] $seq already cached at $dest"
    return 0
  fi

  echo "[INFO] Downloading $seq ..."
  if [[ "$seq" == tumvi_* ]]; then
    download_tumvi "$seq" "$dest"
    echo "[DONE] $seq -> $dest"
    return 0
  fi
  mkdir -p "$dest"

  if [[ "$USE_ASL" == "1" ]]; then
    # Full sequence from the grouped EuRoC ZIP.  Only the sequence's own ZIP
    # (<group>/<seq>/<seq>.zip, 0.7-1.2 GB) is fetched, via HTTP range
    # requests, instead of the whole ~6 GB group archive.
    local group
    group="$(seq_to_group "$seq")"
    if [[ -z "$group" ]]; then
      echo "[ERROR] Cannot determine group ZIP for sequence: $seq" >&2
      return 1
    fi
    local member="${group}/${seq}/${seq}.zip"
    local seq_zip="$CACHE_DIR/_${seq}.zip"
    local ok=0
    local url
    for url in "$(eth_group_url "$group")" "$(mirror_group_url "$group")"; do
      echo "[INFO] Fetching $member from $url ..."
      if python3 -I "$SCRIPT_DIR/fetch_zip_member.py" "$url" "$member" "$seq_zip"; then
        ok=1
        break
      fi
      echo "[WARN] Download from $url failed — trying next source" >&2
    done
    if [[ "$ok" != "1" ]]; then
      echo "[ERROR] Could not download $seq from any source" >&2
      rm -f "$seq_zip"
      return 1
    fi
    echo "[INFO] Extracting $seq.zip ..."
    unzip -q "$seq_zip" -d "$dest"
    rm -f "$seq_zip"
  else
    # Trimmed subset from GitHub Releases
    local url="$GH_RELEASE_BASE/${seq}_60s.tar.zst"
    local archive="$CACHE_DIR/${seq}_60s.tar.zst"
    fetch "$url" "$archive" || {
      echo "[WARN] GitHub Release not found for $seq — falling back to ASL full dataset"
      USE_ASL=1 download_sequence "$seq"
      return
    }
    echo "[INFO] Extracting $archive ..."
    tar --zstd -xf "$archive" -C "$dest"
    rm -f "$archive"
  fi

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
