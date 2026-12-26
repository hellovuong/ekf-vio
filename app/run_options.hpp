// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>

namespace ekf_vio {

// Command line of euroc_runner (see kUsage)
struct RunOptions {
  std::string sequence;
  std::string config = "config/euroc.yaml";
  bool debug = false;
  std::string log_dir;       // empty: no analysis log
  std::string init_eval;     // CSV of the start evaluation; empty: normal run
  std::string profile_file;  // easy_profiler capture; empty: not profiled

  enum class Rerun : std::uint8_t { kOff, kConnect, kSpawn, kSave };
  Rerun rerun = Rerun::kOff;
  std::string rerun_url = "rerun+http://127.0.0.1:9876/proxy";
  std::string rerun_file = "ekf_vio.rrd";
  std::string rerun_layout = "config/ekf_vio.rbl";
};

inline constexpr const char* kUsage =
    "Usage: euroc_runner <euroc_sequence_path> [config.yaml] [options]\n"
    "  --spawn                       start a Rerun viewer (`rerun` on PATH) and stream to it\n"
    "  --connect [url]               stream to a running viewer\n"
    "                                (default rerun+http://127.0.0.1:9876/proxy)\n"
    "  --save-rerun-file [file.rrd]  write a recording, open it with `rerun file.rrd`\n"
    "  --layout file.rbl             viewer layout (default config/ekf_vio.rbl)\n"
    "  --debug                       debug log and tracker images; with a Rerun option also the\n"
    "                                right image and the outcome of every point and track\n"
    "  --log-dir dir                 write state.csv, tracks.csv and fej*.csv for analysis\n"
    "  --init-eval file.csv          attempt a start in motion over the whole sequence and write\n"
    "                                every attempt; the filter does not run\n"
    "  --profile [file.prof]         capture the profiling blocks (default ekf_vio.prof), open\n"
    "                                it with profiler_gui";

// Returns the options, or what is wrong with the arguments
[[nodiscard]] std::expected<RunOptions, std::string> parseOptions(std::span<char*> argv);

}  // namespace ekf_vio
