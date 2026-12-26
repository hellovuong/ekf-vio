// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "run_options.hpp"

#include <cstddef>
#include <map>
#include <optional>
#include <string_view>

namespace ekf_vio {

std::expected<RunOptions, std::string> parseOptions(std::span<char*> argv) {
  RunOptions opt;
  std::size_t next = 1;
  // The next argument, if there is one and it is not an option
  const auto value = [&]() -> std::optional<std::string> {
    if (next >= argv.size() || std::string_view(argv[next]).starts_with('-')) return std::nullopt;
    return argv[next++];
  };

  const auto sequence = value();
  if (!sequence) return std::unexpected("no sequence given");
  opt.sequence = *sequence;
  opt.config = value().value_or(opt.config);

  const std::map<std::string, std::string*> needs_value = {{"--layout", &opt.rerun_layout},
                                                           {"--log-dir", &opt.log_dir},
                                                           {"--init-eval", &opt.init_eval}};
  while (next < argv.size()) {
    const std::string arg = argv[next++];
    if (const auto it = needs_value.find(arg); it != needs_value.end()) {
      const auto v = value();
      if (!v) return std::unexpected(arg + " needs a value");
      *it->second = *v;
    } else if (arg == "--spawn") {
      opt.rerun = RunOptions::Rerun::kSpawn;
    } else if (arg == "--connect") {
      opt.rerun = RunOptions::Rerun::kConnect;
      opt.rerun_url = value().value_or(opt.rerun_url);
    } else if (arg == "--save-rerun-file") {
      opt.rerun = RunOptions::Rerun::kSave;
      opt.rerun_file = value().value_or(opt.rerun_file);
    } else if (arg == "--profile") {
      opt.profile_file = value().value_or("ekf_vio.prof");
    } else if (arg == "--debug") {
      opt.debug = true;
    } else {
      return std::unexpected("unknown option " + arg);
    }
  }

#ifndef EKF_VIO_WITH_RERUN
  if (opt.rerun != RunOptions::Rerun::kOff) {
    return std::unexpected(
        "built without Rerun; rebuild with conan -o with_rerun=True or cmake -DWITH_RERUN=ON");
  }
#endif
#ifndef EKF_VIO_WITH_PROFILER
  if (!opt.profile_file.empty()) {
    return std::unexpected(
        "built without easy_profiler; rebuild with conan -o with_profiler=True or cmake "
        "-DWITH_PROFILER=ON");
  }
#endif
  return opt;
}

}  // namespace ekf_vio
