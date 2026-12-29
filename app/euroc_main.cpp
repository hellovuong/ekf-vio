// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

// Runs the Schmidt-MSCKF VIO on a sequence in EuRoC layout; the options are in run_options.hpp.

#include "ekf_vio/config.hpp"
#include "ekf_vio/euroc_reader.hpp"
#include "ekf_vio/logging.hpp"
#include "ekf_vio/profiler.hpp"

#include "euroc_runner.hpp"
#include "run_options.hpp"
#include "thread_name.hpp"

#include <cstddef>
#include <exception>

using namespace ekf_vio;

namespace {

// Captures the profiling blocks of a scope to a file.  Does nothing without a file name, or in a
// build without easy_profiler (parseOptions rejects --profile there).
class ProfilerCapture {
 public:
  explicit ProfilerCapture([[maybe_unused]] const std::string& file) {
#ifdef EKF_VIO_WITH_PROFILER
    file_ = file;
    if (!file_.empty()) EASY_PROFILER_ENABLE;
#endif  // EKF_VIO_WITH_PROFILER
  }
  ~ProfilerCapture() {
#ifdef EKF_VIO_WITH_PROFILER
    if (file_.empty()) return;
    const auto blocks = profiler::dumpBlocksToFile(file_.c_str());
    if (blocks > 0) {
      get_logger()->info("Profile saved to {} ({} blocks)", file_, blocks);
    } else {
      get_logger()->error("Cannot write the profile to {}", file_);
    }
#endif  // EKF_VIO_WITH_PROFILER
  }
  ProfilerCapture(const ProfilerCapture&) = delete;
  ProfilerCapture& operator=(const ProfilerCapture&) = delete;
  ProfilerCapture(ProfilerCapture&&) = delete;
  ProfilerCapture& operator=(ProfilerCapture&&) = delete;

#ifdef EKF_VIO_WITH_PROFILER
 private:
  std::string file_;
#endif  // EKF_VIO_WITH_PROFILER
};

}  // namespace

int main(int argc, char** argv) {
  setThreadName("vio_main");
  EASY_THREAD_SCOPE("vio_main");
  const auto log = get_logger();

  const auto options = parseOptions({argv, static_cast<std::size_t>(argc)});
  if (!options) {
    log->error("{}\n{}", options.error(), kUsage);
    return 1;
  }
  if (options->debug) log->set_level(spdlog::level::debug);

  try {
    const Config config = loadConfig(options->config);
    log->info("Loaded config from: {}", options->config);
    EurocReader reader(options->sequence, config.camera.cameraNumbers(), config.auxiliary_imus);
    if (const auto loaded = reader.load(); !loaded) {
      log->error("Failed to load the sequence {}: {}", options->sequence, loaded.error());
      return 1;
    }
    const ProfilerCapture capture(options->profile_file);
    return EurocRunner(*options, config, reader).run() ? 0 : 1;
  } catch (const std::exception& e) {
    log->error("{}", e.what());
    return 1;
  }
}
