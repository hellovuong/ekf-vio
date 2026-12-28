// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <memory>

namespace ekf_vio {

// The shared "ekf_vio" logger
inline std::shared_ptr<spdlog::logger> get_logger() {
  static const std::shared_ptr<spdlog::logger> logger = [] {
    auto out = spdlog::stdout_color_mt("ekf_vio");
    out->set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    return out;
  }();
  return logger;
}

}  // namespace ekf_vio
