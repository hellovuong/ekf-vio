// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// ===========================================================================
//  Profiling blocks (easy_profiler, https://github.com/yse/easy_profiler).
//
//    EASY_FUNCTION(profiler::colors::Blue);   // the whole function
//    EASY_BLOCK("QR compression");            // until the end of the scope
//    EASY_END_BLOCK;                          // or until here
//
//  A block costs one flag test until the capture is started (euroc_runner --profile file.prof).
//  Built with WITH_PROFILER=OFF the macros are empty and the library is not needed.
//  Colours: Blue front end, Green filter, Amber IMU, Purple initialisation, Grey input/output.
// ===========================================================================
#ifdef EKF_VIO_WITH_PROFILER
#include <easy/profiler.h>
#else
// NOLINTBEGIN(cppcoreguidelines-macro-usage)
#define EASY_BLOCK(...)
#define EASY_FUNCTION(...)
#define EASY_END_BLOCK
#define EASY_THREAD_SCOPE(...)
// NOLINTEND(cppcoreguidelines-macro-usage)
#endif  // EKF_VIO_WITH_PROFILER
