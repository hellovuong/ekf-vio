// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <pthread.h>

namespace ekf_vio {

// Name the calling thread (shown by vio_observer.py, top -H, debuggers).
// macOS only supports naming the current thread and takes no thread handle.
inline void setThreadName(const char* name) {
#ifdef __APPLE__
  pthread_setname_np(name);
#else
  pthread_setname_np(pthread_self(), name);
#endif
}

}  // namespace ekf_vio
