// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/dynamic_start.hpp"
#include "ekf_vio/schmidt_msckf.hpp"

#include <fstream>
#include <string>

namespace ekf_vio {

// Analysis files of a run (--log-dir):
//   state.csv       filter state, IMU covariance and calibration per frame
//   tracks.csv      one line per processed feature track
//   fej.csv         cost of the first estimates per update (docs/ekf_vio_math.md §10.7)
//   fej_clones.csv  gap between estimate and first estimate per clone
class AnalysisLog {
 public:
  // Creates the directory and writes the headers, whose columns depend on the calibration states
  // of `est`.  Throws std::runtime_error if the files cannot be written.
  AnalysisLog(const std::string& dir, const SchmidtMsckf& est);
  // One frame, after the update at time t
  void write(double t, const SchmidtMsckf& est);

 private:
  void writeState(double t, const SchmidtMsckf& est);
  void writeTracks(double t, const SchmidtMsckf& est);
  void writeFej(double t, const SchmidtMsckf& est);

  std::ofstream state_;
  std::ofstream tracks_;
  std::ofstream fej_;
  std::ofstream fej_clones_;
};

// Every attempt of the start in motion (--init-eval), for scripts/evaluate_init.py
class StartEvaluationLog {
 public:
  explicit StartEvaluationLog(const std::string& path);
  void write(const DynamicStart::Attempt& attempt, double solve_ms);

 private:
  std::ofstream out_;
};

// Calibration estimate with its standard deviations, for comparing sequences and as a start
// for a later run.  Rotations as rotation vectors of the full rotation (not of the offset).
void writeCalibration(const std::string& path, const SchmidtMsckf& est);

}  // namespace ekf_vio
