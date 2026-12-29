// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "ekf_vio/types.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ekf_vio {

// ============================================================================
//  EurocReader — reads EuRoC MAV dataset directly from disk
//
//  Expected directory layout:
//    <sequence_path>/mav0/cam<N>/data.csv + data/*.png   for each camera asked for
//    <sequence_path>/mav0/imu0/data.csv
//    <sequence_path>/mav0/imu0/temperature.csv  (optional: timestamp [ns], temperature [°C];
//                                                interpolated onto the IMU samples)
//    <sequence_path>/mav0/imu<N>/data.csv                for each auxiliary IMU asked for
//    <sequence_path>/mav0/state_groundtruth_estimate0/data.csv  (optional)
// ============================================================================

// The images that all cameras took at the same time
struct CameraFrame {
  double timestamp;             // seconds
  std::vector<cv::Mat> images;  // in the order of the cameras given to the reader
};

struct GroundTruth {
  double timestamp;      // seconds
  Eigen::Vector3d p;     // position
  Eigen::Quaterniond q;  // orientation (w, x, y, z)
  Eigen::Vector3d v;     // velocity
  Eigen::Vector3d b_g;   // gyro bias
  Eigen::Vector3d b_a;   // accel bias
};

class EurocReader {
 public:
  // Path of a sequence, e.g. ".../MH_01_easy", or of its mav0 directory, and the numbers N of the
  // cameras (at least one) and of the auxiliary IMUs to read
  explicit EurocReader(const std::string& sequence_path, std::vector<int> cameras = {0, 1},
                       std::vector<int> auxiliary_imus = {});

  // Load all CSV files (ground truth and temperature are optional), or say what is missing.
  // Images are read later, one frame at a time.
  [[nodiscard]] std::expected<void, std::string> load();

  [[nodiscard]] std::size_t numImu() const { return imu_data_.size(); }
  [[nodiscard]] std::size_t numFrames() const { return frames_.size(); }

  // Read the images of a frame from disk; an image that cannot be read is empty
  [[nodiscard]] CameraFrame loadFrame(std::size_t index) const;

  // Empty if not available
  [[nodiscard]] const std::vector<GroundTruth>& groundTruth() const { return ground_truth_; }

  // The ground truth closest to time t, if one lies within max_dt [s]
  [[nodiscard]] std::optional<GroundTruth> closestGroundTruth(double t, double max_dt) const;

  // Call back for every IMU sample and frame, in the order of their stamps
  using ImuCallback = std::function<void(const ImuData&)>;
  using FrameCallback = std::function<void(const CameraFrame&)>;
  // With the position of the IMU in the list given to the reader
  using AuxiliaryCallback = std::function<void(std::size_t, const ImuData&)>;
  void replay(const ImuCallback& on_imu, const FrameCallback& on_frame,
              const AuxiliaryCallback& on_auxiliary = {}) const;

 private:
  using CameraEntries = std::vector<std::pair<double, std::string>>;  // timestamp, image path
  struct FrameEntry {
    double timestamp;                // of the first camera
    std::vector<std::string> paths;  // one per camera
  };
  // An IMU sample or a frame, by its index in the respective array
  struct Event {
    enum class Type : std::uint8_t { kImu, kFrame, kAuxiliary };
    Type type;
    std::size_t index;
    std::size_t imu = 0;  // which auxiliary IMU
  };

  [[nodiscard]] std::vector<ImuData> loadImu(const std::string& name) const;
  void loadTemperature();
  [[nodiscard]] CameraEntries loadCamera(const std::string& name) const;
  void matchCameras(const std::vector<CameraEntries>& cameras);
  void loadGroundTruth();
  void buildTimeline();

  std::string base_path_;  // .../MH_01_easy/mav0
  std::vector<int> cameras_;
  std::vector<int> auxiliary_imus_;
  std::vector<ImuData> imu_data_;
  std::vector<std::vector<ImuData>> auxiliary_data_;  // per auxiliary IMU
  std::vector<FrameEntry> frames_;
  std::vector<GroundTruth> ground_truth_;
  std::vector<Event> events_;  // in time order
};

}  // namespace ekf_vio
