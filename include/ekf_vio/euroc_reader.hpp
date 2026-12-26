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
//    <sequence_path>/mav0/cam0/data.csv   + data/*.png
//    <sequence_path>/mav0/cam1/data.csv   + data/*.png
//    <sequence_path>/mav0/imu0/data.csv
//    <sequence_path>/mav0/imu0/temperature.csv  (optional: timestamp [ns], temperature [°C];
//                                                interpolated onto the IMU samples)
//    <sequence_path>/mav0/state_groundtruth_estimate0/data.csv  (optional)
// ============================================================================

struct StereoImages {
  double timestamp;  // seconds
  cv::Mat left;
  cv::Mat right;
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
  // Path of a sequence, e.g. ".../MH_01_easy", or of its mav0 directory
  explicit EurocReader(const std::string& sequence_path);

  // Load all CSV files (ground truth and temperature are optional), or say what is missing.
  // Images are read later, one pair at a time.
  [[nodiscard]] std::expected<void, std::string> load();

  [[nodiscard]] std::size_t numImu() const { return imu_data_.size(); }
  [[nodiscard]] std::size_t numStereo() const { return stereo_.size(); }

  // Read the images of a stereo frame from disk; an image that cannot be read is empty
  [[nodiscard]] StereoImages loadStereo(std::size_t index) const;

  // Empty if not available
  [[nodiscard]] const std::vector<GroundTruth>& groundTruth() const { return ground_truth_; }

  // The ground truth closest to time t, if one lies within max_dt [s]
  [[nodiscard]] std::optional<GroundTruth> closestGroundTruth(double t, double max_dt) const;

  // Call back for every IMU sample and stereo frame, in time order
  using ImuCallback = std::function<void(const ImuData&)>;
  using StereoCallback = std::function<void(const StereoImages&)>;
  void replay(const ImuCallback& on_imu, const StereoCallback& on_stereo) const;

 private:
  using CameraEntries = std::vector<std::pair<double, std::string>>;  // timestamp, image path
  struct StereoEntry {
    double timestamp;  // of the left image
    std::string left;
    std::string right;
  };
  // An IMU sample or a stereo frame, by its index in the respective array
  struct Event {
    enum class Type : std::uint8_t { kImu, kStereo };
    Type type;
    std::size_t index;
  };

  void loadImu();
  void loadTemperature();
  [[nodiscard]] CameraEntries loadCamera(const std::string& name) const;
  void pairCameras(const CameraEntries& cam0, const CameraEntries& cam1);
  void loadGroundTruth();
  void buildTimeline();

  std::string base_path_;  // .../MH_01_easy/mav0
  std::vector<ImuData> imu_data_;
  std::vector<StereoEntry> stereo_;
  std::vector<GroundTruth> ground_truth_;
  std::vector<Event> events_;  // in time order
};

}  // namespace ekf_vio
