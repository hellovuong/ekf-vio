// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/euroc_reader.hpp"

#include "ekf_vio/logging.hpp"
#include "ekf_vio/profiler.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <utility>

namespace ekf_vio {

namespace fs = std::filesystem;

namespace {

// One line of a CSV file: a timestamp [ns] and what follows it
struct CsvRow {
  double timestamp = 0.0;  // seconds
  std::vector<std::string> fields;

  [[nodiscard]] double number(std::size_t i) const { return std::stod(fields[i]); }
  [[nodiscard]] Eigen::Vector3d vector(std::size_t first) const {
    return {number(first), number(first + 1), number(first + 2)};
  }
};

std::string trim(const std::string& s) {
  constexpr const char* kSpace = " \t\r\n";
  const auto start = s.find_first_not_of(kSpace);
  return start == std::string::npos ? "" : s.substr(start, s.find_last_not_of(kSpace) - start + 1);
}

// Rows with at least `min_fields` after the timestamp; none if the file cannot be read.  Empty
// lines and comments (#) are skipped.
std::vector<CsvRow> readCsv(const std::string& path, std::size_t min_fields) {
  std::vector<CsvRow> rows;
  std::ifstream file(path);
  std::string line;
  while (std::getline(file, line)) {
    line = trim(line);
    if (line.empty() || line.starts_with('#')) continue;
    CsvRow row;
    std::size_t end = line.find(',');
    const std::string stamp = line.substr(0, end);
    while (end != std::string::npos) {
      const std::size_t start = end + 1;
      end = line.find(',', start);
      row.fields.push_back(trim(line.substr(start, end - start)));
    }
    if (row.fields.size() < min_fields) continue;
    row.timestamp = static_cast<double>(std::stoll(stamp)) * 1e-9;
    rows.push_back(std::move(row));
  }
  return rows;
}

}  // namespace

EurocReader::EurocReader(const std::string& sequence_path, std::vector<int> cameras,
                         std::vector<int> auxiliary_imus)
    : cameras_(std::move(cameras)), auxiliary_imus_(std::move(auxiliary_imus)) {
  const fs::path p(sequence_path);
  base_path_ = (fs::exists(p / "mav0") ? p / "mav0" : p).string();
}

std::expected<void, std::string> EurocReader::load() {
  imu_data_ = loadImu("imu0");
  if (imu_data_.empty()) return std::unexpected("no IMU data in " + base_path_);
  loadTemperature();
  for (const int i : auxiliary_imus_) {
    const std::string name = "imu" + std::to_string(i);
    auxiliary_data_.push_back(loadImu(name));
    if (auxiliary_data_.back().empty()) return std::unexpected("no readings of " + name);
    get_logger()->info("Auxiliary IMU {}: {} readings", name, auxiliary_data_.back().size());
  }

  std::vector<CameraEntries> cameras;
  for (const int i : cameras_) {
    const std::string name = "cam" + std::to_string(i);
    cameras.push_back(loadCamera(name));
    if (cameras.back().empty()) return std::unexpected("no images listed for " + name);
  }
  if (cameras.empty()) return std::unexpected("no camera to read");
  matchCameras(cameras);
  if (frames_.empty()) return std::unexpected("no images of all cameras with the same timestamp");

  loadGroundTruth();
  buildTimeline();
  get_logger()->info("Loaded: {} IMU, {} frames of {} cameras, {} GT, {} total events",
                     imu_data_.size(), frames_.size(), cameras_.size(), ground_truth_.size(),
                     events_.size());
  return {};
}

std::vector<ImuData> EurocReader::loadImu(const std::string& name) const {
  std::vector<ImuData> readings;
  for (const CsvRow& row : readCsv(base_path_ + "/" + name + "/data.csv", 6)) {
    ImuData d;
    d.timestamp = row.timestamp;
    d.gyro = row.vector(0);
    d.accel = row.vector(3);
    readings.push_back(d);
  }
  return readings;
}

// Optional IMU temperature (TUM-VI raw bags carry it, ~5 Hz).  Linear interpolation onto the
// IMU samples, held constant past either end.  Without the file the readings keep NaN.
void EurocReader::loadTemperature() {
  std::vector<std::pair<double, double>> temps;
  for (const CsvRow& row : readCsv(base_path_ + "/imu0/temperature.csv", 1))
    temps.emplace_back(row.timestamp, row.number(0));
  if (temps.empty()) return;
  std::ranges::sort(temps);
  std::size_t j = 0;
  for (ImuData& d : imu_data_) {
    while (j + 1 < temps.size() && temps[j + 1].first <= d.timestamp)
      ++j;
    if (d.timestamp <= temps.front().first) {
      d.temperature = temps.front().second;
    } else if (j + 1 >= temps.size()) {
      d.temperature = temps.back().second;
    } else {
      const auto& [t0, T0] = temps[j];
      const auto& [t1, T1] = temps[j + 1];
      d.temperature = T0 + ((d.timestamp - t0) / (t1 - t0) * (T1 - T0));
    }
  }
  get_logger()->info("IMU temperature: {} samples, {:.2f} to {:.2f} °C", temps.size(),
                     imu_data_.front().temperature, imu_data_.back().temperature);
}

EurocReader::CameraEntries EurocReader::loadCamera(const std::string& name) const {
  const std::string dir = base_path_ + "/" + name;
  CameraEntries entries;
  for (const CsvRow& row : readCsv(dir + "/data.csv", 1))
    entries.emplace_back(row.timestamp, dir + "/data/" + row.fields[0]);
  return entries;
}

// Match the images by timestamp, not by row: rows shift when one stream is truncated or has a
// dropped frame.  A frame needs an image of every camera.
void EurocReader::matchCameras(const std::vector<CameraEntries>& cameras) {
  constexpr double kSyncTolerance = 1e-4;  // s
  std::vector<std::size_t> next(cameras.size(), 0);
  for (const auto& [t, path] : cameras.front()) {
    FrameEntry frame{.timestamp = t, .paths = {path}};
    for (std::size_t c = 1; c < cameras.size(); ++c) {
      const CameraEntries& entries = cameras[c];
      std::size_t& i = next[c];
      while (i < entries.size() && entries[i].first < t - kSyncTolerance)
        ++i;
      if (i < entries.size() && std::abs(entries[i].first - t) <= kSyncTolerance)
        frame.paths.push_back(entries[i].second);
    }
    if (frame.paths.size() == cameras.size()) frames_.push_back(std::move(frame));
  }
  if (frames_.size() < cameras.front().size()) {
    get_logger()->warn("Dropped {} cam{} frames without an image of every other camera",
                       cameras.front().size() - frames_.size(), cameras_.front());
  }
}

// Columns: timestamp, p (x, y, z), q (w, x, y, z), v, gyro bias, accelerometer bias
void EurocReader::loadGroundTruth() {
  for (const CsvRow& row : readCsv(base_path_ + "/state_groundtruth_estimate0/data.csv", 16)) {
    GroundTruth gt;
    gt.timestamp = row.timestamp;
    gt.p = row.vector(0);
    gt.q = Eigen::Quaterniond(row.number(3), row.number(4), row.number(5), row.number(6));
    gt.v = row.vector(7);
    gt.b_g = row.vector(10);
    gt.b_a = row.vector(13);
    ground_truth_.push_back(gt);
  }
}

void EurocReader::buildTimeline() {
  events_.reserve(imu_data_.size() + frames_.size());
  for (std::size_t i = 0; i < imu_data_.size(); ++i)
    events_.push_back({.type = Event::Type::kImu, .index = i});
  for (std::size_t i = 0; i < frames_.size(); ++i)
    events_.push_back({.type = Event::Type::kFrame, .index = i});
  for (std::size_t k = 0; k < auxiliary_data_.size(); ++k) {
    for (std::size_t i = 0; i < auxiliary_data_[k].size(); ++i)
      events_.push_back({.type = Event::Type::kAuxiliary, .index = i, .imu = k});
  }
  std::ranges::sort(events_, {}, [this](const Event& e) {
    switch (e.type) {
      case Event::Type::kImu:
        return imu_data_[e.index].timestamp;
      case Event::Type::kFrame:
        return frames_[e.index].timestamp;
      case Event::Type::kAuxiliary:
        return auxiliary_data_[e.imu][e.index].timestamp;
    }
    std::unreachable();
  });
}

CameraFrame EurocReader::loadFrame(std::size_t index) const {
  EASY_FUNCTION(profiler::colors::Grey);
  const FrameEntry& entry = frames_.at(index);
  const auto read = [](const std::string& path) {
    cv::Mat image = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (image.empty()) get_logger()->warn("Failed to load image: {}", path);
    return image;
  };
  CameraFrame frame{.timestamp = entry.timestamp, .images = {}};
  for (const auto& path : entry.paths)
    frame.images.push_back(read(path));
  return frame;
}

std::optional<GroundTruth> EurocReader::closestGroundTruth(double t, double max_dt) const {
  if (ground_truth_.empty()) return std::nullopt;
  auto it = std::ranges::lower_bound(ground_truth_, t, {}, &GroundTruth::timestamp);
  if (it == ground_truth_.end() ||
      (it != ground_truth_.begin() &&
       std::abs(it->timestamp - t) >= std::abs(std::prev(it)->timestamp - t))) {
    --it;
  }
  if (std::abs(it->timestamp - t) > max_dt) return std::nullopt;
  return *it;
}

void EurocReader::replay(const ImuCallback& on_imu, const FrameCallback& on_frame,
                         const AuxiliaryCallback& on_auxiliary) const {
  for (const auto& [type, index, imu] : events_) {
    switch (type) {
      case Event::Type::kImu:
        on_imu(imu_data_[index]);
        break;
      case Event::Type::kFrame:
        on_frame(loadFrame(index));
        break;
      case Event::Type::kAuxiliary:
        if (on_auxiliary) on_auxiliary(imu, auxiliary_data_[imu][index]);
        break;
    }
  }
}

}  // namespace ekf_vio
