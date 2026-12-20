// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/euroc_reader.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <ekf_vio/logging.hpp>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace ekf_vio {

namespace fs = std::filesystem;

namespace {

// Nanosecond integer timestamp → seconds (double)
double ns_to_sec(int64_t ns) {
  return static_cast<double>(ns) * 1e-9;
}

// Trim leading/trailing whitespace
std::string trim(const std::string& s) {
  auto start = s.find_first_not_of(" \t\r\n");
  auto end = s.find_last_not_of(" \t\r\n");
  return (start == std::string::npos) ? "" : s.substr(start, end - start + 1);
}

}  // namespace

// ---------------------------------------------------------------------------
EurocReader::EurocReader(const std::string& sequence_path) {
  // Accept either "<seq>" or "<seq>/mav0"
  const fs::path p(sequence_path);
  if (fs::exists(p / "mav0")) {
    base_path_ = (p / "mav0").string();
  } else {
    base_path_ = p.string();
  }
}

// ---------------------------------------------------------------------------
bool EurocReader::load() {
  if (!loadImu()) {
    get_logger()->warn("Failed to load IMU data");
    return false;
  }
  loadTemperature();

  if (!loadCameraTimestamps(base_path_ + "/cam0", cam0_entries_)) {
    get_logger()->warn("Failed to load cam0 data");
    return false;
  }

  if (!loadCameraTimestamps(base_path_ + "/cam1", cam1_entries_)) {
    get_logger()->warn("Failed to load cam1 data");
    return false;
  }

  // Pair cam0/cam1 by timestamp (not by CSV row index).  Index pairing silently
  // mis-registers stereo when one stream is truncated or has a dropped frame,
  // and crashes when cam1 is shorter than cam0.
  constexpr double kStereoSyncTolSec = 1e-4;  // 0.1 ms
  std::vector<std::pair<double, std::string>> synced0;
  std::vector<std::pair<double, std::string>> synced1;
  synced0.reserve(cam0_entries_.size());
  synced1.reserve(cam0_entries_.size());
  stereo_timestamps_.clear();
  stereo_timestamps_.reserve(cam0_entries_.size());

  size_t j = 0;
  size_t n_unmatched = 0;
  for (const auto& [t0, path0] : cam0_entries_) {
    while (j < cam1_entries_.size() && cam1_entries_[j].first < t0 - kStereoSyncTolSec)
      ++j;
    if (j < cam1_entries_.size() && std::abs(cam1_entries_[j].first - t0) <= kStereoSyncTolSec) {
      synced0.emplace_back(t0, path0);
      synced1.push_back(cam1_entries_[j]);
      stereo_timestamps_.push_back(t0);
      ++j;
    } else {
      ++n_unmatched;
    }
  }

  if (synced0.empty()) {
    get_logger()->warn("No temporally matched cam0/cam1 stereo pairs (tol={:.1e}s)",
                       kStereoSyncTolSec);
    return false;
  }
  if (n_unmatched > 0) {
    get_logger()->warn("Dropped {} cam0 frames with no matching cam1 timestamp", n_unmatched);
  }

  cam0_entries_ = std::move(synced0);
  cam1_entries_ = std::move(synced1);

  // Ground truth is optional
  loadGroundTruth();

  buildTimeline();

  get_logger()->info("Loaded: {} IMU, {} stereo, {} GT, {} total events", imu_data_.size(),
                     stereo_timestamps_.size(), ground_truth_.size(), events_.size());
  return true;
}

// ---------------------------------------------------------------------------
bool EurocReader::loadImu() {
  const std::string path = base_path_ + "/imu0/data.csv";
  std::ifstream ifs(path);
  if (!ifs.is_open()) return false;

  std::string line;
  while (std::getline(ifs, line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;

    std::istringstream ss(line);
    std::string token;
    std::vector<std::string> tokens;
    while (std::getline(ss, token, ','))
      tokens.push_back(trim(token));

    if (tokens.size() < 7) continue;

    ImuData d;
    d.timestamp = ns_to_sec(std::stoll(tokens[0]));
    d.gyro = {std::stod(tokens[1]), std::stod(tokens[2]), std::stod(tokens[3])};
    d.accel = {std::stod(tokens[4]), std::stod(tokens[5]), std::stod(tokens[6])};
    imu_data_.push_back(d);
  }

  return !imu_data_.empty();
}

// ---------------------------------------------------------------------------
// Optional IMU temperature (TUM-VI raw bags carry it, ~5 Hz).  Linear interpolation onto the
// IMU samples, held constant past either end.  Without the file the readings keep NaN.
void EurocReader::loadTemperature() {
  std::ifstream ifs(base_path_ + "/imu0/temperature.csv");
  if (!ifs.is_open()) return;
  std::vector<std::pair<double, double>> temps;
  std::string line;
  while (std::getline(ifs, line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    const auto comma = line.find(',');
    if (comma == std::string::npos) continue;
    temps.emplace_back(ns_to_sec(std::stoll(line.substr(0, comma))),
                       std::stod(line.substr(comma + 1)));
  }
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

// ---------------------------------------------------------------------------
bool EurocReader::loadCameraTimestamps(const std::string& cam_dir,
                                       std::vector<std::pair<double, std::string>>& out) {
  const std::string csv_path = cam_dir + "/data.csv";
  std::ifstream ifs(csv_path);
  if (!ifs.is_open()) return false;

  std::string line;
  while (std::getline(ifs, line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;

    std::istringstream ss(line);
    std::string ts_str;
    std::string filename;
    if (!std::getline(ss, ts_str, ',')) continue;
    if (!std::getline(ss, filename, ',')) continue;

    ts_str = trim(ts_str);
    filename = trim(filename);

    const double t = ns_to_sec(std::stoll(ts_str));
    std::string img_path = cam_dir + "/data/";
    img_path += filename;
    out.emplace_back(t, img_path);
  }

  return !out.empty();
}

// ---------------------------------------------------------------------------
bool EurocReader::loadGroundTruth() {
  const std::string path = base_path_ + "/state_groundtruth_estimate0/data.csv";
  std::ifstream ifs(path);
  if (!ifs.is_open()) return false;  // optional — not an error

  std::string line;
  while (std::getline(ifs, line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;

    std::istringstream ss(line);
    std::string token;
    std::vector<std::string> tokens;
    while (std::getline(ss, token, ','))
      tokens.push_back(trim(token));

    // EuRoC GT format:
    //   timestamp, p_x, p_y, p_z, q_w, q_x, q_y, q_z,
    //   v_x, v_y, v_z, bw_x, bw_y, bw_z, ba_x, ba_y, ba_z
    if (tokens.size() < 17) continue;

    GroundTruth gt;
    gt.timestamp = ns_to_sec(std::stoll(tokens[0]));
    gt.p = {std::stod(tokens[1]), std::stod(tokens[2]), std::stod(tokens[3])};
    gt.q = Eigen::Quaterniond(std::stod(tokens[4]),   // w
                              std::stod(tokens[5]),   // x
                              std::stod(tokens[6]),   // y
                              std::stod(tokens[7]));  // z
    gt.v = {std::stod(tokens[8]), std::stod(tokens[9]), std::stod(tokens[10])};
    gt.b_g = {std::stod(tokens[11]), std::stod(tokens[12]), std::stod(tokens[13])};
    gt.b_a = {std::stod(tokens[14]), std::stod(tokens[15]), std::stod(tokens[16])};
    ground_truth_.push_back(gt);
  }

  return !ground_truth_.empty();
}

// ---------------------------------------------------------------------------
void EurocReader::buildTimeline() {
  events_.clear();
  events_.reserve(imu_data_.size() + stereo_timestamps_.size());

  for (size_t i = 0; i < imu_data_.size(); ++i)
    events_.push_back({.type = DataEvent::IMU, .index = i});

  for (size_t i = 0; i < stereo_timestamps_.size(); ++i)
    events_.push_back({.type = DataEvent::STEREO, .index = i});

  // Sort by timestamp
  std::ranges::sort(events_, [this](const DataEvent& a, const DataEvent& b) {
    const double ta =
        (a.type == DataEvent::IMU) ? imu_data_[a.index].timestamp : stereo_timestamps_[a.index];
    const double tb =
        (b.type == DataEvent::IMU) ? imu_data_[b.index].timestamp : stereo_timestamps_[b.index];
    return ta < tb;
  });
}

// ---------------------------------------------------------------------------
StereoImages EurocReader::loadStereo(size_t stereo_index) const {
  StereoImages si;
  si.timestamp = stereo_timestamps_.at(stereo_index);

  // Entries are equal-length and timestamp-matched after load().
  si.left = cv::imread(cam0_entries_.at(stereo_index).second, cv::IMREAD_GRAYSCALE);
  si.right = cv::imread(cam1_entries_.at(stereo_index).second, cv::IMREAD_GRAYSCALE);

  if (si.left.empty())
    get_logger()->warn("Failed to load left image: {}", cam0_entries_.at(stereo_index).second);
  if (si.right.empty())
    get_logger()->warn("Failed to load right image: {}", cam1_entries_.at(stereo_index).second);

  return si;
}

// ---------------------------------------------------------------------------
bool EurocReader::closestGroundTruth(double t, GroundTruth& out, double max_dt) const {
  if (ground_truth_.empty()) return false;

  // Binary search for closest timestamp
  auto it = std::ranges::lower_bound(
      ground_truth_,           // 1. The range of objects
      t,                       // 2. The value to search for (double)
      std::ranges::less{},     // 3. How to compare ( < )
      &GroundTruth::timestamp  // 4. PROJECTION: Extract this for comparison
  );

  if (it == ground_truth_.end()) {
    out = ground_truth_.back();
  } else if (it == ground_truth_.begin()) {
    out = ground_truth_.front();
  } else {
    auto prev = std::prev(it);
    out = (std::abs(it->timestamp - t) < std::abs(prev->timestamp - t)) ? *it : *prev;
  }

  // Reject associations that are too far in time (e.g. EuRoC GT often starts
  // ~1–2 s after the cameras).  Callers that need a hard sync — especially
  // state initialisation — must not silently adopt a future/past pose.
  if (max_dt >= 0.0 && std::abs(out.timestamp - t) > max_dt) return false;
  return true;
}

// ---------------------------------------------------------------------------
void EurocReader::replay(const ImuCallback& on_imu, const StereoCallback& on_stereo) const {
  for (const auto& ev : events_) {
    if (ev.type == DataEvent::IMU) {
      on_imu(imu_data_[ev.index]);
    } else {
      on_stereo(loadStereo(ev.index));
    }
  }
}

}  // namespace ekf_vio
