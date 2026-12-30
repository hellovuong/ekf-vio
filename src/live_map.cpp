// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/live_map.hpp"

#include "ekf_vio/patch_aligner.hpp"
#include "ekf_vio/profiler.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <unordered_set>
#include <utility>

namespace ekf_vio {

bool LiveMap::project(const StereoRig& unit, const Sophus::SE3d& T_wb, const RowMotion& rows,
                      const Eigen::Vector3d& p_w, View& view) const {
  constexpr double kMargin = 12.0;  // px, room for the patch
  constexpr int kIterations = 3;    // the row sets the exposure time, which moves the pixel
  const double cos_max = std::cos(params_.max_theta);
  const Sophus::SE3d T_i_c = unit.T_c0_i.inverse();
  view.px = {0.0, 0.5 * unit.cam0.height()};
  for (int k = 0; k < kIterations; ++k) {
    view.T_w_c = T_wb * rows.at(unit.rowTime(view.px.y())) * T_i_c;
    const Eigen::Vector3d p = view.T_w_c.inverse() * p_w;
    if (p.z() < cos_max * p.norm() || !unit.cam0.project(p, view.px)) return false;
    if (unit.readout == 0.0) break;
  }
  return unit.cam0.inImage(view.px, kMargin);
}

bool LiveMap::match(const CameraModel& first, const CameraModel& cam, const Point& point,
                    const View& view, const Eigen::Vector3d& p_w, const cv::Mat& image,
                    Eigen::Vector2d& px) const {
  const double range = (point.T_w_c.inverse() * p_w).norm();
  Eigen::Matrix2d warp;
  PatchTemplate patch;
  if (!(range > 0.0) ||
      !patchWarp(first, cam, view.T_w_c.inverse() * point.T_w_c, point.patch.px, 1.0 / range,
                 warp) ||
      !makeTemplate(point.patch.image, point.patch.center, warp.inverse(), patch)) {
    return false;
  }
  double best = params_.min_zncc;
  bool found = false;
  const auto attempt = [&](const Eigen::Vector2d& start) {
    Eigen::Vector2d q = start;
    const PatchAlignment fit = alignPatch(patch, image, q);
    if (!fit.converged || fit.zncc <= best || (q - view.px).norm() > params_.search_radius) return;
    best = fit.zncc;
    px = q;
    found = true;
  };
  attempt(view.px);
  if (found) return true;
  // The alignment converges from a few pixels away: start it on rings around the prediction
  constexpr double kStep = 3.0;  // px
  constexpr int kStarts = 8;
  const int rings = static_cast<int>(params_.search_radius / kStep);
  for (int ring = 1; ring <= rings; ++ring) {
    const double r = ring * kStep;
    for (int k = 0; k < kStarts; ++k) {
      const double a = 2.0 * std::numbers::pi * k / kStarts;
      attempt(view.px + (r * Eigen::Vector2d(std::cos(a), std::sin(a))));
    }
  }
  return found;
}

SchmidtMsckf::MapMatches LiveMap::find(const SchmidtMsckf& filter,
                                       const std::vector<cv::Mat>& images, const RowMotion& rows) {
  EASY_FUNCTION(profiler::colors::Blue);
  constexpr int kBreak = 3;  // frames without a match
  SchmidtMsckf::MapMatches out;
  const Sophus::SE3d& T_wb = filter.state().T_wb;
  for (int j = 0; j < filter.numLandmarks(); ++j) {
    const int id = filter.landmarkFeature(j);
    const auto it = points_.find(id);
    if (it == points_.end()) continue;
    Point& point = it->second;
    const Eigen::Vector3d p_w = filter.landmarkPosition(j);
    bool in_view = false;
    bool found = false;
    const bool search = point.wait == 0;
    for (std::size_t u = 0; u < images.size(); ++u) {
      const int unit = static_cast<int>(u);
      View view;
      if (!project(filter.rig(unit), T_wb, rows, p_w, view)) continue;
      in_view = true;
      if (!search) break;
      ++stats_.tried;
      Eigen::Vector2d px;
      if (!match(filter.rig(point.unit).cam0, filter.rig(unit).cam0, point, view, p_w, images[u],
                 px)) {
        continue;
      }
      found = true;
      ++stats_.found;
      stats_.after_break += point.misses >= kBreak ? 1 : 0;
      stats_.other_camera += unit != point.unit ? 1 : 0;
      out.found.push_back({.feature_id = id, .unit = unit, .px = px});
    }
    if (!in_view) continue;
    if (found) {
      point.misses = 0;
      point.wait = 0;
      continue;
    }
    point.wait = search ? std::min(point.misses, params_.max_retry_interval - 1) : point.wait - 1;
    if (++point.misses > params_.max_misses) out.lost.push_back(id);
  }
  return out;
}

void LiveMap::update(const SchmidtMsckf& filter, const std::vector<References>& references) {
  std::unordered_set<int> kept;
  for (int j = 0; j < filter.numLandmarks(); ++j) {
    const int id = filter.landmarkFeature(j);
    kept.insert(id);
    if (points_.contains(id)) continue;
    for (std::size_t u = 0; u < references.size(); ++u) {
      const auto it = references[u].find(id);
      if (it == references[u].end()) continue;
      const int unit = static_cast<int>(u);
      points_.emplace(id, Point{.patch = it->second,
                                .unit = unit,
                                .T_w_c = filter.state().T_wb * filter.rig(unit).T_c0_i.inverse() *
                                         it->second.T_cur_ref});
    }
  }
  std::erase_if(points_, [&](const auto& p) { return !kept.contains(p.first); });
}

}  // namespace ekf_vio
