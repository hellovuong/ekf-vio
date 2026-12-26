// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "rerun_logger.hpp"

#include "ekf_vio/logging.hpp"
#include "ekf_vio/profiler.hpp"

#include "thread_name.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <format>
#include <numbers>
#include <string_view>
#include <utility>

namespace ekf_vio {

namespace {

constexpr std::size_t kMaxQueueSize = 8;
constexpr std::size_t kTrailLength = 15;
constexpr int kOldTrack = 30;  // age [frames] drawn in the final trail colour
constexpr double kRadToDeg = 180.0 / std::numbers::pi;
constexpr std::array<const char*, 3> kAxes{"x", "y", "z"};

rerun::Color estimateColor() {
  return {230, 70, 70};
}
rerun::Color truthColor() {
  return {70, 200, 90};
}
rerun::Color boundColor() {
  return {140, 140, 140};
}

using PointOutcome = StereoTracker::PointOutcome;
using TrackOutcome = SchmidtMsckf::TrackOutcome;
using LandmarkOutcome = SchmidtMsckf::LandmarkOutcome;

struct Style {
  const char* label;
  const char* color_name;
  rerun::Color color;
};

Style styleOf(PointOutcome o) {
  switch (o) {
    case PointOutcome::kTracked:
      return {.label = "tracked", .color_name = "green", .color = {70, 200, 90}};
    case PointOutcome::kNew:
      return {.label = "new", .color_name = "blue", .color = {70, 140, 255}};
    case PointOutcome::kLkLost:
      return {.label = "optical flow lost", .color_name = "red", .color = {230, 70, 70}};
    case PointOutcome::kRansacOutlier:
      return {.label = "RANSAC outlier", .color_name = "magenta", .color = {230, 70, 220}};
    case PointOutcome::kStereoFailed:
      return {.label = "no stereo match", .color_name = "orange", .color = {255, 150, 40}};
    case PointOutcome::kDisparityFailed:
      return {.label = "disparity out of range", .color_name = "yellow", .color = {255, 220, 60}};
    case PointOutcome::kDepthFailed:
      return {.label = "depth out of range", .color_name = "brown", .color = {170, 120, 60}};
  }
  return {.label = "?", .color_name = "white", .color = {255, 255, 255}};
}

Style styleOf(TrackOutcome o) {
  switch (o) {
    case TrackOutcome::kAccepted:
      return {.label = "accepted", .color_name = "green", .color = {70, 200, 90}};
    case TrackOutcome::kTooShort:
      return {.label = "too short", .color_name = "gray", .color = {140, 140, 140}};
    case TrackOutcome::kTriangulationFailed:
      return {.label = "triangulation failed", .color_name = "orange", .color = {255, 150, 40}};
    case TrackOutcome::kBehindCamera:
      return {.label = "behind camera", .color_name = "magenta", .color = {230, 70, 220}};
    case TrackOutcome::kGateRejected:
      return {.label = "chi2 rejected", .color_name = "red", .color = {230, 70, 70}};
  }
  return {.label = "?", .color_name = "white", .color = {255, 255, 255}};
}

Style styleOf(LandmarkOutcome o) {
  switch (o) {
    case LandmarkOutcome::kAccepted:
      return {.label = "landmark accepted", .color_name = "cyan", .color = {60, 220, 230}};
    case LandmarkOutcome::kBehindCamera:
      return {.label = "landmark behind camera", .color_name = "magenta", .color = {230, 70, 220}};
    case LandmarkOutcome::kGateRejected:
      return {.label = "landmark chi2 rejected", .color_name = "red", .color = {230, 70, 70}};
  }
  return {.label = "?", .color_name = "white", .color = {255, 255, 255}};
}

rerun::Position3D toPosition3D(const Eigen::Vector3d& p) {
  const Eigen::Vector3f f = p.cast<float>();
  return {f.x(), f.y(), f.z()};
}

rerun::Position2D toPosition2D(const cv::Point2f& p) {
  return {p.x, p.y};
}

rerun::Transform3D toTransform(const Sophus::SE3d& T) {
  const Eigen::Vector3f t = T.translation().cast<float>();
  const Eigen::Matrix3f R = T.rotationMatrix().cast<float>();  // column-major, as in Rerun
  return rerun::Transform3D::from_translation_mat3x3(rerun::Vec3D(t.data()),
                                                     rerun::Mat3x3(R.data()));
}

// New tracks blue, old ones yellow
rerun::Color ageColor(int age) {
  const float s = std::min(1.0F, static_cast<float>(age) / static_cast<float>(kOldTrack));
  const auto mix = [s](float a, float b) { return static_cast<std::uint8_t>(a + (s * (b - a))); };
  return {mix(70.F, 255.F), mix(140.F, 220.F), mix(255.F, 40.F)};
}

// PNG, because the project's OpenCV is built without a JPEG encoder.  Level 1
// is the fastest setting; higher ones save little on camera images.
void logImage(const rerun::RecordingStream& rec, std::string_view path, const cv::Mat& gray) {
  std::vector<std::uint8_t> png;
  if (!cv::imencode(".png", gray, png, {cv::IMWRITE_PNG_COMPRESSION, 1})) return;
  rec.log(path,
          rerun::EncodedImage::from_bytes(std::move(png), rerun::components::MediaType::png()));
}

// 3σ ellipsoids of points with a 3×3 position covariance
rerun::Ellipsoids3D ellipsoids3Sigma(const std::vector<VioFrame::Landmark>& points) {
  std::vector<rerun::Position3D> centers;
  std::vector<rerun::HalfSize3D> half_sizes;
  std::vector<rerun::Quaternion> orientations;
  centers.reserve(points.size());
  half_sizes.reserve(points.size());
  orientations.reserve(points.size());
  for (const auto& p : points) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(p.covariance);
    Eigen::Matrix3d axes = es.eigenvectors();
    if (axes.determinant() < 0.0) axes.col(0) = -axes.col(0);
    const Eigen::Quaternionf q = Eigen::Quaterniond(axes).cast<float>();
    const Eigen::Vector3f h = (3.0 * es.eigenvalues().cwiseMax(0.0).cwiseSqrt()).cast<float>();
    centers.push_back(toPosition3D(p.position));
    half_sizes.emplace_back(h.x(), h.y(), h.z());
    orientations.push_back(rerun::Quaternion::from_xyzw(q.x(), q.y(), q.z(), q.w()));
  }
  return rerun::Ellipsoids3D::from_centers_and_half_sizes(centers, half_sizes)
      .with_quaternions(orientations);
}

void logScalar(const rerun::RecordingStream& rec, std::string_view path, double value) {
  rec.log(path, rerun::Scalars(value));
}

double sigma3(const ImuMat& P, int i) {
  return 3.0 * std::sqrt(std::max(0.0, P(i, i)));
}

// eᵀ P⁻¹ e for the 3×3 covariance block starting at i
double nees(const ImuMat& P, int i, const Eigen::Vector3d& e) {
  const Eigen::Matrix3d block = P.block<3, 3>(i, i);
  return e.dot(block.ldlt().solve(e));
}

// Three-line plots: [value, +3σ, −3σ]
void styleBoundedSeries(const rerun::RecordingStream& rec, const std::string& path,
                        const char* value_name) {
  rec.log_static(path, rerun::SeriesLines()
                           .with_names({value_name, "+3 sigma", "-3 sigma"})
                           .with_colors({estimateColor(), boundColor(), boundColor()})
                           .with_widths({1.5F, 1.0F, 1.0F}));
}

std::string legendMarkdown() {
  std::string md = "## Tracker points (`world/camera/left/points`, `lost`)\n";
  const auto add = [&md](const Style& s) {
    md += std::format("- {}: **{}**\n", s.color_name, s.label);
  };
  for (const auto o : {PointOutcome::kTracked, PointOutcome::kNew, PointOutcome::kLkLost,
                       PointOutcome::kRansacOutlier, PointOutcome::kStereoFailed,
                       PointOutcome::kDisparityFailed, PointOutcome::kDepthFailed}) {
    add(styleOf(o));
  }
  md += "\n## Filter tracks (`world/camera/left/tracks`)\n";
  for (const auto o :
       {TrackOutcome::kAccepted, TrackOutcome::kGateRejected, TrackOutcome::kTriangulationFailed,
        TrackOutcome::kBehindCamera, TrackOutcome::kTooShort}) {
    add(styleOf(o));
  }
  md += "\n## Schmidt landmarks (`world/landmarks`, `world/camera/left/landmarks`)\n";
  for (const auto o :
       {LandmarkOutcome::kAccepted, LandmarkOutcome::kGateRejected, LandmarkOutcome::kBehindCamera})
    add(styleOf(o));
  md +=
      "\nThe line on a track or landmark runs from the last measured pixel to where the filter "
      "predicted it. Hover over a point for its id and numbers.\n"
      "\n## Trails\nBlue: new track. Yellow: 30 frames or older.\n"
      "\n## Expected values\n"
      "- NIS/dof near 1. It counts accepted tracks and landmarks only, so it is biased slightly "
      "low.\n"
      "- NEES near 3 for position and for orientation (the plots are cut off at 50).\n"
      "- Errors inside the 3 sigma lines.\n"
      "\nPoint, track and landmark outcomes and the right image need `--debug`.\n";
  return md;
}

}  // namespace

// ---------------------------------------------------------------------------
std::optional<GroundTruth> interpolateGroundTruth(const std::vector<GroundTruth>& samples, double t,
                                                  double max_gap) {
  const auto after =
      std::ranges::lower_bound(samples, t, std::ranges::less{}, &GroundTruth::timestamp);
  if (after == samples.end()) return std::nullopt;
  if (after->timestamp == t) return *after;
  if (after == samples.begin()) return std::nullopt;
  const GroundTruth& a = *std::prev(after);
  const GroundTruth& b = *after;
  const double gap = b.timestamp - a.timestamp;
  if (gap > max_gap) return std::nullopt;

  const double s = (t - a.timestamp) / gap;
  const auto mix = [s](const Eigen::Vector3d& x, const Eigen::Vector3d& y) -> Eigen::Vector3d {
    return x + (s * (y - x));
  };
  return GroundTruth{.timestamp = t,
                     .p = mix(a.p, b.p),
                     .q = a.q.normalized().slerp(s, b.q.normalized()),
                     .v = mix(a.v, b.v),
                     .b_g = mix(a.b_g, b.b_g),
                     .b_a = mix(a.b_a, b.b_a)};
}

// ---------------------------------------------------------------------------
RerunLogger::RerunLogger(Options options) : options_(std::move(options)), rec_("ekf_vio") {}

RerunLogger::~RerunLogger() {
  stop();
}

bool RerunLogger::start() {
  auto log = get_logger();
  rerun::Error err;
  switch (options_.sink) {
    case Sink::kSave:
      err = rec_.save(options_.target);
      log->info("Rerun: saving to '{}'", options_.target);
      break;
    case Sink::kSpawn:
      err = rec_.spawn();
      log->info("Rerun: spawning viewer (uses the 'rerun' executable on PATH)");
      break;
    case Sink::kConnect:
      err = rec_.connect_grpc(options_.target);
      log->info("Rerun: connecting to {} (start 'rerun' on the host first)", options_.target);
      break;
  }
  if (err.is_err()) {
    log->error("Rerun init failed (code {}): {}", static_cast<int>(err.code), err.description);
    return false;
  }

  if (!options_.layout_file.empty()) {
    if (!std::filesystem::exists(options_.layout_file)) {
      log->warn("Rerun: layout '{}' not found, using the viewer's default layout",
                options_.layout_file);
    } else if (const auto e = rec_.try_log_file_from_path(options_.layout_file); e.is_err()) {
      log->warn("Rerun: could not load layout '{}': {}", options_.layout_file, e.description);
    }
  }
  logStatic();
  worker_ = std::thread([this] { run(); });
  return true;
}

void RerunLogger::push(VioFrame frame) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (options_.sink == Sink::kSave) {
    EASY_BLOCK("Wait for Rerun", profiler::colors::Grey);
    not_full_.wait(lock, [this] { return queue_.size() < kMaxQueueSize; });
  } else if (queue_.size() >= kMaxQueueSize) {
    ++dropped_;
    return;
  }
  queue_.push(std::move(frame));
  not_empty_.notify_one();
}

void RerunLogger::stop() {
  if (!worker_.joinable()) return;
  {
    const std::scoped_lock lock(mutex_);
    stopping_ = true;
  }
  not_empty_.notify_one();
  worker_.join();
  if (dropped_ > 0) get_logger()->warn("Rerun: dropped {} frames (viewer too slow)", dropped_);
}

void RerunLogger::run() {
  setThreadName("rerun_log");
  EASY_THREAD_SCOPE("rerun_log");
  while (true) {
    VioFrame frame;
    std::int64_t dropped = 0;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      not_empty_.wait(lock, [this] { return !queue_.empty() || stopping_; });
      if (queue_.empty()) return;
      frame = std::move(queue_.front());
      queue_.pop();
      dropped = dropped_;
    }
    not_full_.notify_one();
    logFrame(frame);
    logScalar(rec_, "plots/dropped_frames", static_cast<double>(dropped));
  }
}

// ---------------------------------------------------------------------------
void RerunLogger::logStatic() {
  rec_.log_static("world", rerun::ViewCoordinates::RIGHT_HAND_Z_UP);
  rec_.log_static("info/config", rerun::TextDocument("```yaml\n" + options_.config_text + "\n```")
                                     .with_media_type(rerun::components::MediaType::markdown()));
  rec_.log_static("info/legend", rerun::TextDocument(legendMarkdown())
                                     .with_media_type(rerun::components::MediaType::markdown()));

  for (const char* axis : kAxes) {
    styleBoundedSeries(rec_, std::format("plots/position_error/{}", axis), "error [m]");
    styleBoundedSeries(rec_, std::format("plots/rotation_error/{}", axis), "error [deg]");
    styleBoundedSeries(rec_, std::format("plots/gyro_bias/{}", axis), "estimate [rad/s]");
    styleBoundedSeries(rec_, std::format("plots/accel_bias/{}", axis), "estimate [m/s2]");
    styleBoundedSeries(rec_, std::format("plots/gyro_scale/{}", axis), "estimate [%]");
  }

  styleBoundedSeries(rec_, "plots/yaw_error", "error [deg]");

  // Lines that share a plot need colours that are easy to tell apart
  const auto color = [this](std::string_view path, rerun::Color c) {
    rec_.log_static(path, rerun::SeriesLines().with_colors(c));
  };
  color("plots/filter_tracks/processed", {140, 140, 140});
  color("plots/filter_tracks/triangulated", {70, 140, 255});
  color("plots/filter_tracks/accepted", styleOf(TrackOutcome::kAccepted).color);
  color("plots/landmarks/active", {140, 140, 140});
  color("plots/landmarks/accepted", styleOf(LandmarkOutcome::kAccepted).color);
  color("plots/landmarks/promoted", {70, 200, 90});
  color("plots/landmarks/removed", styleOf(LandmarkOutcome::kGateRejected).color);
  color("plots/tracker_losses/optical_flow", styleOf(PointOutcome::kLkLost).color);
  color("plots/tracker_losses/ransac", styleOf(PointOutcome::kRansacOutlier).color);
  color("plots/tracker_losses/stereo", styleOf(PointOutcome::kStereoFailed).color);
  color("plots/tracker_losses/disparity", styleOf(PointOutcome::kDisparityFailed).color);
  color("plots/tracker_losses/depth", styleOf(PointOutcome::kDepthFailed).color);
  color("plots/speed/estimate", estimateColor());
  color("plots/speed/ground_truth", truthColor());
}

void RerunLogger::logFrame(const VioFrame& f) {
  EASY_FUNCTION(profiler::colors::Grey);
  rec_.set_time_duration_secs("stable_time", f.timestamp);
  rec_.set_time_sequence("frame", f.index);
  logWorld(f);
  logLandmarks(f);
  logImages(f);
  logPointOutcomes(f);
  logTrackOutcomes(f);
  logLandmarkOutcomes(f);
  logFilterPlots(f);
  logCounters(f);
}

// ---------------------------------------------------------------------------
// Trajectories are logged as one segment per frame.  The layout accumulates
// them with a visible time range, so the data does not grow quadratically.
// ---------------------------------------------------------------------------
void RerunLogger::logWorld(const VioFrame& f) {
  EASY_FUNCTION(profiler::colors::Grey);
  const auto segment = [this](std::string_view path, std::optional<Eigen::Vector3d>& last,
                              const Eigen::Vector3d& p, rerun::Color color) {
    if (last) {
      const std::vector<rerun::Position3D> pts{toPosition3D(*last), toPosition3D(p)};
      rec_.log(path, rerun::LineStrips3D(rerun::components::LineStrip3D(pts))
                         .with_colors(color)
                         .with_radii(rerun::Radius::ui_points(1.5F)));
    }
    last = p;
  };
  const Sophus::SE3d& T_wb = f.posterior.T_wb;
  segment("world/est_trajectory", last_est_, T_wb.translation(), estimateColor());
  if (f.ground_truth) {
    segment("world/gt_trajectory", last_gt_, f.ground_truth->p, truthColor());
  } else {
    last_gt_.reset();  // do not bridge a gap in the ground truth
  }

  // Sliding window
  std::vector<rerun::Position3D> clones;
  clones.reserve(f.clones.size());
  for (const auto& T : f.clones)
    clones.push_back(toPosition3D(T.translation()));
  rec_.log("world/clones", rerun::Points3D(clones)
                               .with_colors(rerun::Color(80, 200, 255))
                               .with_radii(rerun::Radius::ui_points(4.0F)));

  rec_.log("world/position_3sigma",
           ellipsoids3Sigma(
               {{.position = T_wb.translation(), .covariance = f.covariance.topLeftCorner<3, 3>()}})
               .with_colors(estimateColor()));

  // Stereo points of this frame
  const Sophus::SE3d T_wc = T_wb * options_.camera.T_cam_imu.inverse();
  std::vector<rerun::Position3D> points;
  points.reserve(f.features.size());
  for (const auto& feat : f.features)
    points.push_back(toPosition3D(T_wc * feat.p_c));
  rec_.log("world/stereo_points", rerun::Points3D(points)
                                      .with_colors(rerun::Color(255, 200, 0))
                                      .with_radii(rerun::Radius::ui_points(2.0F)));

  rec_.log("world/camera", toTransform(T_wc));
}

// ---------------------------------------------------------------------------
void RerunLogger::logLandmarks(const VioFrame& f) {
  std::vector<rerun::Position3D> points;
  points.reserve(f.landmarks.size());
  for (const auto& l : f.landmarks)
    points.push_back(toPosition3D(l.position));
  const rerun::Color color = styleOf(LandmarkOutcome::kAccepted).color;
  rec_.log("world/landmarks",
           rerun::Points3D(points).with_colors(color).with_radii(rerun::Radius::ui_points(4.5F)));
  rec_.log("world/landmarks/sigma3", ellipsoids3Sigma(f.landmarks).with_colors(color));
}

// ---------------------------------------------------------------------------
void RerunLogger::logImages(const VioFrame& f) {
  EASY_FUNCTION(profiler::colors::Grey);
  const StereoCamera& cam = options_.camera;
  const std::array<float, 9> K{static_cast<float>(cam.fx),
                               0.F,
                               0.F,  // column-major
                               0.F,
                               static_cast<float>(cam.fy),
                               0.F,
                               static_cast<float>(cam.cx),
                               static_cast<float>(cam.cy),
                               1.F};
  rec_.log("world/camera/left",
           rerun::Pinhole(rerun::components::PinholeProjection(rerun::Mat3x3(K.data())))
               .with_resolution(rerun::components::Resolution(f.left.cols, f.left.rows))
               .with_image_plane_distance(0.4F));
  logImage(rec_, "world/camera/left", f.left);

  // Trails.  Tracks that are gone are forgotten (feature ids are not reused).
  std::unordered_map<int, Trail> alive;
  alive.reserve(f.features.size());
  std::vector<rerun::components::LineStrip2D> strips;
  std::vector<rerun::Color> colors;
  strips.reserve(f.features.size());
  colors.reserve(f.features.size());
  for (const auto& feat : f.features) {
    Trail trail;
    if (auto node = trails_.extract(feat.id)) trail = std::move(node.mapped());
    trail.points.emplace_back(static_cast<float>(feat.u_l), static_cast<float>(feat.v_l));
    if (trail.points.size() > kTrailLength) trail.points.pop_front();
    ++trail.age;

    std::vector<rerun::Position2D> pts;
    pts.reserve(trail.points.size());
    for (const auto& p : trail.points)
      pts.push_back(toPosition2D(p));
    if (pts.size() > 1) {
      strips.emplace_back(pts);
      colors.push_back(ageColor(trail.age));
    }
    alive.emplace(feat.id, std::move(trail));
  }
  trails_ = std::move(alive);
  rec_.log("world/camera/left/trails", rerun::LineStrips2D(strips).with_colors(colors).with_radii(
                                           rerun::Radius::ui_points(1.0F)));

  if (f.right.empty()) return;
  logImage(rec_, "right", f.right);
  std::vector<rerun::Position2D> matches;
  std::vector<rerun::components::LineStrip2D> disparity;
  std::vector<std::string> labels;
  matches.reserve(f.features.size());
  disparity.reserve(f.features.size());
  labels.reserve(f.features.size());
  for (const auto& feat : f.features) {
    const rerun::Position2D r(static_cast<float>(feat.u_r), static_cast<float>(feat.v_r));
    const rerun::Position2D l(static_cast<float>(feat.u_l), static_cast<float>(feat.v_l));
    matches.push_back(r);
    disparity.emplace_back(std::vector<rerun::Position2D>{l, r});
    labels.push_back(std::format("id {}  disparity {:.1f} px  depth {:.2f} m", feat.id,
                                 feat.u_l - feat.u_r, feat.p_c.z()));
  }
  const rerun::Color orange(255, 150, 40);
  rec_.log("right/matches", rerun::Points2D(matches)
                                .with_colors(orange)
                                .with_radii(rerun::Radius::ui_points(3.0F))
                                .with_labels(labels)
                                .with_show_labels(false));
  rec_.log("right/disparity", rerun::LineStrips2D(disparity).with_colors(orange).with_radii(
                                  rerun::Radius::ui_points(0.75F)));
}

// ---------------------------------------------------------------------------
// Points by tracker outcome.  Without diagnostics, only the tracker's output
// is known and drawn.
// ---------------------------------------------------------------------------
void RerunLogger::logPointOutcomes(const VioFrame& f) {
  struct Layer {
    std::vector<rerun::Position2D> positions;
    std::vector<rerun::Color> colors;
    std::vector<std::string> labels;
  };
  Layer kept;
  Layer lost;
  if (f.point_diagnostics.empty()) {
    for (const auto& feat : f.features) {
      kept.positions.emplace_back(static_cast<float>(feat.u_l), static_cast<float>(feat.v_l));
      kept.colors.push_back(styleOf(PointOutcome::kTracked).color);
      kept.labels.push_back(std::format("id {}  depth {:.2f} m", feat.id, feat.p_c.z()));
    }
  }
  for (const auto& d : f.point_diagnostics) {
    const bool ok = d.outcome == PointOutcome::kTracked || d.outcome == PointOutcome::kNew;
    Layer& layer = ok ? kept : lost;
    const Style style = styleOf(d.outcome);
    layer.positions.push_back(toPosition2D(d.current));
    layer.colors.push_back(style.color);
    layer.labels.push_back(d.id >= 0 ? std::format("id {}  {}", d.id, style.label)
                                     : std::format("new corner  {}", style.label));
  }
  const auto log_layer = [this](std::string_view path, const Layer& layer, float radius) {
    rec_.log(path, rerun::Points2D(layer.positions)
                       .with_colors(layer.colors)
                       .with_radii(rerun::Radius::ui_points(radius))
                       .with_labels(layer.labels)
                       .with_show_labels(false));
  };
  log_layer("world/camera/left/points", kept, 2.5F);
  log_layer("world/camera/left/lost", lost, 3.5F);
}

void RerunLogger::logTrackOutcomes(const VioFrame& f) {
  std::vector<rerun::Position2D> positions;
  std::vector<rerun::Color> colors;
  std::vector<std::string> labels;
  std::vector<rerun::components::LineStrip2D> residuals;
  std::vector<rerun::Color> residual_colors;
  for (const auto& d : f.track_diagnostics) {
    const Style style = styleOf(d.outcome);
    const Eigen::Vector2f z = d.pixel.cast<float>();
    positions.emplace_back(z.x(), z.y());
    colors.push_back(style.color);
    std::string label = std::format("id {}  {}  {} obs", d.feature_id, style.label, d.observations);
    if (d.promoted) label += "  promoted to landmark";
    if (d.dof > 0) {
      label += std::format("  gamma {:.1f} (dof {})  residual {:.2f} px", d.gamma, d.dof,
                           d.residual.norm());
      const Eigen::Vector2f predicted = (d.pixel - d.residual).cast<float>();
      residuals.emplace_back(
          std::vector<rerun::Position2D>{{z.x(), z.y()}, {predicted.x(), predicted.y()}});
      residual_colors.push_back(style.color);
    }
    labels.push_back(std::move(label));
  }
  rec_.log("world/camera/left/tracks", rerun::Points2D(positions)
                                           .with_colors(colors)
                                           .with_radii(rerun::Radius::ui_points(5.0F))
                                           .with_labels(labels)
                                           .with_show_labels(false));
  rec_.log("world/camera/left/tracks/residual", rerun::LineStrips2D(residuals)
                                                    .with_colors(residual_colors)
                                                    .with_radii(rerun::Radius::ui_points(1.5F)));
}

// Measured pixel of every landmark seen this frame, with a line to where the
// filter predicted it before the update.
void RerunLogger::logLandmarkOutcomes(const VioFrame& f) {
  std::vector<rerun::Position2D> positions;
  std::vector<rerun::Color> colors;
  std::vector<std::string> labels;
  std::vector<rerun::components::LineStrip2D> residuals;
  for (const auto& d : f.landmark_diagnostics) {
    const Style style = styleOf(d.outcome);
    const Eigen::Vector2f z = d.pixel.cast<float>();
    const Eigen::Vector2f predicted = (d.pixel - d.residual).cast<float>();
    positions.emplace_back(z.x(), z.y());
    colors.push_back(style.color);
    labels.push_back(std::format("id {}  {}  gamma {:.1f} (dof 3)  residual {:.2f} px",
                                 d.feature_id, style.label, d.gamma, d.residual.norm()));
    residuals.emplace_back(
        std::vector<rerun::Position2D>{{z.x(), z.y()}, {predicted.x(), predicted.y()}});
  }
  rec_.log("world/camera/left/landmarks", rerun::Points2D(positions)
                                              .with_colors(colors)
                                              .with_radii(rerun::Radius::ui_points(5.0F))
                                              .with_labels(labels)
                                              .with_show_labels(false));
  rec_.log("world/camera/left/landmarks/residual",
           rerun::LineStrips2D(residuals).with_colors(colors).with_radii(
               rerun::Radius::ui_points(1.5F)));
}

// ---------------------------------------------------------------------------
void RerunLogger::logFilterPlots(const VioFrame& f) {
  EASY_FUNCTION(profiler::colors::Grey);
  const ImuState& x = f.posterior;
  const ImuMat& P = f.covariance;
  const auto bounded = [this](const char* group, const Eigen::Vector3d& value,
                              const Eigen::Vector3d& centre, const Eigen::Vector3d& bound) {
    for (int i = 0; i < 3; ++i) {
      rec_.log(std::format("plots/{}/{}", group, kAxes.at(static_cast<std::size_t>(i))),
               rerun::Scalars({value(i), centre(i) + bound(i), centre(i) - bound(i)}));
    }
  };
  const auto bounds = [&P](int i) {
    return Eigen::Vector3d(sigma3(P, i), sigma3(P, i + 1), sigma3(P, i + 2));
  };

  if (f.ground_truth) {
    // Same convention as the error state: p = p̂ + δp, R = R̂ Exp(δθ)
    const GroundTruth& gt = *f.ground_truth;
    const Eigen::Vector3d dp = gt.p - x.T_wb.translation();
    const Eigen::Vector3d dtheta = (x.T_wb.so3().inverse() * Sophus::SO3d(gt.q)).log();
    const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
    bounded("position_error", dp, zero, bounds(0));
    bounded("rotation_error", dtheta * kRadToDeg, zero, bounds(6) * kRadToDeg);
    logScalar(rec_, "plots/nees/position", nees(P, 0, dp));
    logScalar(rec_, "plots/nees/orientation", nees(P, 6, dtheta));
    // Yaw about gravity (world z) is unobservable: updates must not shrink its σ
    // below the initial one.  δψ = ẑᵀ R̂ δθ, hence σ² = uᵀ P_θθ u with u = R̂ᵀ ẑ.
    const Eigen::Vector3d u = x.T_wb.rotationMatrix().transpose() * Eigen::Vector3d::UnitZ();
    const double yaw_error = u.dot(dtheta);
    const double yaw_var = u.dot(P.block<3, 3>(6, 6) * u);
    const double yaw_bound = 3.0 * std::sqrt(std::max(0.0, yaw_var)) * kRadToDeg;
    rec_.log("plots/yaw_error", rerun::Scalars({yaw_error * kRadToDeg, yaw_bound, -yaw_bound}));
    if (yaw_var > 0.0) logScalar(rec_, "plots/yaw_nees", yaw_error * yaw_error / yaw_var);
    logScalar(rec_, "plots/speed/ground_truth", gt.v.norm());
    if (options_.gt_has_bias) {
      for (int i = 0; i < 3; ++i) {
        const char* axis = kAxes.at(static_cast<std::size_t>(i));
        logScalar(rec_, std::format("plots/gyro_bias/{}/ground_truth", axis), gt.b_g(i));
        logScalar(rec_, std::format("plots/accel_bias/{}/ground_truth", axis), gt.b_a(i));
      }
    }
  }
  bounded("gyro_bias", x.b_g, x.b_g, bounds(9));
  bounded("accel_bias", x.b_a, x.b_a, bounds(12));
  bounded("gyro_scale", x.s_g * 100.0, x.s_g * 100.0, bounds(15) * 100.0);
  logScalar(rec_, "plots/speed/estimate", x.v.norm());

  const auto& s = f.update_stats;
  if (s.nis_dof > 0) logScalar(rec_, "plots/nis_per_dof", s.nis_sum / s.nis_dof);

  // How far the visual update moved the state
  const Sophus::SE3d& prior = f.prior.T_wb;
  logScalar(rec_, "plots/correction/position_mm",
            1e3 * (x.T_wb.translation() - prior.translation()).norm());
  logScalar(rec_, "plots/correction/rotation_mdeg",
            1e3 * kRadToDeg * (prior.so3().inverse() * x.T_wb.so3()).log().norm());
}

void RerunLogger::logCounters(const VioFrame& f) {
  const auto count = [this](std::string_view path, int n) {
    logScalar(rec_, path, static_cast<double>(n));
  };
  const auto& t = f.track_stats;
  count("plots/tracker/output", t.output);
  count("plots/tracker/detected", t.detected);
  count("plots/tracker_losses/optical_flow", t.lk_lost);
  count("plots/tracker_losses/ransac", t.ransac_rejected);
  count("plots/tracker_losses/stereo", t.stereo_failed);
  count("plots/tracker_losses/disparity", t.disparity_failed);
  count("plots/tracker_losses/depth", t.depth_failed);

  const auto& u = f.update_stats;
  count("plots/filter_tracks/processed", u.tracks_processed);
  count("plots/filter_tracks/triangulated", u.tracks_triangulated);
  count("plots/filter_tracks/accepted", u.tracks_accepted);
  count("plots/filter_rows", u.rows);
  count("plots/landmarks/active", static_cast<int>(f.landmarks.size()));
  count("plots/landmarks/promoted", u.landmarks_promoted);
  count("plots/landmarks/accepted", u.landmark_obs_accepted);
  count("plots/landmarks/removed", u.landmarks_removed);
  if (u.landmarks_promoted > 0) {
    logScalar(rec_, "plots/promotion_gap_mm", 1e3 * u.max_promotion_gap);
  }

  logScalar(rec_, "plots/timing_ms/rectify", f.rectify_ms);
  logScalar(rec_, "plots/timing_ms/track", f.track_ms);
  logScalar(rec_, "plots/timing_ms/update", f.update_ms);
}

}  // namespace ekf_vio
