// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/patch_aligner.hpp"

#include <cmath>

namespace ekf_vio {

namespace {

constexpr int kSize = PatchTemplate::kSize;
constexpr int kHalf = kSize / 2;

// Bilinear interpolation at a shift by the fractional parts (fx, fy)
struct Bilinear {
  float w00, w01, w10, w11;
  Bilinear(float fx, float fy)
      : w00((1.0f - fx) * (1.0f - fy)),
        w01(fx * (1.0f - fy)),
        w10((1.0f - fx) * fy),
        w11(fx * fy) {}
  // Column x of the two rows
  [[nodiscard]] float at(const uchar* r0, const uchar* r1, int x) const {
    return (w00 * static_cast<float>(r0[x])) + (w01 * static_cast<float>(r0[x + 1])) +
           (w10 * static_cast<float>(r1[x])) + (w11 * static_cast<float>(r1[x + 1]));
  }
};

struct Sums {
  float v = 0.0f;   // Σ I
  float vv = 0.0f;  // Σ I²
  float tv = 0.0f;  // Σ T I
  float xv = 0.0f;  // Σ gx I
  float yv = 0.0f;  // Σ gy I
};

bool patchSums(const PatchTemplate& t, const cv::Mat& image, const Eigen::Vector2d& px, Sums& out) {
  const int ix = static_cast<int>(std::floor(px.x()));
  const int iy = static_cast<int>(std::floor(px.y()));
  if (ix < kHalf || iy < kHalf || ix + kHalf >= image.cols || iy + kHalf >= image.rows)
    return false;
  const Bilinear w(static_cast<float>(px.x() - ix), static_cast<float>(px.y() - iy));
  float v = 0.0f;
  float vv = 0.0f;
  float tv = 0.0f;
  float xv = 0.0f;
  float yv = 0.0f;
  const float* value = t.value.data();
  const float* gx = t.gx.data();
  const float* gy = t.gy.data();
  for (int y = 0; y < kSize; ++y, value += kSize, gx += kSize, gy += kSize) {
    const uchar* r0 = image.ptr<uchar>(iy - kHalf + y) + (ix - kHalf);
    const uchar* r1 = image.ptr<uchar>(iy - kHalf + y + 1) + (ix - kHalf);
#pragma omp simd reduction(+ : v, vv, tv, xv, yv)
    for (int x = 0; x < kSize; ++x) {
      const float i = w.at(r0, r1, x);
      v += i;
      vv += i * i;
      tv += value[x] * i;
      xv += gx[x] * i;
      yv += gy[x] * i;
    }
  }
  out = {.v = v, .vv = vv, .tv = tv, .xv = xv, .yv = yv};
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
bool makeTemplate(const cv::Mat& source, const Eigen::Vector2d& center,
                  const Eigen::Matrix2d& source_from_target, PatchTemplate& out) {
  // One pixel more on every side, for the central differences
  constexpr int kWide = kSize + 2;
  constexpr int kLow = -kHalf - 1;
  const Eigen::Matrix2f B = source_from_target.cast<float>();
  const Eigen::Vector2d reach =
      source_from_target.cwiseAbs() * Eigen::Vector2d::Constant(static_cast<double>(-kLow));
  if (!((center - reach).minCoeff() >= 0.0) || !(center.x() + reach.x() < source.cols - 1) ||
      !(center.y() + reach.y() < source.rows - 1)) {
    return false;
  }
  std::array<float, std::size_t{kWide} * kWide> wide{};
  auto* w = wide.data();
  for (int y = 0; y < kWide; ++y) {
    Eigen::Vector2f p = center.cast<float>() + (B * Eigen::Vector2f(static_cast<float>(kLow),
                                                                    static_cast<float>(kLow + y)));
    for (int x = 0; x < kWide; ++x, p += B.col(0)) {
      const int ix = static_cast<int>(p.x());
      const int iy = static_cast<int>(p.y());
      const float fx = p.x() - static_cast<float>(ix);
      const float fy = p.y() - static_cast<float>(iy);
      const uchar* r0 = source.ptr<uchar>(iy) + ix;
      const uchar* r1 = source.ptr<uchar>(iy + 1) + ix;
      const float top = static_cast<float>(r0[0]) + (fx * static_cast<float>(r0[1] - r0[0]));
      const float bottom = static_cast<float>(r1[0]) + (fx * static_cast<float>(r1[1] - r1[0]));
      *w++ = top + (fy * (bottom - top));
    }
  }

  constexpr auto kN = static_cast<float>(PatchTemplate::kPixels);
  using Patch = Eigen::Array<float, kSize, kSize, Eigen::RowMajor>;
  const Eigen::Map<const Eigen::Array<float, kWide, kWide, Eigen::RowMajor>> all(wide.data());
  Eigen::Map<Patch> t(out.value.data());
  Eigen::Map<Patch> gx(out.gx.data());
  Eigen::Map<Patch> gy(out.gy.data());
  t = all.block<kSize, kSize>(1, 1);
  t -= t.mean();
  gx = 0.5f * (all.block<kSize, kSize>(1, 2) - all.block<kSize, kSize>(1, 0));
  gy = 0.5f * (all.block<kSize, kSize>(2, 1) - all.block<kSize, kSize>(0, 1));
  out.energy = t.square().sum();
  if (out.energy < kN) return false;  // standard deviation below one grey level
  // What a gain or an offset can explain is not evidence of a shift
  gx -= gx.mean() + (((gx * t).sum() / out.energy) * t);
  gy -= gy.mean() + (((gy * t).sum() / out.energy) * t);
  out.gxx = gx.square().sum();
  out.gxy = (gx * gy).sum();
  out.gyy = gy.square().sum();
  const float trace = out.gxx + out.gyy;
  return trace > 0.5f * kN && (out.gxx * out.gyy) - (out.gxy * out.gxy) > 1e-3f * trace * trace;
}

// ---------------------------------------------------------------------------
PatchAlignment alignPatch(const PatchTemplate& tmpl, const cv::Mat& image, Eigen::Vector2d& px) {
  constexpr int kMaxIterations = 10;
  constexpr double kMaxStep = 3.0;     // px, a larger step is outside the linear range
  constexpr double kConverged = 1e-2;  // px
  constexpr float kMinGain = 0.1f;
  constexpr auto kN = static_cast<float>(PatchTemplate::kPixels);
  PatchAlignment out;
  const float det = (tmpl.gxx * tmpl.gyy) - (tmpl.gxy * tmpl.gxy);
  for (int it = 0; it < kMaxIterations; ++it) {
    Sums s;
    if (!patchSums(tmpl, image, px, s)) return out;
    const float energy = s.vv - (s.v * s.v / kN);
    if (!(energy > 0.0f)) return out;
    out.zncc = s.tv / std::sqrt(tmpl.energy * energy);
    const float gain = s.tv / tmpl.energy;
    if (gain < kMinGain) return out;
    // Σ g (I − a T − b) = Σ g I, because g is orthogonal to T and to the constant
    const Eigen::Vector2d step(-((tmpl.gyy * s.xv) - (tmpl.gxy * s.yv)) / det / gain,
                               -((tmpl.gxx * s.yv) - (tmpl.gxy * s.xv)) / det / gain);
    if (!(step.cwiseAbs().maxCoeff() <= kMaxStep)) return out;
    px += step;
    if (step.squaredNorm() < kConverged * kConverged) {
      out.converged = true;
      return out;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
bool patchWarp(const CameraModel& from, const CameraModel& to, const Sophus::SE3d& T,
               const Eigen::Vector2d& px, double inv_range, Eigen::Matrix2d& to_from) {
  constexpr double kStep = 2.0;     // px, central differences
  constexpr double kMaxArea = 2.5;  // a stronger change blurs or aliases the patch
  const auto map = [&](const Eigen::Vector2d& u, Eigen::Vector2d& v) {
    Eigen::Vector3d ray;
    return from.unproject(u, ray) &&
           to.project((T.so3() * ray.normalized()) + (inv_range * T.translation()), v);
  };
  for (int k = 0; k < 2; ++k) {
    const Eigen::Vector2d d = kStep * Eigen::Vector2d::Unit(k);
    Eigen::Vector2d a;
    Eigen::Vector2d b;
    if (!map(px + d, a) || !map(px - d, b)) return false;
    to_from.col(k) = (a - b) / (2.0 * kStep);
  }
  const double area = to_from.determinant();
  return area > 1.0 / kMaxArea && area < kMaxArea;
}

// ---------------------------------------------------------------------------
double znccAt(const float* unit, int size, const cv::Mat& image, const Eigen::Vector2d& px) {
  const int half = size / 2;
  const int ix = static_cast<int>(std::floor(px.x()));
  const int iy = static_cast<int>(std::floor(px.y()));
  if (ix < half || iy < half || ix + half + 1 >= image.cols || iy + half + 1 >= image.rows)
    return -1.0;
  const Bilinear w(static_cast<float>(px.x() - ix), static_cast<float>(px.y() - iy));
  float v = 0.0f;
  float vv = 0.0f;
  float tv = 0.0f;
  for (int y = 0; y < size; ++y, unit += size) {
    const uchar* r0 = image.ptr<uchar>(iy - half + y) + (ix - half);
    const uchar* r1 = image.ptr<uchar>(iy - half + y + 1) + (ix - half);
#pragma omp simd reduction(+ : v, vv, tv)
    for (int x = 0; x < size; ++x) {
      const float i = w.at(r0, r1, x);
      v += i;
      vv += i * i;
      tv += unit[x] * i;
    }
  }
  const auto n = static_cast<float>(size * size);
  const float energy = vv - (v * v / n);
  return energy > 1e-6f * n ? tv / std::sqrt(energy) : -1.0;
}

}  // namespace ekf_vio
