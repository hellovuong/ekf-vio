// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/patch_aligner.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <cmath>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {

cv::Mat texture(int seed) {
  cv::Mat noise(240, 320, CV_8U);
  cv::RNG rng(seed);
  rng.fill(noise, cv::RNG::UNIFORM, 0, 255);
  cv::Mat out;
  cv::GaussianBlur(noise, out, cv::Size(0, 0), 1.5);
  cv::normalize(out, out, 20, 235, cv::NORM_MINMAX);
  return out;
}

// img(x) = gain · ref(x − d) + offset
cv::Mat shifted(const cv::Mat& ref, cv::Point2f d, double gain, double offset) {
  cv::Mat f;
  ref.convertTo(f, CV_32F);
  const cv::Matx23d M(1.0, 0.0, d.x, 0.0, 1.0, d.y);
  cv::Mat w;
  cv::warpAffine(f, w, M, f.size(), cv::INTER_CUBIC, cv::BORDER_REFLECT);
  w = (w * gain) + offset;
  cv::Mat out;
  w.convertTo(out, CV_8U);
  return out;
}

std::vector<cv::Point2f> grid() {
  std::vector<cv::Point2f> pts;
  for (int y = 40; y <= 200; y += 20) {
    for (int x = 40; x <= 280; x += 20)
      pts.emplace_back(static_cast<float>(x), static_cast<float>(y));
  }
  return pts;
}

}  // namespace

// Sub-pixel shift from a start 1.5 px off: the result is within a few hundredths of a pixel,
// with and without a 2× gain change.
TEST(PatchAligner, FindsSubPixelShiftUnderGainChange) {
  const cv::Mat ref = texture(3);
  const cv::Point2f d(1.37f, -0.62f);
  for (const double gain : {1.0, 0.5}) {
    const cv::Mat img = shifted(ref, d, gain, gain < 1.0 ? 30.0 : 0.0);
    double sum2 = 0.0;
    int ok = 0;
    const auto pts = grid();
    for (const auto& p : pts) {
      const auto r = ekf_vio::alignEcc(ref, p, img, p + d + cv::Point2f(1.0f, 1.1f));
      if (!r.ok) continue;
      const cv::Point2f e = r.p - (p + d);
      sum2 += (e.x * e.x) + (e.y * e.y);
      ++ok;
    }
    EXPECT_GT(ok, static_cast<int>(0.95 * static_cast<double>(pts.size()))) << gain;
    EXPECT_LT(std::sqrt(sum2 / ok), 0.05) << gain;
  }
}

// Under a gain and offset change Lucas-Kanade (sum of squared differences) is biased; ECC is not.
TEST(PatchAligner, LessBiasedThanLucasKanadeUnderExposureChange) {
  const cv::Mat ref = texture(5);
  const cv::Point2f d(0.4f, 0.3f);
  const cv::Mat img = shifted(ref, d, 0.45, 40.0);
  const auto pts = grid();
  std::vector<cv::Point2f> lk = pts;
  std::vector<uchar> st;
  std::vector<float> err;
  cv::calcOpticalFlowPyrLK(ref, img, pts, lk, st, err, cv::Size(15, 15), 0);
  double e_lk = 0.0;
  double e_ecc = 0.0;
  int n = 0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    const auto r = ekf_vio::alignEcc(ref, pts[i], img, pts[i]);
    if (!r.ok || st[i] == 0) continue;
    e_lk += cv::norm(lk[i] - (pts[i] + d));
    e_ecc += cv::norm(r.p - (pts[i] + d));
    ++n;
  }
  ASSERT_GT(n, 50);
  RecordProperty("lk_mean_px", std::to_string(e_lk / n));
  RecordProperty("ecc_mean_px", std::to_string(e_ecc / n));
  EXPECT_LT(e_ecc / n, 0.08);  // 8-bit quantisation of the darker image
  EXPECT_LT(e_ecc, 0.5 * e_lk);
}

// An unrelated image: no match passes the score.
TEST(PatchAligner, RejectsUnrelatedImage) {
  const cv::Mat ref = texture(7);
  const cv::Mat other = texture(8);
  int ok = 0;
  for (const auto& p : grid())
    ok += static_cast<int>(ekf_vio::alignEcc(ref, p, other, p).ok);
  EXPECT_EQ(ok, 0);
}

// From a start 4 px off, a single level often converges to a wrong optimum (or leaves its
// reach); one coarser level first finds the basin, and the full level then refines.
TEST(PatchAligner, CoarseToFineReachesFurtherStarts) {
  const cv::Mat ref = texture(11);
  const cv::Point2f d(2.3f, -1.4f);
  const cv::Mat img = shifted(ref, d, 0.6, 20.0);
  const std::vector<cv::Mat> ref_levels{ref, [&] {
                                          cv::Mat h;
                                          cv::pyrDown(ref, h);
                                          return h;
                                        }()};
  const std::vector<cv::Mat> img_levels{img, [&] {
                                          cv::Mat h;
                                          cv::pyrDown(img, h);
                                          return h;
                                        }()};
  const cv::Point2f off(3.0f, -2.5f);
  int good_single = 0;
  int good_pyramid = 0;
  const auto pts = grid();
  for (const auto& p : pts) {
    const auto s = ekf_vio::alignEcc(ref, p, img, p + d + off);
    good_single += static_cast<int>(s.ok && cv::norm(s.p - (p + d)) < 0.1);
    const auto r = ekf_vio::alignEccPyramid(ref_levels, p, img_levels, p + d + off);
    good_pyramid += static_cast<int>(r.ok && cv::norm(r.p - (p + d)) < 0.1);
  }
  RecordProperty("good_single", good_single);
  RecordProperty("good_pyramid", good_pyramid);
  // 48 and 93 of 117 when written
  EXPECT_GT(good_pyramid, static_cast<int>(0.75 * static_cast<double>(pts.size())));
  EXPECT_GT(2 * good_pyramid, 3 * good_single);
}

// Near the border the patch is extended by replication: a corner 3 px from the edge is still
// aligned (as Lucas-Kanade would), not dropped for the window's margin.
TEST(PatchAligner, AlignsNearTheBorder) {
  const cv::Mat ref = texture(13);
  const cv::Point2f d(0.6f, 0.4f);
  const cv::Mat img = shifted(ref, d, 1.0, 0.0);
  int ok = 0;
  for (const float y : {40.0f, 80.0f, 120.0f, 160.0f, 200.0f}) {
    const cv::Point2f p(3.0f, y);
    const auto r = ekf_vio::alignEcc(ref, p, img, p);
    ok += static_cast<int>(r.ok && cv::norm(r.p - (p + d)) < 0.3);
  }
  EXPECT_GE(ok, 4);
}
