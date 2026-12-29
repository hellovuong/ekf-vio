// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/camera_model.hpp"

#include "ekf_vio/math_utils.hpp"
#include "ekf_vio/msckf_math.hpp"

#include "sim/stereo_camera.hpp"

#include <opencv2/calib3d.hpp>

#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <vector>

namespace {

using ekf_vio::CameraModel;
using ekf_vio::StereoRig;
namespace msckf = ekf_vio::msckf;

// TUM-VI cam0 (512 × 512, equidistant)
CameraModel tumviFisheye() {
  CameraModel::Intrinsics xi;
  xi << 190.97847715128717, 190.9733070521226, 254.93170605935475, 256.8974428996504,
      0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202, 0.00020293673591811182;
  return {CameraModel::Type::kEquidistant, xi, 512, 512};
}

CameraModel pinhole() {
  return CameraModel::pinhole(200.0, 201.0, 255.5, 254.0, 512, 512);
}

// EuRoC cam0 (752 × 480, radtan)
CameraModel eurocCamera() {
  CameraModel::Intrinsics xi;
  xi << 458.654, 457.296, 367.215, 248.375, -0.28340811, 0.07395907, 0.00019359, 1.76187114e-05;
  return {CameraModel::Type::kRadtan, xi, 752, 480};
}

// Relative error of an analytic Jacobian against central differences
double relError(const Eigen::MatrixXd& A, const Eigen::MatrixXd& N) {
  return (A - N).norm() / std::max(1e-12, N.norm());
}

// A point at angle `theta` from the optical axis, azimuth `phi`, distance d
Eigen::Vector3d pointAt(double theta, double phi, double d) {
  return d * Eigen::Vector3d(std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi),
                             std::cos(theta));
}

StereoRig fisheyeRig() {
  StereoRig rig;
  rig.cam0 = tumviFisheye();
  CameraModel::Intrinsics xi1 = rig.cam0.intrinsics();
  xi1(0) += 0.8;
  xi1(2) -= 1.3;
  xi1(4) *= 1.1;
  rig.cam1 = CameraModel(CameraModel::Type::kEquidistant, xi1, 512, 512);
  // TUM-VI-like: camera looks along body −y, up is body +z
  Eigen::Matrix3d R;
  R << -1, 0, 0,  //
      0, 0, -1,   //
      0, -1, 0;
  rig.T_c0_i =
      Sophus::SE3d(Sophus::SO3d(R) * Sophus::SO3d::exp(Eigen::Vector3d(0.01, -0.02, 0.015)),
                   Eigen::Vector3d(0.045, -0.07, -0.045));
  rig.T_c1_c0 = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.002, 0.004, -0.001)),
                             Eigen::Vector3d(-0.101, 0.0005, 0.001));
  return rig;
}

}  // namespace

// ==========================================================================
// Camera models
// ==========================================================================
TEST(CameraModelTest, JacobiansMatchFiniteDifferences) {
  for (const CameraModel& cam : {pinhole(), eurocCamera(), tumviFisheye()}) {
    const double max_theta = cam.type() == CameraModel::Type::kEquidistant ? 1.74 : 0.9;
    for (const double theta : {0.0, 1e-9, 0.3, 0.8, max_theta}) {
      for (const double phi : {0.2, 2.5, -1.9}) {
        const Eigen::Vector3d p = pointAt(theta, phi, 2.7);
        Eigen::Vector2d uv;
        Eigen::Matrix<double, 2, 3> Jp;
        Eigen::Matrix<double, 2, 8> Jxi;
        ASSERT_TRUE(cam.project(p, uv, &Jp, &Jxi)) << theta;
        Eigen::Matrix<double, 2, 3> Np;
        const double h = 1e-6;
        for (int k = 0; k < 3; ++k) {
          Eigen::Vector2d a;
          Eigen::Vector2d b;
          ASSERT_TRUE(cam.project(p + (h * Eigen::Vector3d::Unit(k)), a));
          ASSERT_TRUE(cam.project(p - (h * Eigen::Vector3d::Unit(k)), b));
          Np.col(k) = (a - b) / (2 * h);
        }
        EXPECT_LT(relError(Jp, Np), 1e-6) << "theta " << theta << " phi " << phi;
        Eigen::Matrix<double, 2, 8> Nxi;
        for (int k = 0; k < 8; ++k) {
          CameraModel ca = cam;
          CameraModel cb = cam;
          const double hx = k < 4 ? 1e-4 : 1e-7;
          ca.setIntrinsics(cam.intrinsics() + (hx * CameraModel::Intrinsics::Unit(k)));
          cb.setIntrinsics(cam.intrinsics() - (hx * CameraModel::Intrinsics::Unit(k)));
          Eigen::Vector2d a;
          Eigen::Vector2d b;
          ASSERT_TRUE(ca.project(p, a));
          ASSERT_TRUE(cb.project(p, b));
          Nxi.col(k) = (a - b) / (2 * hx);
        }
        if (theta > 0.0) {
          EXPECT_LT(relError(Jxi, Nxi), 1e-6) << "theta " << theta;
        } else {
          EXPECT_LT((Jxi - Nxi).norm(), 1e-6);
        }
      }
    }
  }
}

TEST(CameraModelTest, UnprojectInvertsProjectUpTo100Degrees) {
  const CameraModel cam = tumviFisheye();
  double worst = 0.0;
  for (int i = 0; i <= 100; ++i) {
    const double theta = (100.0 * M_PI / 180.0) * i / 100.0;
    for (const double phi : {0.0, 0.7, 2.0, -2.9}) {
      const Eigen::Vector3d p = pointAt(theta, phi, 3.0);
      Eigen::Vector2d uv;
      ASSERT_TRUE(cam.project(p, uv)) << theta;
      Eigen::Vector3d ray;
      ASSERT_TRUE(cam.unproject(uv, ray)) << theta;
      EXPECT_NEAR(ray.norm(), 1.0, 1e-12);
      Eigen::Vector2d uv2;
      ASSERT_TRUE(cam.project(ray, uv2));
      worst = std::max(worst, (uv2 - uv).norm());
      EXPECT_LT((ray - p.normalized()).norm(), 1e-9);
    }
  }
  RecordProperty("worst_px", std::to_string(worst));
  EXPECT_LT(worst, 1e-9);

  const CameraModel pin = pinhole();
  Eigen::Vector3d ray;
  ASSERT_TRUE(pin.unproject(Eigen::Vector2d(10.0, 400.0), ray));
  Eigen::Vector2d uv;
  ASSERT_TRUE(pin.project(ray, uv));
  EXPECT_LT((uv - Eigen::Vector2d(10.0, 400.0)).norm(), 1e-9);
}

// Every pixel of the EuRoC image has a ray, and the model agrees with OpenCV's on it
TEST(CameraModelTest, RadtanInvertsOverTheImageAndMatchesOpenCv) {
  const CameraModel cam = eurocCamera();
  const auto& xi = cam.intrinsics();
  const cv::Matx33d K(xi(0), 0.0, xi(2), 0.0, xi(1), xi(3), 0.0, 0.0, 1.0);
  const cv::Vec4d distortion(xi(4), xi(5), xi(6), xi(7));
  std::vector<cv::Point3d> rays;
  std::vector<Eigen::Vector2d> pixels;
  for (int v = 0; v < cam.height(); v += 20) {
    for (int u = 0; u < cam.width(); u += 20) {
      Eigen::Vector3d ray;
      ASSERT_TRUE(cam.unproject(Eigen::Vector2d(u, v), ray)) << u << " " << v;
      EXPECT_NEAR(ray.norm(), 1.0, 1e-12);
      Eigen::Vector2d uv;
      ASSERT_TRUE(cam.project(ray, uv));
      EXPECT_LT((uv - Eigen::Vector2d(u, v)).norm(), 1e-9);
      rays.emplace_back(ray.x(), ray.y(), ray.z());
      pixels.emplace_back(u, v);
    }
  }
  std::vector<cv::Point2d> reference;
  cv::projectPoints(rays, cv::Vec3d(), cv::Vec3d(), K, distortion, reference);
  for (std::size_t i = 0; i < pixels.size(); ++i)
    EXPECT_LT(std::hypot(reference[i].x - pixels[i].x(), reference[i].y - pixels[i].y()), 1e-8);
}

// Barrel distortion folds back far outside the image: such points must not project into it
TEST(CameraModelTest, RadtanRejectsPointsWhereTheDistortionFolds) {
  CameraModel::Intrinsics xi;
  xi << 458.654, 457.296, 367.215, 248.375, -0.28340811, 0.0, 0.0, 0.0;
  const CameraModel cam(CameraModel::Type::kRadtan, xi, 752, 480);
  // r (1 + k1 r²) is largest at r = 1/√(−3 k1) = 1.0845
  Eigen::Vector2d uv;
  EXPECT_TRUE(cam.project(Eigen::Vector3d(1.08, 0.0, 1.0), uv));
  EXPECT_FALSE(cam.project(Eigen::Vector3d(1.09, 0.0, 1.0), uv));
  EXPECT_FALSE(cam.project(Eigen::Vector3d(1.9, 0.0, 1.0), uv));  // folds to near the centre
}

TEST(CameraModelTest, PinholeRejectsPointsBehindAndFisheyeBeyondItsField) {
  Eigen::Vector2d uv;
  EXPECT_FALSE(pinhole().project(Eigen::Vector3d(0.1, 0.0, -1.0), uv));
  EXPECT_TRUE(tumviFisheye().project(pointAt(1.7, 0.3, 1.0), uv));  // 97°, behind the image plane
  EXPECT_FALSE(tumviFisheye().project(pointAt(2.2, 0.3, 1.0), uv));
}

// ==========================================================================
// Stereo-rig measurement model
// ==========================================================================
TEST(RigMeasurementTest, JacobiansMatchFiniteDifferences) {
  const StereoRig rig0 = fisheyeRig();
  const Sophus::SE3d T_wb(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.3, 0.7)),
                          Eigen::Vector3d(0.4, -0.2, 1.1));
  const Eigen::Vector3d p_f = T_wb * (rig0.T_c0_i.inverse() * Eigen::Vector3d(0.9, -0.4, 2.5));
  const Eigen::Vector4d z = Eigen::Vector4d::Zero();
  Eigen::VectorXd r0;
  Eigen::MatrixXd Hp;
  Eigen::MatrixXd Hf;
  Eigen::MatrixXd Hc;
  ASSERT_TRUE(msckf::linearizeRig(rig0, T_wb, p_f, T_wb, p_f, z, true, r0, Hp, Hf, &Hc));
  ASSERT_EQ(r0.size(), 4);
  ASSERT_EQ(Hc.cols(), msckf::kCalibDim);

  // h(x ⊞ δ) for a perturbation of one state; r = z − h, so ∂h/∂δ = −∂r/∂δ
  const auto residual = [&](int block, int k, double h) {
    StereoRig rig = rig0;
    Sophus::SE3d T = T_wb;
    Eigen::Vector3d pf = p_f;
    const Eigen::Vector3d e3 =
        (k < 3) ? Eigen::Vector3d(h * Eigen::Vector3d::Unit(k % 3)) : Eigen::Vector3d::Zero();
    switch (block) {
      case 0:
        T.translation() += e3;
        break;
      case 1:
        T.so3() = T.so3() * Sophus::SO3d::exp(e3);
        break;
      case 2:
        pf += e3;
        break;
      case 3:
        rig.T_c0_i.so3() = rig.T_c0_i.so3() * Sophus::SO3d::exp(e3);
        break;
      case 4:
        rig.T_c0_i.translation() += e3;
        break;
      case 5:
        rig.T_c1_c0.so3() = rig.T_c1_c0.so3() * Sophus::SO3d::exp(e3);
        break;
      case 6:
        rig.T_c1_c0.translation() += e3;
        break;
      case 7:
        rig.cam0.setIntrinsics(rig.cam0.intrinsics() + (h * CameraModel::Intrinsics::Unit(k)));
        break;
      case 8:
        rig.cam1.setIntrinsics(rig.cam1.intrinsics() + (h * CameraModel::Intrinsics::Unit(k)));
        break;
      default:
        break;
    }
    Eigen::Vector4d zz;
    EXPECT_TRUE(msckf::projectRig(rig, T, pf, true, zz));
    return Eigen::Vector4d(-zz);
  };
  const auto numeric = [&](int block, int dim) {
    Eigen::MatrixXd N(4, dim);
    for (int k = 0; k < dim; ++k) {
      const double h = (block >= 7 && k >= 4) ? 1e-7 : 1e-6;
      N.col(k) = (residual(block, k, h) - residual(block, k, -h)) / (2 * h);
    }
    return N;
  };
  EXPECT_LT(relError(Hp.leftCols(3), -numeric(0, 3)), 1e-6);
  EXPECT_LT(relError(Hp.rightCols(3), -numeric(1, 3)), 1e-6);
  EXPECT_LT(relError(Hf, -numeric(2, 3)), 1e-6);
  EXPECT_LT(relError(Hc.middleCols(msckf::kCalibThetaCI, 3), -numeric(3, 3)), 1e-6);
  EXPECT_LT(relError(Hc.middleCols(msckf::kCalibPCI, 3), -numeric(4, 3)), 1e-6);
  EXPECT_LT(relError(Hc.middleCols(msckf::kCalibThetaS, 3), -numeric(5, 3)), 1e-6);
  EXPECT_LT(relError(Hc.middleCols(msckf::kCalibPS, 3), -numeric(6, 3)), 1e-6);
  EXPECT_LT(relError(Hc.middleCols(msckf::kCalibXi0, 8), -numeric(7, 8)), 1e-6);
  EXPECT_LT(relError(Hc.middleCols(msckf::kCalibXi1, 8), -numeric(8, 8)), 1e-6);
  EXPECT_TRUE(Hc.col(msckf::kCalibTd).isZero(0.0));
  // The left rows do not depend on the left-right transform or the right intrinsics
  EXPECT_TRUE(Hc.topRows(2).middleCols(msckf::kCalibThetaS, 6).isZero(0.0));
  EXPECT_TRUE(Hc.topRows(2).middleCols(msckf::kCalibXi1, 8).isZero(0.0));

  // Left-only observation: the two left rows, unchanged
  Eigen::VectorXd r2;
  Eigen::MatrixXd Hp2;
  Eigen::MatrixXd Hf2;
  Eigen::MatrixXd Hc2;
  ASSERT_TRUE(msckf::linearizeRig(rig0, T_wb, p_f, T_wb, p_f, z, false, r2, Hp2, Hf2, &Hc2));
  ASSERT_EQ(r2.size(), 2);
  EXPECT_TRUE(r2.isApprox(r0.head(2)));
  EXPECT_TRUE(Hp2.isApprox(Hp.topRows(2)));
  EXPECT_TRUE(Hc2.isApprox(Hc.topRows(2)));
}

// H N = 0 with first estimates for the global position and yaw directions, with the
// calibration states (zero rows in N) present.
TEST(RigMeasurementTest, FirstEstimatesJacobianKeepsUnobservableDirections) {
  const StereoRig rig = fisheyeRig();
  const Sophus::SE3d T_fej(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.3, 0.7)),
                           Eigen::Vector3d(0.4, -0.2, 1.1));
  const Eigen::Vector3d p_fej = T_fej * (rig.T_c0_i.inverse() * Eigen::Vector3d(0.9, -0.4, 2.5));
  // Current estimates moved away from the first estimates
  const Sophus::SE3d T_wb(T_fej.so3() * Sophus::SO3d::exp(Eigen::Vector3d(0.01, 0.02, -0.01)),
                          T_fej.translation() + Eigen::Vector3d(0.03, -0.02, 0.01));
  const Eigen::Vector3d p_f = p_fej + Eigen::Vector3d(-0.02, 0.05, 0.01);
  Eigen::VectorXd r;
  Eigen::MatrixXd Hp;
  Eigen::MatrixXd Hf;
  Eigen::MatrixXd Hc;
  ASSERT_TRUE(msckf::linearizeRig(rig, T_wb, p_f, T_fej, p_fej, Eigen::Vector4d::Zero(), true, r,
                                  Hp, Hf, &Hc));
  const Eigen::Vector3d g(0, 0, 1);
  // Columns of N over [δp, δθ, δp_f]: translation (3) and yaw about g
  Eigen::Matrix<double, 9, 4> N;
  N.setZero();
  N.block<3, 3>(0, 0).setIdentity();
  N.block<3, 3>(6, 0).setIdentity();
  N.block<3, 1>(0, 3) = g.cross(T_fej.translation());
  N.block<3, 1>(3, 3) = T_fej.rotationMatrix().transpose() * g;
  N.block<3, 1>(6, 3) = g.cross(p_fej);
  Eigen::MatrixXd H(4, 9);
  H << Hp, Hf;
  EXPECT_LT((H * N).norm(), 1e-9 * H.norm());
}

TEST(RigMeasurementTest, TriangulationRecoversPointFromFisheyeStereoTrack) {
  const StereoRig rig = fisheyeRig();
  std::vector<msckf::RigObservation> obs;
  const Eigen::Vector3d p_w(0.5, -3.0, 1.4);  // in front: the cameras look along body −y
  std::mt19937 rng(3);
  std::normal_distribution<double> nd(0.0, 0.2);
  for (int i = 0; i < 5; ++i) {
    const Sophus::SE3d T(Sophus::SO3d::exp(Eigen::Vector3d(0.02 * i, 0.0, 0.1 * i)),
                         Eigen::Vector3d(0.1 * i, 0.0, 1.0));
    Eigen::Vector4d z;
    ASSERT_TRUE(msckf::projectRig(rig, T, p_w, true, z));
    for (int k = 0; k < 4; ++k)
      z(k) += nd(rng);
    obs.push_back({.T_wb = T, .z = z, .stereo = i % 2 == 0});
  }
  // Poor seed: 3× too far along the wrong ray
  const Eigen::Vector3d seed =
      3.0 * (rig.T_c0_i * (obs[0].T_wb.inverse() * p_w)) + Eigen::Vector3d(0.3, -0.2, 0.0);
  const auto p_est = msckf::triangulateRig(rig, obs, seed, {});
  if (!p_est) FAIL() << "no result";
  EXPECT_LT((*p_est - p_w).norm(), 0.05);
}

// The calibration block of the filter: the columns of linearizeRig for one pair, 14 states per
// camera and one time offset for any other rig, without gaps or overlaps.
TEST(CalibLayoutTest, CoversEachStateOnce) {
  const StereoRig pair = fisheyeRig();
  const StereoRig one = StereoRig::single(pair.cam0, pair.T_c0_i);
  const msckf::CalibLayout stereo{pair};
  EXPECT_EQ(stereo.dim, msckf::kCalibDim);
  EXPECT_EQ(stereo.td, msckf::kCalibTd);
  EXPECT_EQ(stereo.units.at(0).theta_ci, msckf::kCalibThetaCI);
  EXPECT_EQ(stereo.units.at(0).p_ci, msckf::kCalibPCI);
  EXPECT_EQ(stereo.units.at(0).theta_s, msckf::kCalibThetaS);
  EXPECT_EQ(stereo.units.at(0).p_s, msckf::kCalibPS);
  EXPECT_EQ(stereo.units.at(0).xi0, msckf::kCalibXi0);
  EXPECT_EQ(stereo.units.at(0).xi1, msckf::kCalibXi1);

  for (const auto& [units, cameras] : {std::pair{std::vector{one}, 1},
                                       {std::vector{one, one}, 2},
                                       {std::vector{pair, one, one, one}, 5}}) {
    const msckf::CalibLayout layout{ekf_vio::CameraRig(units)};
    ASSERT_EQ(layout.dim, 1 + (14 * cameras));
    Eigen::VectorXd used = Eigen::VectorXd::Unit(layout.dim, layout.td);
    for (std::size_t u = 0; u < units.size(); ++u) {
      // Column k of the unit's Jacobian holds k + 1, so a column in the wrong place shows
      const Eigen::MatrixXd H_unit =
          Eigen::RowVectorXd::LinSpaced(msckf::kCalibDim, 1, msckf::kCalibDim);
      Eigen::MatrixXd H = Eigen::MatrixXd::Zero(1, layout.dim);
      layout.scatter(static_cast<int>(u), H_unit, H);
      EXPECT_EQ(H(layout.units[u].xi0 + 7), msckf::kCalibXi0 + 8);
      EXPECT_EQ(H(layout.units[u].p_ci), msckf::kCalibPCI + 1);
      used += (H.array() != 0.0).cast<double>().matrix().transpose();
    }
    EXPECT_TRUE(used.isOnes(0.0)) << used.transpose();
  }
}

// One point seen by two units: each observation goes through its own camera
TEST(CameraRigTest, TriangulatesAcrossUnits) {
  const StereoRig pair = fisheyeRig();
  // The second unit is turned by 40°, so both see the point
  const Sophus::SE3d turn(Sophus::SO3d::rotY(0.7), Eigen::Vector3d(0.05, -0.02, 0.03));
  const ekf_vio::CameraRig rig({pair, StereoRig::single(pair.cam0, turn * pair.T_c0_i)});
  const Sophus::SE3d T_w0;
  const Sophus::SE3d T_w1(Sophus::SO3d::exp(Eigen::Vector3d(0.02, 0.05, -0.03)),
                          Eigen::Vector3d(0.3, 0.1, -0.05));
  const Eigen::Vector3d p_w = pair.T_c0_i.inverse() * Eigen::Vector3d(-0.4, 0.3, 3.0);
  std::vector<msckf::RigObservation> obs(2);
  obs[0] = {.T_wb = T_w0, .z = Eigen::Vector4d::Zero(), .stereo = false, .unit = 1};
  obs[1] = {.T_wb = T_w1, .z = Eigen::Vector4d::Zero(), .stereo = true, .unit = 0};
  for (auto& o : obs)
    ASSERT_TRUE(msckf::projectRig(rig.unit(o.unit), o.T_wb, p_w, o.stereo, o.z));
  const auto p = msckf::triangulateRig(rig, obs, Eigen::Vector3d(0.0, 0.0, 2.0), {});
  if (!p) FAIL() << "no result";
  EXPECT_LT((*p - p_w).norm(), 1e-6);
}

// For the rectified pair the rig model is u = fx x/z + cx, v = fy y/z + cy in both images, with
// u_r = u_l − fx b/z and the v_r row equal to the v_l row.
TEST(RigMeasurementTest, RectifiedRigMatchesDisparityModel) {
  ekf_vio::sim::StereoCamera cam;
  cam.fx = 200.0;
  cam.fy = 200.0;
  cam.cx = 255.5;
  cam.cy = 255.5;
  cam.baseline = 0.101;
  cam.T_cam_imu = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(1.5, 0.1, -0.2)),
                               Eigen::Vector3d(0.04, -0.07, -0.04));
  const StereoRig rig = cam;
  const Sophus::SE3d T_wb(Sophus::SO3d::exp(Eigen::Vector3d(0.1, 0.2, 0.3)),
                          Eigen::Vector3d(1, 2, 3));
  const Eigen::Vector3d p_c(0.3, -0.2, 3.0);
  const Eigen::Vector3d p_f = T_wb * (cam.T_cam_imu.inverse() * p_c);
  const Eigen::Vector4d z(250.0, 260.0, 240.0, 261.0);
  const double u_l = (cam.fx * p_c.x() / p_c.z()) + cam.cx;
  const double v = (cam.fy * p_c.y() / p_c.z()) + cam.cy;
  const double disparity = cam.fx * cam.baseline / p_c.z();
  Eigen::VectorXd r;
  Eigen::MatrixXd Hp;
  Eigen::MatrixXd Hf;
  ASSERT_TRUE(msckf::linearizeRig(rig, T_wb, p_f, T_wb, p_f, z, true, r, Hp, Hf, nullptr));
  EXPECT_LT((r - (z - Eigen::Vector4d(u_l, v, u_l - disparity, v))).norm(), 1e-9);
  // ∂(u_l, v, u_r, v)/∂p_c, then the chain rule to the world point; δp enters as −δp_f
  Eigen::Matrix<double, 4, 3> J;
  J.col(0) = Eigen::Vector4d(cam.fx, 0.0, cam.fx, 0.0) / p_c.z();
  J.col(1) = Eigen::Vector4d(0.0, cam.fy, 0.0, cam.fy) / p_c.z();
  J.col(2) =
      -Eigen::Vector4d(u_l - cam.cx, v - cam.cy, u_l - disparity - cam.cx, v - cam.cy) / p_c.z();
  const Eigen::Matrix<double, 4, 3> Hf_expected =
      J * cam.T_cam_imu.rotationMatrix() * T_wb.rotationMatrix().transpose();
  EXPECT_LT((Hf - Hf_expected).norm(), 1e-9 * Hf_expected.norm());
  EXPECT_LT((Hp.leftCols(3) + Hf_expected).norm(), 1e-9 * Hf_expected.norm());
}
