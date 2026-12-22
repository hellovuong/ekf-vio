// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/schmidt_msckf.hpp"

#include "ekf_vio/msckf_math.hpp"
#include "ekf_vio/types.hpp"

#include "sim/vio_simulator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <gtest/gtest.h>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using ekf_vio::ERR_DIM;
using ekf_vio::ImuMat;
using ekf_vio::ImuVec;
using ekf_vio::StereoCamera;
namespace msckf = ekf_vio::msckf;
namespace sim = ekf_vio::sim;

Eigen::MatrixXd randomSpd(Eigen::Index n, std::mt19937& rng, double scale = 1e-2) {
  std::normal_distribution<double> nd(0.0, 1.0);
  Eigen::MatrixXd A(n, n);
  for (Eigen::Index i = 0; i < A.size(); ++i)
    A.data()[i] = nd(rng);
  return scale * ((A * A.transpose()) + (static_cast<double>(n) * Eigen::MatrixXd::Identity(n, n)));
}

Eigen::MatrixXd randomMatrix(Eigen::Index r, Eigen::Index c, std::mt19937& rng) {
  std::normal_distribution<double> nd(0.0, 1.0);
  Eigen::MatrixXd A(r, c);
  for (Eigen::Index i = 0; i < A.size(); ++i)
    A.data()[i] = nd(rng);
  return A;
}

struct Posterior {
  Eigen::MatrixXd P;
  Eigen::VectorXd dx;
};

// Reference Kalman update with isotropic noise σ²
Posterior kalman(const Eigen::MatrixXd& P, const Eigen::MatrixXd& H, const Eigen::VectorXd& r,
                 double sig2) {
  Eigen::MatrixXd S = H * P * H.transpose();
  S.diagonal().array() += sig2;
  const Eigen::MatrixXd K = P * H.transpose() * S.inverse();
  return {.P = P - (K * S * K.transpose()), .dx = K * r};
}

// A forward-moving stereo rig observing one point from several poses
std::vector<Sophus::SE3d> makePoses(int n) {
  std::vector<Sophus::SE3d> poses;
  for (int i = 0; i < n; ++i) {
    const double s = 0.15 * i;
    poses.emplace_back(Sophus::SO3d::exp(Eigen::Vector3d(0.02 * i, -0.01 * i, 0.05 * i)),
                       Eigen::Vector3d(0.1 + s, -0.05 * i, 1.0 + (0.02 * i)));
  }
  return poses;
}

// A filter moving sideways at constant velocity, fed noise-free IMU readings
// and projections of known points.  The estimate stays at the truth, so every
// gate passes and the set of promoted landmarks is known in advance.
struct NoiseFreeRig {
  StereoCamera cam = sim::defaultCamera();
  ekf_vio::SchmidtMsckf filter;
  std::map<int, Eigen::Vector3d> points;  // feature id → world point
  int step = 0;
  double yaw_rate = 0.0;  // rad/s; only for a rig without velocity

  explicit NoiseFreeRig(const ekf_vio::SchmidtMsckf::Params& params, double speed = 0.5)
      : filter(cam, params) {
    ekf_vio::ImuState x0;
    x0.v = Eigen::Vector3d(0.0, speed, 0.0);
    filter.initialize(x0, ImuMat::Identity() * 1e-6);
  }

  void predict() {
    constexpr double dt = 0.005;
    for (int i = 0; i < 10; ++i) {
      ++step;
      filter.predict({.timestamp = step * dt,
                      .gyro = Eigen::Vector3d(0.0, 0.0, yaw_rate),
                      .accel = Eigen::Vector3d(0.0, 0.0, ekf_vio::GRAVITY)},
                     dt);
    }
  }

  // Ids of the points inside the image
  [[nodiscard]] std::vector<int> visible() const {
    std::vector<int> out;
    for (const auto& [id, p] : points) {
      const Eigen::Vector3d p_c = cam.T_cam_imu * (filter.state().T_wb.inverse() * p);
      if (p_c.z() < 0.5) continue;
      const Eigen::Vector3d z = msckf::projectStereo(cam, p_c);
      if (z(0) >= 0.0 && z(0) < 752.0 && z(1) >= 0.0 && z(1) < 480.0) out.push_back(id);
    }
    return out;
  }

  // Features in the order of `ids`
  [[nodiscard]] std::vector<ekf_vio::Feature> observe(const std::vector<int>& ids) const {
    std::vector<ekf_vio::Feature> out;
    out.reserve(ids.size());
    for (const int id : ids) {
      const Eigen::Vector3d p_c = cam.T_cam_imu * (filter.state().T_wb.inverse() * points.at(id));
      const Eigen::Vector3d z = msckf::projectStereo(cam, p_c);
      out.push_back({.id = id, .u_l = z(0), .v_l = z(1), .u_r = z(2), .v_r = z(1), .p_c = p_c});
    }
    return out;
  }
};

std::vector<int> keyframeIds(const ekf_vio::SchmidtMsckf& filter) {
  std::vector<int> ids;
  for (int i = 0; i < filter.numClones(); ++i) {
    if (filter.isKeyframe(i)) ids.push_back(filter.cloneId(i));
  }
  return ids;
}

// v in the form 1.23e-04, for test properties
std::string sci(double v) {
  std::array<char, 32> buf{};
  std::snprintf(buf.data(), buf.size(), "%.2e", v);
  return buf.data();
}

// P without the rows and columns [pos, pos + size)
Eigen::MatrixXd withoutBlock(const Eigen::MatrixXd& P, Eigen::Index pos, Eigen::Index size) {
  std::vector<Eigen::Index> keep;
  for (Eigen::Index i = 0; i < P.rows(); ++i) {
    if (i < pos || i >= pos + size) keep.push_back(i);
  }
  return P(keep, keep);
}

}  // namespace

// ==========================================================================
// Projection and observation Jacobians
// ==========================================================================
TEST(MsckfMathTest, ProjectStereoJacobianMatchesFiniteDifference) {
  const StereoCamera cam = sim::defaultCamera();
  const Eigen::Vector3d p(0.4, -0.3, 3.2);
  const Eigen::Matrix3d J = msckf::projectStereoJacobian(cam, p);
  Eigen::Matrix3d J_fd;
  constexpr double eps = 1e-6;
  for (int j = 0; j < 3; ++j) {
    const Eigen::Vector3d d = Eigen::Vector3d::Unit(j) * eps;
    J_fd.col(j) =
        (msckf::projectStereo(cam, p + d) - msckf::projectStereo(cam, p - d)) / (2.0 * eps);
  }
  EXPECT_LT((J - J_fd).cwiseAbs().maxCoeff(), 1e-5);
}

TEST(MsckfMathTest, ObservationJacobiansMatchFiniteDifference) {
  const StereoCamera cam = sim::defaultCamera();
  const Sophus::SE3d T_wb(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.7)),
                          Eigen::Vector3d(0.5, -0.3, 1.2));
  // A point ~4 m in front of the camera
  const Eigen::Vector3d p_f = T_wb * (cam.T_cam_imu.inverse() * Eigen::Vector3d(0.3, -0.2, 4.0));
  const Eigen::Vector3d z = Eigen::Vector3d::Zero();

  Eigen::Vector3d r0;
  Eigen::Matrix<double, 3, 6> Hp;
  Eigen::Matrix3d Hf;
  ASSERT_TRUE(msckf::linearizeObservation(cam, T_wb, p_f, z, r0, Hp, Hf));

  // h = z − r; perturb pose with [δp, δθ] (R ← R Exp(δθ)) and the point
  auto h = [&](const Sophus::SE3d& T, const Eigen::Vector3d& pf) {
    Eigen::Vector3d r;
    Eigen::Matrix<double, 3, 6> a;
    Eigen::Matrix3d b;
    msckf::linearizeObservation(cam, T, pf, z, r, a, b);
    return Eigen::Vector3d(z - r);
  };
  constexpr double eps = 1e-6;
  Eigen::Matrix<double, 3, 6> Hp_fd;
  for (int j = 0; j < 6; ++j) {
    Eigen::Matrix<double, 6, 1> d = Eigen::Matrix<double, 6, 1>::Zero();
    d(j) = eps;
    auto plus = [&](const Eigen::Matrix<double, 6, 1>& dd) {
      return Sophus::SE3d(T_wb.so3() * Sophus::SO3d::exp(dd.tail<3>()),
                          T_wb.translation() + dd.head<3>());
    };
    Hp_fd.col(j) = (h(plus(d), p_f) - h(plus(-d), p_f)) / (2.0 * eps);
  }
  Eigen::Matrix3d Hf_fd;
  for (int j = 0; j < 3; ++j) {
    const Eigen::Vector3d d = Eigen::Vector3d::Unit(j) * eps;
    Hf_fd.col(j) = (h(T_wb, p_f + d) - h(T_wb, p_f - d)) / (2.0 * eps);
  }
  EXPECT_LT((Hp - Hp_fd).cwiseAbs().maxCoeff(), 1e-4);
  EXPECT_LT((Hf - Hf_fd).cwiseAbs().maxCoeff(), 1e-4);
  // The landmark block is minus the position block: p_c depends on p_f − p.
  EXPECT_LT((Hf + Hp.leftCols<3>()).cwiseAbs().maxCoeff(), 1e-12);
}

// With the geometry at the first estimates, H N = 0 for global translation
// (δp = δp_f = e_i) and yaw about gravity (δp = g×p, δθ = Rᵀg, δp_f = g×p_f),
// even though the residual is taken at different current estimates.
TEST(MsckfMathTest, FirstEstimatesJacobianKeepsUnobservableDirections) {
  const StereoCamera cam = sim::defaultCamera();
  const Sophus::SE3d T_fej(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.7)),
                           Eigen::Vector3d(0.5, -0.3, 1.2));
  const Eigen::Vector3d p_fej = T_fej * (cam.T_cam_imu.inverse() * Eigen::Vector3d(0.3, -0.2, 4.0));
  const Sophus::SE3d T_wb(T_fej.so3() * Sophus::SO3d::exp(Eigen::Vector3d(0.02, 0.01, -0.03)),
                          T_fej.translation() + Eigen::Vector3d(0.05, -0.02, 0.04));
  const Eigen::Vector3d p_f = p_fej + Eigen::Vector3d(-0.1, 0.05, 0.02);

  Eigen::Vector3d r;
  Eigen::Matrix<double, 3, 6> Hp;
  Eigen::Matrix3d Hf;
  ASSERT_TRUE(msckf::linearizeObservation(cam, T_wb, p_f, T_fej, p_fej, Eigen::Vector3d::Zero(), r,
                                          Hp, Hf));
  EXPECT_LT((Hp.leftCols<3>() + Hf).cwiseAbs().maxCoeff(), 1e-12);
  const Eigen::Vector3d g = Eigen::Vector3d::UnitZ();
  Eigen::Matrix<double, 6, 1> n_pose;
  n_pose << g.cross(T_fej.translation()), T_fej.rotationMatrix().transpose() * g;
  EXPECT_LT((Hp * n_pose + Hf * g.cross(p_fej)).cwiseAbs().maxCoeff(), 1e-10);

  // The residual is that of the current estimates
  Eigen::Vector3d r_ref;
  Eigen::Matrix<double, 3, 6> Hp_ref;
  Eigen::Matrix3d Hf_ref;
  ASSERT_TRUE(
      msckf::linearizeObservation(cam, T_wb, p_f, Eigen::Vector3d::Zero(), r_ref, Hp_ref, Hf_ref));
  EXPECT_LT((r - r_ref).cwiseAbs().maxCoeff(), 1e-12);
  // Jacobians at the current estimates do not keep the same directions
  EXPECT_GT((Hp_ref * n_pose + Hf_ref * g.cross(p_fej)).cwiseAbs().maxCoeff(), 1.0);
}

// ==========================================================================
// Triangulation
// ==========================================================================
TEST(MsckfMathTest, TriangulationRecoversPointFromPoorSeed) {
  const StereoCamera cam = sim::defaultCamera();
  const auto poses = makePoses(5);
  const Eigen::Vector3d p_true(6.0, 0.8, 1.6);
  std::vector<msckf::Observation> obs;
  obs.reserve(poses.size());
  for (const auto& T : poses) {
    obs.push_back(
        {.T_wb = T, .z = msckf::projectStereo(cam, cam.T_cam_imu * (T.inverse() * p_true))});
  }
  // Seed 40% too far
  const Eigen::Vector3d p_c0 = cam.T_cam_imu * (poses.front().inverse() * p_true);
  Eigen::Vector3d p_w;
  ASSERT_TRUE(msckf::triangulate(cam, obs, p_c0 * 1.4, {}, p_w));
  EXPECT_LT((p_w - p_true).norm(), 1e-6);
}

TEST(MsckfMathTest, TriangulationRejectsInconsistentTrack) {
  const StereoCamera cam = sim::defaultCamera();
  const auto poses = makePoses(5);
  const Eigen::Vector3d p_true(6.0, 0.8, 1.6);
  std::vector<msckf::Observation> obs;
  obs.reserve(poses.size());
  for (const auto& T : poses) {
    obs.push_back(
        {.T_wb = T, .z = msckf::projectStereo(cam, cam.T_cam_imu * (T.inverse() * p_true))});
  }
  obs.back().z += Eigen::Vector3d(25.0, -15.0, 25.0);  // tracking jump
  const Eigen::Vector3d p_c0 = cam.T_cam_imu * (poses.front().inverse() * p_true);
  Eigen::Vector3d p_w;
  EXPECT_FALSE(msckf::triangulate(cam, obs, p_c0, {}, p_w));
}

// ==========================================================================
// Nullspace projection
// ==========================================================================
TEST(MsckfMathTest, NullspaceProjectionIsOrthonormalAndAnnihilatesHf) {
  std::mt19937 rng(3U);
  const Eigen::Index m = 12;
  const Eigen::MatrixXd H_f = randomMatrix(m, 3, rng);
  Eigen::MatrixXd Q2t = Eigen::MatrixXd::Identity(m, m);  // projecting I yields Q₂ᵀ
  Eigen::VectorXd r = Eigen::VectorXd::Zero(m);
  msckf::nullspaceProject(Q2t, H_f, r);
  ASSERT_EQ(Q2t.rows(), m - 3);
  EXPECT_LT((Q2t * Q2t.transpose() - Eigen::MatrixXd::Identity(m - 3, m - 3)).cwiseAbs().maxCoeff(),
            1e-12);
  EXPECT_LT((Q2t * H_f).cwiseAbs().maxCoeff(), 1e-12);
}

// The projected residual does not depend on the feature error at all.
TEST(MsckfMathTest, NullspaceResidualIndependentOfFeatureError) {
  std::mt19937 rng(4U);
  const Eigen::Index m = 9;
  const Eigen::Index n = 27;
  const Eigen::MatrixXd H_f = randomMatrix(m, 3, rng);
  const Eigen::MatrixXd H_x0 = randomMatrix(m, n, rng);
  const Eigen::VectorXd dx = randomMatrix(n, 1, rng);
  Eigen::VectorXd r_o_ref;
  for (int trial = 0; trial < 3; ++trial) {
    const Eigen::VectorXd dpf = randomMatrix(3, 1, rng) * 10.0;
    Eigen::MatrixXd H_x = H_x0;
    Eigen::VectorXd r = (H_x0 * dx) + (H_f * dpf);
    msckf::nullspaceProject(H_x, H_f, r);
    EXPECT_LT((r - H_x * dx).cwiseAbs().maxCoeff(), 1e-10);
    if (trial == 0) r_o_ref = r;
    EXPECT_LT((r - r_o_ref).cwiseAbs().maxCoeff(), 1e-10);
  }
}

// MSCKF update == EKF-SLAM update with the feature in the state (flat prior),
// followed by marginalising the feature (Yang, Maley & Huang, IROS 2017).
TEST(MsckfMathTest, MsckfUpdateEqualsSlamUpdateThenMarginalize) {
  std::mt19937 rng(5U);
  const Eigen::Index n = 27;  // IMU + 2 clones
  const Eigen::Index m = 12;  // 4 stereo observations
  const double sig2 = 1.5 * 1.5;
  const Eigen::MatrixXd P = randomSpd(n, rng);
  const Eigen::MatrixXd H_x = randomMatrix(m, n, rng);
  const Eigen::MatrixXd H_f = randomMatrix(m, 3, rng);
  const Eigen::VectorXd r = randomMatrix(m, 1, rng);

  Eigen::MatrixXd H_o = H_x;
  Eigen::VectorXd r_o = r;
  msckf::nullspaceProject(H_o, H_f, r_o);
  const Posterior msckf_post = kalman(P, H_o, r_o, sig2);

  // SLAM: feature with an uninformative prior, then marginalised
  constexpr double kFlat = 1e9;
  Eigen::MatrixXd P_aug = Eigen::MatrixXd::Zero(n + 3, n + 3);
  P_aug.topLeftCorner(n, n) = P;
  P_aug.bottomRightCorner(3, 3) = Eigen::Matrix3d::Identity() * kFlat;
  Eigen::MatrixXd H_aug(m, n + 3);
  H_aug << H_x, H_f;
  const Posterior slam = kalman(P_aug, H_aug, r, sig2);

  const double scale = P.cwiseAbs().maxCoeff();
  EXPECT_LT((slam.P.topLeftCorner(n, n) - msckf_post.P).cwiseAbs().maxCoeff(), 1e-6 * scale);
  EXPECT_LT((slam.dx.head(n) - msckf_post.dx).cwiseAbs().maxCoeff(), 1e-6);
}

// ==========================================================================
// Schmidt update and delayed landmark initialisation
// ==========================================================================
TEST(SchmidtUpdateTest, ReducesToEkfWhenLandmarksAreExact) {
  // P_AL = 0 and P_LL = 0: the landmark columns carry no uncertainty, so the
  // Schmidt update must equal a plain EKF update of the active block.
  std::mt19937 rng(21U);
  const Eigen::Index na = 27;
  const Eigen::Index nl = 9;
  const Eigen::Index n = na + nl;
  const Eigen::Index h0 = 15;
  const Eigen::Index m = 10;
  const double sig2 = 2.25;
  Eigen::MatrixXd P = Eigen::MatrixXd::Zero(n, n);
  P.topLeftCorner(na, na) = randomSpd(na, rng);
  Eigen::MatrixXd H = randomMatrix(m, n - h0, rng);
  const Eigen::VectorXd r = randomMatrix(m, 1, rng);

  const Eigen::MatrixXd H_A = H.leftCols(na - h0);
  Eigen::MatrixXd H_ref = Eigen::MatrixXd::Zero(m, na);
  H_ref.rightCols(na - h0) = H_A;
  const Posterior ref = kalman(P.topLeftCorner(na, na), H_ref, r, sig2);

  Eigen::VectorXd dx;
  ASSERT_TRUE(msckf::schmidtUpdate(P, na, h0, H, r, sig2, dx));
  EXPECT_LT((P.topLeftCorner(na, na) - ref.P).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT((dx.head(na) - ref.dx).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_EQ(dx.tail(nl).cwiseAbs().maxCoeff(), 0.0);
}

TEST(SchmidtUpdateTest, LeavesConsiderStatesUntouchedAndMatchesJoseph) {
  std::mt19937 rng(22U);
  const Eigen::Index na = 21;
  const Eigen::Index nl = 12;
  const Eigen::Index n = na + nl;
  const Eigen::Index h0 = 15;
  const Eigen::Index m = 15;
  const double sig2 = 1.0;
  const Eigen::MatrixXd P0 = randomSpd(n, rng);
  const Eigen::MatrixXd H = randomMatrix(m, n - h0, rng);
  const Eigen::VectorXd r = randomMatrix(m, 1, rng);

  Eigen::MatrixXd P = P0;
  Eigen::VectorXd dx;
  ASSERT_TRUE(msckf::schmidtUpdate(P, na, h0, H, r, sig2, dx));

  // Consider block and mean: bit-identical
  EXPECT_TRUE((P.bottomRightCorner(nl, nl).array() == P0.bottomRightCorner(nl, nl).array()).all());
  EXPECT_EQ(dx.tail(nl).cwiseAbs().maxCoeff(), 0.0);

  // Full Joseph form with K = [K_A; 0]
  Eigen::MatrixXd H_full = Eigen::MatrixXd::Zero(m, n);
  H_full.rightCols(n - h0) = H;
  Eigen::MatrixXd S = H_full * P0 * H_full.transpose();
  S.diagonal().array() += sig2;
  Eigen::MatrixXd K = P0 * H_full.transpose() * S.inverse();
  K.bottomRows(nl).setZero();
  const Eigen::MatrixXd IKH = Eigen::MatrixXd::Identity(n, n) - (K * H_full);
  const Eigen::MatrixXd P_joseph = (IKH * P0 * IKH.transpose()) + (sig2 * K * K.transpose());
  EXPECT_LT((P - P_joseph).cwiseAbs().maxCoeff(), 1e-10);
  EXPECT_LT((dx - K * r).cwiseAbs().maxCoeff(), 1e-10);

  // The Schmidt covariance is never smaller than the optimal one
  const Posterior opt = kalman(P0, H_full, r, sig2);
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(P - opt.P);
  EXPECT_GT(es.eigenvalues().minCoeff(), -1e-12);
}

TEST(SchmidtUpdateTest, DelayedInitThenOptimalUpdateEqualsSlam) {
  // Initialising the feature from the top QR rows and then updating with the
  // nullspace rows (with the optimal gain) must give the same joint posterior
  // over [x, f] as EKF-SLAM with a flat prior on f and all rows.
  std::mt19937 rng(23U);
  const Eigen::Index n = 27;
  const Eigen::Index m = 12;
  const double sig2 = 1.5 * 1.5;
  const Eigen::MatrixXd P = randomSpd(n, rng);
  const Eigen::MatrixXd H_x = randomMatrix(m, n, rng);
  const Eigen::MatrixXd H_f = randomMatrix(m, 3, rng);
  const Eigen::VectorXd r = randomMatrix(m, 1, rng);

  // EKF-SLAM posterior in information form, which takes an exactly flat
  // prior on f (a covariance form with a 1e9 prior loses ~1e2 to round-off):
  //   Λ = blkdiag(P⁻¹, 0) + Hᵀ H / σ²,   P⁺ = Λ⁻¹,   δx⁺ = P⁺ Hᵀ r / σ²
  Eigen::MatrixXd H_aug(m, n + 3);
  H_aug << H_x, H_f;
  Eigen::MatrixXd Lambda = H_aug.transpose() * H_aug / sig2;
  Lambda.topLeftCorner(n, n) += P.inverse();
  Posterior slam;
  slam.P = Lambda.inverse();
  slam.dx = slam.P * H_aug.transpose() * r / sig2;

  Eigen::MatrixXd H2 = H_x;
  Eigen::VectorXd r2 = r;
  const msckf::FeatureSplit top = msckf::splitFeature(H2, H_f, r2);
  const Eigen::Matrix3d Rinv = top.R_f.inverse();
  Eigen::MatrixXd P_dl(n + 3, n + 3);
  P_dl.topLeftCorner(n, n) = P;
  const Eigen::MatrixXd P_fx = -Rinv * top.H_x1 * P;
  P_dl.bottomLeftCorner(3, n) = P_fx;
  P_dl.topRightCorner(n, 3) = P_fx.transpose();
  Eigen::Matrix3d M = top.H_x1 * P * top.H_x1.transpose();
  M.diagonal().array() += sig2;
  P_dl.bottomRightCorner(3, 3) = Rinv * M * Rinv.transpose();
  const Eigen::Vector3d df0 = Rinv * top.r_1;

  Eigen::MatrixXd H2_aug = Eigen::MatrixXd::Zero(H2.rows(), n + 3);
  H2_aug.leftCols(n) = H2;
  Eigen::VectorXd dx;
  ASSERT_TRUE(msckf::schmidtUpdate(P_dl, n + 3, 0, H2_aug, r2, sig2, dx));  // all active

  const double scale = P.cwiseAbs().maxCoeff();
  EXPECT_LT((P_dl - slam.P).cwiseAbs().maxCoeff(), 1e-10 * scale);
  EXPECT_LT((dx.head(n) - slam.dx.head(n)).cwiseAbs().maxCoeff(), 1e-10);
  EXPECT_LT((df0 + dx.tail(3) - slam.dx.tail(3)).cwiseAbs().maxCoeff(), 1e-10);
}

TEST(MsckfMathTest, QrCompressionIsLossless) {
  std::mt19937 rng(6U);
  const Eigen::Index n = 21;
  const Eigen::Index m = 60;
  const double sig2 = 2.0;
  const Eigen::MatrixXd P = randomSpd(n, rng);
  Eigen::MatrixXd H = randomMatrix(m, n, rng);
  Eigen::VectorXd r = randomMatrix(m, 1, rng);
  const Posterior full = kalman(P, H, r, sig2);
  msckf::compressMeasurement(H, r);
  ASSERT_EQ(H.rows(), n);
  const Posterior comp = kalman(P, H, r, sig2);
  EXPECT_LT((full.P - comp.P).cwiseAbs().maxCoeff(), 1e-10);
  EXPECT_LT((full.dx - comp.dx).cwiseAbs().maxCoeff(), 1e-10);
}

TEST(MsckfMathTest, Chi2QuantileMatchesTables) {
  // dof → χ²₀.₉₅ (exact table values)
  const std::vector<std::pair<int, double>> table = {
      {3, 7.8147}, {6, 12.5916}, {9, 16.9190}, {12, 21.0261}, {30, 43.7730}};
  for (const auto& [dof, q] : table) {
    EXPECT_NEAR(msckf::chi2Quantile95(dof), q, 0.01 * q) << "dof=" << dof;
  }
  // No degrees of freedom: the gate must reject (and not divide by zero)
  EXPECT_EQ(msckf::chi2Quantile95(0), 0.0);
}

// ==========================================================================
// Filter behaviour
// ==========================================================================
TEST(SchmidtMsckfTest, CloningEncodesPerfectCorrelation) {
  std::mt19937 rng(8U);
  const ImuMat P0 = randomSpd(ERR_DIM, rng);
  ekf_vio::SchmidtMsckf filter(sim::defaultCamera(), {});
  filter.initialize(ekf_vio::ImuState{}, P0);
  filter.update({});  // no features: clone only

  ASSERT_EQ(filter.numClones(), 1);
  const Eigen::MatrixXd& P = filter.covariance();
  ASSERT_EQ(P.rows(), ERR_DIM + 6);
  const std::vector<int> sel = {0, 1, 2, 6, 7, 8};  // δp, δθ
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j)
      EXPECT_DOUBLE_EQ(P(ERR_DIM + i, ERR_DIM + j), P0(sel[i], sel[j]));
    for (int k = 0; k < ERR_DIM; ++k)
      EXPECT_DOUBLE_EQ(P(ERR_DIM + i, k), P0(sel[i], k));
  }
  EXPECT_TRUE(filter.clonePose(0).matrix().isApprox(ekf_vio::ImuState{}.T_wb.matrix()));
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(P);
  EXPECT_GT(es.eigenvalues().minCoeff(), -1e-12);  // PSD (singular by construction)
}

// The window is max_keyframes keyframes plus the two newest frames; one ordinary
// frame may be waiting for the next one, with which it leaves as a pair.
TEST(SchmidtMsckfTest, WindowIsKeyframesPlusTheNewestFrames) {
  using Filter = ekf_vio::SchmidtMsckf;
  const sim::SimConfig cfg;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 11U);
  const Filter::Params params;
  Filter filter(simu.camera(), params);
  filter.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-8);

  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  int frame = -1;
  for (int k = 1; k <= 600; ++k) {
    filter.predict(simu.imu(k * dt), dt);
    if (k % 10 != 0) continue;
    filter.update(simu.stereoFeatures(k * dt));
    ++frame;
    const int n = filter.numClones();
    ASSERT_EQ(filter.covariance().rows(), ERR_DIM + (6 * n) + (3 * filter.numLandmarks()));
    ASSERT_LE(filter.numKeyframes(), params.max_keyframes);
    ASSERT_EQ(filter.cloneId(n - 1), frame);
    if (n >= 2) {
      ASSERT_EQ(filter.cloneId(n - 2), frame - 1);
    }
    int waiting = 0;
    for (int i = 0; i < n - Filter::kRecentFrames; ++i) {
      waiting += filter.isKeyframe(i) ? 0 : 1;
      ASSERT_LT(filter.cloneId(i), filter.cloneId(i + 1));
    }
    ASSERT_LE(waiting, 1);
  }
  EXPECT_EQ(filter.numKeyframes(), params.max_keyframes);
  const Eigen::MatrixXd& P = filter.covariance();
  EXPECT_LT((P - P.transpose()).cwiseAbs().maxCoeff(), 1e-15);
}

// Standing still, only the time limit makes keyframes, and the newest frames
// still correct the state: through landmarks in every frame, and without
// landmarks through the pairs of ordinary frames that leave the window.
TEST(SchmidtMsckfTest, StandingStillAddsNoKeyframesButKeepsUpdating) {
  for (const int max_landmarks : {0, 20}) {
    ekf_vio::SchmidtMsckf::Params params;
    params.max_landmarks = max_landmarks;
    NoiseFreeRig rig(params, 0.0);
    rig.points = {{1, {5.0, -1.0, 0.5}},
                  {2, {6.0, 1.2, -0.4}},
                  {3, {4.5, 0.3, 0.8}},
                  {4, {7.0, -0.6, -0.7}},
                  {5, {5.5, 0.9, 0.2}}};
    int added = 0;
    int updates = 0;
    for (int frame = 0; frame < 45; ++frame) {  // 2.25 s, limit 1 s
      rig.predict();
      rig.filter.update(rig.observe({1, 2, 3, 4, 5}));
      const auto& s = rig.filter.lastStats();
      ASSERT_FALSE(s.keyframe.overlap);
      ASSERT_FALSE(s.keyframe.parallax);
      added += s.keyframe.interval ? 1 : 0;
      updates += s.rows > 0 ? 1 : 0;
      if (max_landmarks > 0 && frame >= 2) {
        EXPECT_GT(s.rows, 0) << frame;
      }
    }
    EXPECT_EQ(added, 2);
    EXPECT_GE(updates, 18);  // at least every second frame, after the first four
  }
}

// Rotation moves the points in the image but is no baseline: only the change of
// the field of view may make keyframes.
TEST(SchmidtMsckfTest, RotationMakesKeyframesByFieldOfViewOnly) {
  ekf_vio::SchmidtMsckf::Params params;
  params.keyframe_max_interval = 100.0;
  NoiseFreeRig rig(params, 0.0);
  rig.yaw_rate = 0.5;
  for (int i = 0; i < 120; ++i) {  // every 3 degrees around the rig, 6 m away
    const double a = 2.0 * M_PI * i / 120.0;
    rig.points[i] = {6.0 * std::cos(a), 6.0 * std::sin(a), 0.3 * ((i % 3) - 1)};
  }
  int by_overlap = 0;
  for (int frame = 0; frame < 80; ++frame) {  // 4 s, 115 degrees
    rig.predict();
    rig.filter.update(rig.observe(rig.visible()));
    ASSERT_FALSE(rig.filter.lastStats().keyframe.parallax) << frame;
    by_overlap += rig.filter.lastStats().keyframe.overlap ? 1 : 0;
  }
  // The view is about 79 degrees wide, so 30 % of it is gone after about 24
  EXPECT_GE(by_overlap, 3);
  EXPECT_LE(by_overlap, 5);
}

// Moving sideways by 2.5 cm per frame, points 4 m away: the parallax is
// 458 · 0.025 / 4 = 2.9 px per frame and exceeds 10 px at every fourth frame.
TEST(SchmidtMsckfTest, TranslationMakesKeyframesByParallax) {
  ekf_vio::SchmidtMsckf::Params params;
  params.keyframe_max_interval = 100.0;
  NoiseFreeRig rig(params);
  rig.points = {{1, {4.0, -1.0, 0.5}}, {2, {4.0, 1.2, -0.4}}, {3, {4.0, 0.3, 0.8}}};
  for (int frame = 0; frame < 19; ++frame) {
    rig.predict();
    rig.filter.update(rig.observe({1, 2, 3}));
    ASSERT_FALSE(rig.filter.lastStats().keyframe.overlap);
  }
  EXPECT_EQ(keyframeIds(rig.filter), (std::vector<int>{0, 4, 8, 12, 16}));
}

// The keyframe that leaves is the one sharing the least with the current view,
// not the oldest one.  Frame 8 sees 15 extra points that no other frame sees.
TEST(SchmidtMsckfTest, LeastCovisibleKeyframeLeavesFirst) {
  ekf_vio::SchmidtMsckf::Params params;
  params.keyframe_max_interval = 100.0;
  NoiseFreeRig rig(params);
  std::vector<int> all;
  for (int id = 0; id < 20; ++id) {
    rig.points[id] = {4.0, -1.0 + (0.1 * id), 0.1 * (id % 5)};
    all.push_back(id);
  }
  const std::vector<int> common(all.begin(), all.begin() + 5);
  for (int frame = 0; frame < 20; ++frame) {
    rig.predict();
    rig.filter.update(rig.observe(frame == 8 ? all : common));
    if (frame == 18) {
      EXPECT_EQ(keyframeIds(rig.filter), (std::vector<int>{0, 4, 8, 9, 13}));
    }
  }
  // Frame 17 was judged with frame 19 and became the sixth keyframe
  EXPECT_EQ(keyframeIds(rig.filter), (std::vector<int>{0, 4, 9, 13, 17}));
}

// Pairs, ended tracks and landmarks take every measurement at most once.
TEST(SchmidtMsckfTest, NoMeasurementIsUsedTwice) {
  const sim::SimConfig cfg;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 17U);
  ekf_vio::SchmidtMsckf filter(simu.camera(), {});
  filter.setDiagnostics(true);
  filter.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-6);
  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  std::map<int, int> seen;
  std::map<int, int> used;
  int pairs = 0;
  for (int k = 1; k <= 600; ++k) {
    filter.predict(simu.imu(k * dt), dt);
    if (k % 10 != 0) continue;
    const auto features = simu.stereoFeatures(k * dt);
    filter.update(features);
    for (const auto& f : features)
      ++seen[f.id];
    for (const auto& d : filter.lastDiagnostics()) {
      used[d.feature_id] += d.observations;
      pairs += d.observations == 2 && d.dof == 5 ? 1 : 0;  // 2 stereo views: 8 − 3 rows
    }
    for (const auto& d : filter.lastLandmarkDiagnostics())
      ++used[d.feature_id];
    for (const auto& [id, n] : used)
      ASSERT_LE(n, seen[id]) << "feature " << id << " k=" << k;
  }
  EXPECT_GT(pairs, 0);
}

// ==========================================================================
// Consistency on the simulator: 4 Monte Carlo runs × 5 s, initial error from
// P₀.  Time-averaged ANEES of position and orientation must lie in the
// two-sided 95% band of χ²(4·3)/4 = [1.10, 5.84], and the error must stay
// small (the phase 0 EKF reached ANEES ~10⁶ on the same simulator).
// ==========================================================================
TEST(SchmidtMsckfTest, SimulatorConsistency) {
  constexpr int runs = 4;
  constexpr double duration = 5.0;
  ImuMat P0 = ImuMat::Zero();
  P0.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 1e-4;
  P0.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-4;
  P0.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * 1e-5;
  P0.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * 1e-6;
  P0.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * 1e-4;
  P0.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * 2.5e-5;
  const Eigen::LLT<ImuMat> L0(P0);

  double nees_pos = 0.0;
  double nees_ori = 0.0;
  double se_pos_final = 0.0;
  int samples = 0;
  for (int run = 0; run < runs; ++run) {
    const sim::SimConfig cfg;
    sim::VioSimulator simu(cfg, sim::defaultCamera(), 3000U + static_cast<unsigned>(run));
    ekf_vio::SchmidtMsckf::Params params;
    params.sigma_pixel = cfg.sigma_pixel;
    ekf_vio::SchmidtMsckf filter(simu.camera(), params);

    std::mt19937 rng(500U + static_cast<unsigned>(run));
    std::normal_distribution<double> nd(0.0, 1.0);
    ImuVec zz;
    for (int i = 0; i < ERR_DIM; ++i)
      zz(i) = nd(rng);
    const ImuVec e0 = L0.matrixL() * zz;
    const ekf_vio::ImuState truth0 = simu.truth(0.0);
    ekf_vio::ImuState x0;
    x0.T_wb = Sophus::SE3d(truth0.T_wb.so3() * Sophus::SO3d::exp(-e0.segment<3>(6)),
                           truth0.T_wb.translation() - e0.segment<3>(0));
    x0.v = truth0.v - e0.segment<3>(3);
    x0.b_g = truth0.b_g - e0.segment<3>(9);
    x0.b_a = truth0.b_a - e0.segment<3>(12);
    x0.s_g = truth0.s_g - e0.segment<3>(15);
    filter.initialize(x0, P0);

    const double dt = simu.imuDt();
    const int steps = static_cast<int>(duration / dt);
    (void)simu.imu(0.0);
    for (int k = 1; k <= steps; ++k) {
      filter.predict(simu.imu(k * dt), dt);
      if (k % 10 != 0) continue;
      filter.update(simu.stereoFeatures(k * dt));
      const auto e = sim::errorState(filter.state(), simu.truth(k * dt));
      const ImuMat P = filter.imuCovariance();
      nees_pos += sim::nees(e, P, 0, 3);
      nees_ori += sim::nees(e, P, 6, 3);
      ++samples;
      if (k == steps) se_pos_final += e.segment<3>(0).squaredNorm();
    }
  }
  const double anees_pos = nees_pos / samples;
  const double anees_ori = nees_ori / samples;
  const double rmse_pos = std::sqrt(se_pos_final / runs);
  RecordProperty("anees_pos", std::to_string(anees_pos));
  RecordProperty("anees_ori", std::to_string(anees_ori));
  RecordProperty("rmse_pos_final", std::to_string(rmse_pos));
  EXPECT_GT(anees_pos, 1.10);
  EXPECT_LT(anees_pos, 5.84);
  EXPECT_GT(anees_ori, 1.10);
  EXPECT_LT(anees_ori, 5.84);
  EXPECT_LT(rmse_pos, 0.1);
}

// A constant gyro scale error must end up in s_g, from a zero initial guess.
TEST(SchmidtMsckfTest, EstimatesGyroScale) {
  sim::SimConfig cfg;
  cfg.gyro_scale = Eigen::Vector3d(0.0, 0.0, 0.01);
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 41U);
  ekf_vio::SchmidtMsckf::Params params;
  params.sigma_pixel = cfg.sigma_pixel;
  ekf_vio::SchmidtMsckf filter(simu.camera(), params);
  ekf_vio::ImuState x0 = simu.truth(0.0);
  x0.s_g.setZero();
  ImuMat P0 = ImuMat::Identity() * 1e-6;
  P0.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * 1e-4;  // (1 %)²
  filter.initialize(x0, P0);

  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  for (int k = 1; k <= 4000; ++k) {  // 20 s
    filter.predict(simu.imu(k * dt), dt);
    if (k % 10 == 0) filter.update(simu.stereoFeatures(k * dt));
  }
  const double sigma = std::sqrt(filter.imuCovariance()(17, 17));
  const double s = filter.state().s_g.z();
  RecordProperty("scale_z", std::to_string(s));
  RecordProperty("sigma_z", std::to_string(sigma));
  EXPECT_LT(sigma, 0.003);  // the data are informative: 1 % before
  EXPECT_NEAR(s, 0.01, 3.0 * sigma);
}

// The RMS gate rejects tracks whose residual is too large for the tracker error although the
// χ² gate, with a loose pixel sigma, passes them.  Every tenth feature carries 2 px noise (like a
// corner on an occlusion edge); the others 0.3 px.  The pixel sigma of 3 px passes most of both.
TEST(SchmidtMsckfTest, RmsGateRejectsTracksThatTheChi2GatePasses) {
  sim::SimConfig cfg;
  cfg.sigma_pixel = 0.3;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 77U);
  ekf_vio::SchmidtMsckf::Params params;
  params.sigma_pixel = 3.0;  // loose, like 1.5 px against a 0.3 px tracker
  params.gate_rms_px = 0.8;
  params.max_landmarks = 0;
  ekf_vio::SchmidtMsckf filter(simu.camera(), params);
  filter.setDiagnostics(true);
  filter.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-6);

  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  int bad_passed_chi2 = 0;
  int bad_rejected = 0;
  int good_passed_chi2 = 0;
  int good_rejected = 0;
  std::mt19937 rng(5U);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (int k = 1; k <= 1000; ++k) {
    filter.predict(simu.imu(k * dt), dt);
    if (k % 10 != 0) continue;
    auto features = simu.stereoFeatures(k * dt);
    for (auto& f : features) {
      if (f.id % 10 != 0) continue;
      f.u_l += 2.0 * nd(rng);
      f.v_l += 2.0 * nd(rng);
      f.u_r += 2.0 * nd(rng);
    }
    filter.update(features);
    int rms_rejected = 0;
    for (const auto& d : filter.lastDiagnostics()) {
      const bool passed_chi2 =
          d.outcome == ekf_vio::SchmidtMsckf::TrackOutcome::kAccepted || d.rms_rejected;
      if (!passed_chi2) continue;
      rms_rejected += static_cast<int>(d.rms_rejected);
      if (d.rms_rejected) {
        EXPECT_GT(d.rms, params.gate_rms_px);
      }
      if (d.feature_id % 10 == 0) {
        ++bad_passed_chi2;
        bad_rejected += static_cast<int>(d.rms_rejected);
      } else {
        ++good_passed_chi2;
        good_rejected += static_cast<int>(d.rms_rejected);
      }
    }
    EXPECT_EQ(rms_rejected, filter.lastStats().tracks_rms_rejected);
  }
  ASSERT_GT(bad_passed_chi2, 20);
  ASSERT_GT(good_passed_chi2, 200);
  RecordProperty("bad_rejected_share",
                 std::to_string(static_cast<double>(bad_rejected) / bad_passed_chi2));
  RecordProperty("good_rejected_share",
                 std::to_string(static_cast<double>(good_rejected) / good_passed_chi2));
  EXPECT_GT(bad_rejected, 0.85 * bad_passed_chi2);
  EXPECT_LT(good_rejected, 0.02 * good_passed_chi2);
}

// Fewer accepted residuals than min_update_tracks: the state stays at its prediction.  At the
// minimum the update runs.  With and without Schmidt landmarks, whose observations count too.
TEST(SchmidtMsckfTest, SkipsUpdatesWithTooFewTracks) {
  constexpr int kMin = 5;
  for (const int max_landmarks : {0, 20}) {
    const sim::SimConfig cfg;
    sim::VioSimulator simu(cfg, sim::defaultCamera(), 5U);
    ekf_vio::SchmidtMsckf::Params params;
    params.min_update_tracks = kMin;
    params.max_landmarks = max_landmarks;
    ekf_vio::SchmidtMsckf filter(simu.camera(), params);
    filter.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-6);

    const double dt = simu.imuDt();
    (void)simu.imu(0.0);
    int skipped = 0;
    int applied = 0;
    for (int k = 1; k <= 1000; ++k) {
      filter.predict(simu.imu(k * dt), dt);
      if (k % 10 != 0) continue;
      auto features = simu.stereoFeatures(k * dt);
      // At most three features during part of the run, as in a dark tube
      if (k > 400 && k <= 700 && features.size() > 3) {
        std::ranges::sort(features, {}, &ekf_vio::Feature::id);
        features.resize(3);
      }
      const ekf_vio::ImuState before = filter.state();
      const ImuMat P_before = filter.imuCovariance();
      filter.update(features);
      const auto& s = filter.lastStats();
      const int n = s.tracks_accepted + s.landmark_obs_accepted;
      EXPECT_EQ(s.update_skipped, n > 0 && n < kMin);
      if (n >= kMin) {
        EXPECT_GT(s.rows, 0);
        ++applied;
        continue;
      }
      EXPECT_EQ(s.rows, 0);
      EXPECT_EQ((before.T_wb.matrix() - filter.state().T_wb.matrix()).norm(), 0.0);
      EXPECT_EQ((before.v - filter.state().v).norm(), 0.0);
      EXPECT_EQ((P_before - filter.imuCovariance()).norm(), 0.0);
      skipped += static_cast<int>(s.update_skipped);
    }
    EXPECT_GT(skipped, 3) << "max_landmarks " << max_landmarks;
    EXPECT_GT(applied, 10) << "max_landmarks " << max_landmarks;
  }
}

TEST(SchmidtMsckfTest, RejectsInvalidParameters) {
  const StereoCamera cam = sim::defaultCamera();
  ekf_vio::SchmidtMsckf::Params p;
  p.min_track_length = 1;  // 3·1 − 3 = 0 rows after the nullspace projection
  EXPECT_THROW(ekf_vio::SchmidtMsckf(cam, p), std::invalid_argument);
  p = {};
  p.max_keyframes = 0;
  EXPECT_THROW(ekf_vio::SchmidtMsckf(cam, p), std::invalid_argument);
  p = {};
  p.keyframe_min_overlap = 1.5;
  EXPECT_THROW(ekf_vio::SchmidtMsckf(cam, p), std::invalid_argument);
  p = {};
  p.keyframe_min_parallax = 0.0;
  EXPECT_THROW(ekf_vio::SchmidtMsckf(cam, p), std::invalid_argument);
  p = {};
  p.keyframe_max_interval = 0.0;
  EXPECT_THROW(ekf_vio::SchmidtMsckf(cam, p), std::invalid_argument);
  p = {};
  p.sigma_pixel = 0.0;
  EXPECT_THROW(ekf_vio::SchmidtMsckf(cam, p), std::invalid_argument);
  p = {};
  p.max_landmarks = -1;
  EXPECT_THROW(ekf_vio::SchmidtMsckf(cam, p), std::invalid_argument);
  p = {};
  p.gate_rms_px = -0.1;
  EXPECT_THROW(ekf_vio::SchmidtMsckf(cam, p), std::invalid_argument);
  p = {};
  p.min_update_tracks = -1;
  EXPECT_THROW(ekf_vio::SchmidtMsckf(cam, p), std::invalid_argument);
  p = {};
  p.min_track_length = 2;
  p.max_keyframes = 1;
  EXPECT_NO_THROW(ekf_vio::SchmidtMsckf(cam, p));
}

TEST(SchmidtMsckfTest, UpdatesCorrectClonesAndKeepCovariancePsd) {
  const sim::SimConfig cfg;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 5U);
  const ekf_vio::SchmidtMsckf::Params params;
  ekf_vio::SchmidtMsckf filter(simu.camera(), params);
  filter.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-6);

  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  int clone_corrections = 0;
  for (int k = 1; k <= 600; ++k) {
    filter.predict(simu.imu(k * dt), dt);
    if (k % 10 != 0) continue;
    // Poses before this update, by clone id (the update adds and removes clones)
    std::map<int, Sophus::SE3d> before;
    for (int i = 0; i < filter.numClones(); ++i)
      before.emplace(filter.cloneId(i), filter.clonePose(i));
    filter.update(simu.stereoFeatures(k * dt));

    const Eigen::MatrixXd& P = filter.covariance();
    ASSERT_LT((P - P.transpose()).cwiseAbs().maxCoeff(), 1e-12);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(P);
    ASSERT_GT(es.eigenvalues().minCoeff(), -1e-12);

    if (filter.lastStats().tracks_accepted == 0 || before.empty()) continue;
    for (int i = 0; i < filter.numClones(); ++i) {
      const auto it = before.find(filter.cloneId(i));
      if (it == before.end()) continue;
      if ((it->second.inverse() * filter.clonePose(i)).log().norm() > 1e-12) {
        ++clone_corrections;
        break;
      }
    }
  }
  // Every accepted update must move the window, not only the IMU state
  EXPECT_GT(clone_corrections, 10);
  EXPECT_GT(filter.lastStats().nis_dof, 0);
}

TEST(SchmidtMsckfTest, PromotesLongTracksToLandmarksWithinTheCap) {
  const sim::SimConfig cfg;
  for (const int cap : {0, 5}) {
    sim::VioSimulator simu(cfg, sim::defaultCamera(), 7U);
    ekf_vio::SchmidtMsckf::Params params;
    params.max_landmarks = cap;
    ekf_vio::SchmidtMsckf filter(simu.camera(), params);
    filter.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-6);
    const double dt = simu.imuDt();
    (void)simu.imu(0.0);
    int landmark_updates = 0;
    for (int k = 1; k <= 600; ++k) {
      filter.predict(simu.imu(k * dt), dt);
      if (k % 10 != 0) continue;
      filter.update(simu.stereoFeatures(k * dt));
      ASSERT_LE(filter.numLandmarks(), cap);
      landmark_updates += filter.lastStats().landmark_obs_accepted;
    }
    if (cap == 0) {
      EXPECT_EQ(landmark_updates, 0);
    } else {
      EXPECT_GT(filter.numLandmarks(), 0);
      EXPECT_GT(landmark_updates, 0);
    }
  }
}

// With more candidates than free slots, the promoted tracks must not depend on
// the iteration order of the track map, i.e. on the standard library or on the
// order in which the tracker reports the features.
TEST(SchmidtMsckfTest, PromotionOrderIsDeterministic) {
  const std::map<int, Eigen::Vector3d> points = {{907, {5.0, -1.0, 0.5}},
                                                 {13, {6.0, 1.2, -0.4}},
                                                 {512, {4.5, 0.3, 0.8}},
                                                 {64, {7.0, -0.6, -0.7}},
                                                 {301, {5.5, 0.9, 0.2}}};
  const std::vector<std::vector<int>> orders = {
      {907, 13, 512, 64, 301}, {301, 64, 512, 13, 907}, {64, 907, 301, 13, 512}};
  for (const auto& ids : orders) {
    ekf_vio::SchmidtMsckf::Params params;
    params.max_landmarks = 2;
    NoiseFreeRig rig(params);
    rig.points = points;
    for (int frame = 0; frame < 4; ++frame) {
      rig.predict();
      rig.filter.update(rig.observe(ids));
    }
    // All five tracks are equally long: the two smallest ids win, in order
    ASSERT_EQ(rig.filter.numLandmarks(), 2);
    EXPECT_LT((rig.filter.landmarkPosition(0) - points.at(13)).norm(), 1e-6);
    EXPECT_LT((rig.filter.landmarkPosition(1) - points.at(64)).norm(), 1e-6);
  }
}

// Cap 0 is the window-only filter: no landmark states ever, and the result is
// bit-identical between runs and for any order of the features in a frame.
TEST(SchmidtMsckfTest, ZeroLandmarkCapIsWindowOnlyAndReproducible) {
  const sim::SimConfig cfg;
  ekf_vio::SchmidtMsckf::Params params;
  params.max_landmarks = 0;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 7U);
  ekf_vio::SchmidtMsckf a(simu.camera(), params);
  ekf_vio::SchmidtMsckf b(simu.camera(), params);
  a.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-6);
  b.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-6);
  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  int accepted = 0;
  for (int k = 1; k <= 600; ++k) {
    const ekf_vio::ImuData imu = simu.imu(k * dt);
    a.predict(imu, dt);
    b.predict(imu, dt);
    if (k % 10 != 0) continue;
    auto features = simu.stereoFeatures(k * dt);
    a.update(features);
    std::ranges::reverse(features);
    b.update(features);

    ASSERT_EQ(a.numLandmarks(), 0);
    ASSERT_EQ(a.lastStats().landmarks_promoted, 0);
    ASSERT_EQ(a.lastStats().landmark_obs, 0);
    ASSERT_EQ(a.covariance().rows(), ERR_DIM + (6 * a.numClones()));
    accepted += a.lastStats().tracks_accepted;

    ASSERT_EQ(a.covariance().rows(), b.covariance().rows());
    ASSERT_TRUE((a.covariance().array() == b.covariance().array()).all()) << "k=" << k;
    ASSERT_TRUE((a.state().T_wb.matrix().array() == b.state().T_wb.matrix().array()).all());
    for (int i = 0; i < a.numClones(); ++i) {
      ASSERT_TRUE((a.clonePose(i).matrix().array() == b.clonePose(i).matrix().array()).all());
    }
  }
  EXPECT_GT(accepted, 0);  // the window itself did produce updates
}

// Losing the middle one of three landmarks deletes its 3 rows and columns of P
// and shifts the index of the last one.  update() also clones, updates and
// drops a pair of ordinary frames, so the expected P goes through the same steps here,
// with the update written as a dense Schmidt update.
TEST(SchmidtMsckfTest, RemovingMiddleLandmarkKeepsTheOthersConsistent) {
  ekf_vio::SchmidtMsckf::Params params;
  params.min_update_tracks = 0;  // the update under test has two landmark observations
  NoiseFreeRig rig(params);
  rig.points = {{10, {5.0, -1.0, 0.5}}, {20, {6.0, 1.2, -0.4}}, {30, {4.5, 0.3, 0.8}}};
  for (int frame = 0; frame < 4; ++frame) {
    rig.predict();
    rig.filter.update(rig.observe({10, 20, 30}));
  }
  ASSERT_EQ(rig.filter.numLandmarks(), 3);
  ASSERT_EQ(rig.filter.numClones(), 4);  // keyframe 0, frame 1 waiting, frames 2 and 3
  const Eigen::Vector3d p_first = rig.filter.landmarkPosition(0);
  const Eigen::Vector3d p_last = rig.filter.landmarkPosition(2);
  EXPECT_LT((rig.filter.landmarkPosition(1) - rig.points.at(20)).norm(), 1e-6);

  rig.predict();
  const Eigen::MatrixXd P0 = rig.filter.covariance();
  const Sophus::SE3d T_new = rig.filter.state().T_wb;
  const auto features = rig.observe({10, 30});  // 20 is lost
  rig.filter.update(features);

  ASSERT_EQ(rig.filter.numLandmarks(), 2);
  EXPECT_EQ(rig.filter.lastStats().landmarks_removed, 1);
  EXPECT_EQ(rig.filter.lastStats().landmark_obs_accepted, 2);
  EXPECT_TRUE((rig.filter.landmarkPosition(0).array() == p_first.array()).all());
  EXPECT_TRUE((rig.filter.landmarkPosition(1).array() == p_last.array()).all());

  // Expected P.  Before: [IMU 18 | 4 clones 24 | 3 landmarks 9] = 51
  ASSERT_EQ(P0.rows(), 51);
  Eigen::MatrixXd T = Eigen::MatrixXd::Zero(57, 51);  // stochastic cloning at 42
  T.topLeftCorner(42, 42).setIdentity();
  T.block<3, 3>(42, 0).setIdentity();
  T.block<3, 3>(45, 6).setIdentity();
  T.bottomRightCorner(9, 9).setIdentity();
  // Landmarks start at 48; drop the middle one (51..53)
  Eigen::MatrixXd P = withoutBlock(T * P0 * T.transpose(), 51, 3);
  const Eigen::MatrixXd P_LL = P.bottomRightCorner(6, 6);

  // 4 rows per landmark observation: [u_l, v_l, u_r, v_r]
  const ekf_vio::StereoRig srig = ekf_vio::StereoRig::rectified(
      rig.cam.fx, rig.cam.fy, rig.cam.cx, rig.cam.cy, rig.cam.baseline, rig.cam.T_cam_imu);
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(8, 54);
  Eigen::VectorXd r(8);
  for (Eigen::Index j = 0; j < 2; ++j) {
    const auto& f = features[static_cast<std::size_t>(j)];
    Eigen::VectorXd rj;
    Eigen::MatrixXd Hp;
    Eigen::MatrixXd Hf;
    const Eigen::Vector3d& pj = j == 0 ? p_first : p_last;
    ASSERT_TRUE(msckf::linearizeRig(srig, T_new, pj, T_new, pj,
                                    Eigen::Vector4d(f.u_l, f.v_l, f.u_r, f.v_r), true, rj, Hp, Hf,
                                    nullptr));
    H.block<4, 6>(4 * j, 42) = Hp;
    H.block<4, 3>(4 * j, 48 + (3 * j)) = Hf;
    r.segment<4>(4 * j) = rj;
  }
  Eigen::VectorXd dx;
  ASSERT_TRUE(msckf::schmidtUpdate(P, 48, 0, H, r, params.sigma_pixel * params.sigma_pixel, dx));
  P = withoutBlock(P, ERR_DIM + 6, 12);  // frames 1 and 2 leave, keyframe 0 stays

  const Eigen::MatrixXd& P_est = rig.filter.covariance();
  ASSERT_EQ(P_est.rows(), P.rows());
  EXPECT_LT((P_est - P).cwiseAbs().maxCoeff(), 1e-12 * P.cwiseAbs().maxCoeff());
  // The surviving landmark block is never updated, so it must be bit-identical
  EXPECT_TRUE((P_est.bottomRightCorner(6, 6).array() == P_LL.array()).all());

  // The index map still points at the right landmarks
  rig.predict();
  rig.filter.update(rig.observe({30, 10}));
  EXPECT_EQ(rig.filter.numLandmarks(), 2);
  EXPECT_EQ(rig.filter.lastStats().landmark_obs_accepted, 2);
  EXPECT_EQ(rig.filter.lastStats().landmarks_removed, 0);
}

TEST(SchmidtMsckfTest, AccessorsCheckBounds) {
  ekf_vio::SchmidtMsckf filter(sim::defaultCamera(), {});
  filter.initialize(ekf_vio::ImuState{}, ImuMat::Identity() * 1e-6);
  EXPECT_THROW((void)filter.clonePose(0), std::out_of_range);
  EXPECT_THROW((void)filter.landmarkPosition(0), std::out_of_range);
  filter.update({});
  EXPECT_NO_THROW((void)filter.clonePose(0));
  EXPECT_THROW((void)filter.clonePose(1), std::out_of_range);
  EXPECT_THROW((void)filter.clonePose(-1), std::out_of_range);
}

// Per-track and per-landmark diagnostics agree with UpdateStats, and enabling them leaves the
// estimate bit-identical.
TEST(SchmidtMsckfTest, DiagnosticsMatchStatsAndDoNotChangeEstimate) {
  using Filter = ekf_vio::SchmidtMsckf;
  const sim::SimConfig cfg;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 9U);
  const Filter::Params params;
  Filter plain(simu.camera(), params);
  Filter traced(simu.camera(), params);
  traced.setDiagnostics(true);
  plain.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-6);
  traced.initialize(simu.truth(0.0), ImuMat::Identity() * 1e-6);

  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  int accepted_total = 0;
  int rejected_total = 0;
  int landmarks_accepted_total = 0;
  int landmarks_rejected_total = 0;
  for (int k = 1; k <= 600; ++k) {
    const auto imu = simu.imu(k * dt);
    plain.predict(imu, dt);
    traced.predict(imu, dt);
    if (k % 10 != 0) continue;
    auto features = simu.stereoFeatures(k * dt);
    // Every tenth feature jumps in one frame, so that some tracks fail
    if (k == 300) {
      for (std::size_t i = 0; i < features.size(); i += 10)
        features[i].u_l += 25.0;
    }
    plain.update(features);
    traced.update(features);

    const auto& s = traced.lastStats();
    int accepted = 0;
    int too_short = 0;
    int untriangulated = 0;
    int promoted = 0;
    double nis = 0.0;
    int dof = 0;
    for (const auto& d : traced.lastDiagnostics()) {
      too_short += static_cast<int>(d.outcome == Filter::TrackOutcome::kTooShort);
      untriangulated += static_cast<int>(d.outcome == Filter::TrackOutcome::kTriangulationFailed);
      promoted += static_cast<int>(d.promoted);
      if (d.outcome == Filter::TrackOutcome::kAccepted) {
        ++accepted;
        nis += d.gamma;
        dof += d.dof;
      }
    }
    int landmarks_accepted = 0;
    for (const auto& d : traced.lastLandmarkDiagnostics()) {
      if (d.outcome == Filter::LandmarkOutcome::kAccepted) {
        ++landmarks_accepted;
        nis += d.gamma;
        dof += 4;
      }
    }
    const int landmark_obs = static_cast<int>(traced.lastLandmarkDiagnostics().size());
    EXPECT_EQ(landmark_obs, s.landmark_obs);
    EXPECT_EQ(landmarks_accepted, s.landmark_obs_accepted);
    EXPECT_EQ(promoted, s.landmarks_promoted);
    landmarks_accepted_total += landmarks_accepted;
    landmarks_rejected_total += landmark_obs - landmarks_accepted;
    const int processed = static_cast<int>(traced.lastDiagnostics().size()) - too_short;
    EXPECT_EQ(processed, s.tracks_processed);
    EXPECT_EQ(processed - untriangulated, s.tracks_triangulated);
    EXPECT_EQ(accepted, s.tracks_accepted);
    EXPECT_DOUBLE_EQ(nis, s.nis_sum);
    EXPECT_EQ(dof, s.nis_dof);
    accepted_total += accepted;
    rejected_total += processed - accepted;
  }
  EXPECT_GT(accepted_total, 0);
  EXPECT_GT(rejected_total, 0);
  EXPECT_GT(landmarks_accepted_total, 0);
  EXPECT_GT(landmarks_rejected_total, 0);
  EXPECT_TRUE(plain.lastDiagnostics().empty());
  EXPECT_TRUE(plain.lastLandmarkDiagnostics().empty());
  EXPECT_EQ((plain.covariance() - traced.covariance()).cwiseAbs().maxCoeff(), 0.0);
  EXPECT_EQ((plain.state().T_wb.matrix() - traced.state().T_wb.matrix()).cwiseAbs().maxCoeff(),
            0.0);
}

// Start with a huge yaw uncertainty, P0 = P_small + s² N Nᵀ, where N is the
// unobservable yaw direction at x0.  Relative stereo-inertial measurements say
// nothing about global yaw, so its variance must never fall below s².  With
// Jacobians at the latest estimates it does: that is the false information
// first-estimates Jacobians remove.
TEST(SchmidtMsckfTest, FirstEstimatesJacobiansAddNoYawInformation) {
  constexpr double s2 = 0.25;  // (0.5 rad)²
  double min_ratio = 1e9;
  const sim::SimConfig cfg;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 21U);
  const ekf_vio::SchmidtMsckf::Params params;
  ekf_vio::SchmidtMsckf filter(simu.camera(), params);
  const ekf_vio::ImuState x0 = simu.truth(0.0);
  const Eigen::Vector3d g = Eigen::Vector3d::UnitZ();
  ImuVec N = ImuVec::Zero();
  N.segment<3>(0) = g.cross(x0.T_wb.translation());
  N.segment<3>(3) = g.cross(x0.v);
  N.segment<3>(6) = x0.T_wb.rotationMatrix().transpose() * g;
  filter.initialize(x0, ImuMat(ImuMat::Identity() * 1e-6 + s2 * N * N.transpose()));

  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  for (int k = 1; k <= 1000; ++k) {
    filter.predict(simu.imu(k * dt), dt);
    if (k % 10 != 0) continue;
    filter.update(simu.stereoFeatures(k * dt));
    const Eigen::Vector3d g_b = filter.state().T_wb.rotationMatrix().transpose() * g;
    const double yaw_var = g_b.dot(filter.imuCovariance().block<3, 3>(6, 6) * g_b);
    min_ratio = std::min(min_ratio, yaw_var / s2);
  }
  EXPECT_GT(filter.numLandmarks(), 0);
  RecordProperty("min_yaw_var_ratio", std::to_string(min_ratio));
  EXPECT_GT(min_ratio, 0.999);  // 0.001 with Jacobians at the latest estimates
}

// The same property over the full state, after clones were marginalised and
// landmarks promoted.  Filters a and b start with P0 and P0 + s² n nᵀ, with n
// the yaw direction at x0.  If Φ N = N' and H N = 0 hold everywhere, the extra
// term never enters a gain: both filters make the same estimates, and P_b − P_a
// stays s² n nᵀ with n the yaw direction of the IMU, clones and landmarks at
// their first estimates.
TEST(SchmidtMsckfTest, FirstEstimatesJacobiansKeepYawDirectionOfFullState) {
  constexpr double s2 = 0.25;
  const Eigen::Vector3d g = Eigen::Vector3d::UnitZ();
  const sim::SimConfig cfg;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), 33U);
  const ekf_vio::SchmidtMsckf::Params params;
  ekf_vio::SchmidtMsckf a(simu.camera(), params);
  ekf_vio::SchmidtMsckf b(simu.camera(), params);
  const ekf_vio::ImuState x0 = simu.truth(0.0);
  ImuVec n0 = ImuVec::Zero();
  n0.segment<3>(0) = g.cross(x0.T_wb.translation());
  n0.segment<3>(3) = g.cross(x0.v);
  n0.segment<3>(6) = x0.T_wb.rotationMatrix().transpose() * g;
  const ImuMat P0 = ImuMat::Identity() * 1e-6;
  a.initialize(x0, P0);
  b.initialize(x0, ImuMat(P0 + s2 * n0 * n0.transpose()));

  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  for (int k = 1; k <= 600; ++k) {
    const ekf_vio::ImuData imu = simu.imu(k * dt);
    a.predict(imu, dt);
    b.predict(imu, dt);
    if (k % 10 != 0) continue;
    const auto features = simu.stereoFeatures(k * dt);
    a.update(features);
    b.update(features);
  }
  const double state_diff = (a.state().T_wb.inverse() * b.state().T_wb).log().norm();
  EXPECT_LT(state_diff, 1e-8);
  ASSERT_EQ(a.covariance().rows(), b.covariance().rows());
  ASSERT_EQ(a.numKeyframes(), params.max_keyframes);
  ASSERT_GT(a.numLandmarks(), 0);

  // D = n nᵀ with n the yaw column of N at the first estimates, exactly: the
  // first estimates are what Φ and H are evaluated at (see FirstEstimateContractTest).
  const Eigen::MatrixXd D = (b.covariance() - a.covariance()) / s2;
  const Eigen::VectorXd n =
      ekf_vio::SchmidtMsckf::unobservableDirections(a.linearizationView()).col(3);
  ASSERT_EQ(n.size(), D.rows());
  // Relative to the largest entry: the difference of two covariances loses digits
  const Eigen::MatrixXd nnt = n * n.transpose();
  const double err = (D - nnt).cwiseAbs().maxCoeff() / nnt.cwiseAbs().maxCoeff();
  RecordProperty("max_rel_err", sci(err));
  EXPECT_LT(err, 1e-8);
}

// ==========================================================================
// First-estimate contract, checked exactly at every step (see the table in
// schmidt_msckf.hpp).  With N(x̄) the unobservable directions at the first
// estimates over the full state:
//   predict, clone, promotion, removal:  ‖M N(x̄_before) − N(x̄_after)‖ < 1e-9
//   update:                              ‖h_i N(x̄)‖ < 1e-9 ‖h_i‖ for each row h_i of H
// The negative controls evaluate N with one block's first estimate replaced by
// its current value; the same check must then fail, so the test can tell.
// ==========================================================================
namespace {

using Step = ekf_vio::SchmidtMsckf::LinearizationStep;
using View = ekf_vio::SchmidtMsckf::LinearizationView;
using Block = ekf_vio::SchmidtMsckf::StateBlock;

// Which first estimate a negative control replaces by the current value
enum class Swap : std::uint8_t { kNone, kImu, kClones, kLandmarks };

View swapped(View v, Swap swap) {
  switch (swap) {
    case Swap::kNone:
      break;
    case Swap::kImu:
      v.imu.first = v.imu.value;
      break;
    case Swap::kClones:
      for (auto& c : v.clones)
        c.first = c.value;
      break;
    case Swap::kLandmarks:
      for (auto& l : v.landmarks)
        l.first = l.value;
      break;
  }
  return v;
}

// Violation of the contract by one step.  For an update, row by row relative to the row,
// max_i ‖h_i N‖ / max(‖h_i‖, 10⁻³ max_j ‖h_j‖), so one bad row is not diluted by the others.
// The floor is needed because H N = 0 makes H rank deficient by up to 4, so the QR
// compression of the track rows leaves rows that are pure round-off (‖h_i‖ ≈ 10⁻¹⁵ ‖H‖);
// relative to their own norm those rows give O(1) for any H.
constexpr double kRowFloor = 1e-3;
double violation(const Step& s, Swap swap) {
  const Eigen::MatrixXd N0 = ekf_vio::SchmidtMsckf::unobservableDirections(swapped(s.before, swap));
  if (s.kind == Step::Kind::kUpdate) {
    const Eigen::MatrixXd HN = s.M * N0;
    const double floor = kRowFloor * s.M.rowwise().norm().maxCoeff();
    double worst = 0.0;
    for (Eigen::Index i = 0; i < s.M.rows(); ++i)
      worst = std::max(worst, HN.row(i).norm() / std::max(s.M.row(i).norm(), floor));
    return worst;
  }
  const Eigen::MatrixXd N1 = ekf_vio::SchmidtMsckf::unobservableDirections(swapped(s.after, swap));
  return (s.M * N0 - N1).norm();
}

struct ContractRun {
  std::map<Step::Kind, double> worst;  // largest violation per kind
  std::map<Swap, double> worst_swapped;
  int steps = 0, updates = 0, keyframes_left = 0, promotions = 0, landmarks_removed = 0;
  int pair_tracks = 0, gate_rejections = 0, max_dim = 0;
  int layout_mismatches = 0;  // view dimension ≠ the matrix of the step or ≠ P
};

// A simulated run with the recorder on.  Every step is checked as it happens,
// so the run needs no memory for the matrices.
// The truth of a simulator run, for the diagnostic switches
ekf_vio::SchmidtMsckf::Truth simTruth(const sim::VioSimulator& simu) {
  return {.imu = [&simu](double t) { return simu.truth(t); },
          .point = [&simu](int id) -> std::optional<Eigen::Vector3d> {
            return simu.landmarks().at(static_cast<std::size_t>(id));
          }};
}

ContractRun runContract(const ekf_vio::SchmidtMsckf::Params& params, unsigned seed, double duration,
                        ekf_vio::SchmidtMsckf::JacobianPoint jacobians =
                            ekf_vio::SchmidtMsckf::JacobianPoint::kFirstEstimates) {
  ContractRun out;
  sim::SimConfig cfg;
  cfg.duration = duration;
  sim::VioSimulator simu(cfg, sim::defaultCamera(), seed);
  ekf_vio::SchmidtMsckf filter(simu.camera(), params);
  filter.setDiagnosticJacobians(jacobians, simTruth(simu));
  filter.setDiagnostics(true);
  filter.setLinearizationRecorder([&](const Step& s) {
    ++out.steps;
    out.max_dim = std::max(out.max_dim, static_cast<int>(s.after.dim()));
    // A block missing from the view (kStateLayout, LinearizationView::dim) would give N the
    // wrong rows without failing to compile; the dimensions catch it.
    if (s.M.cols() != s.before.dim()) ++out.layout_mismatches;
    if (s.kind != Step::Kind::kUpdate && s.M.rows() != s.after.dim()) ++out.layout_mismatches;
    double& w = out.worst[s.kind];
    w = std::max(w, violation(s, Swap::kNone));
    for (const Swap swap : {Swap::kImu, Swap::kClones, Swap::kLandmarks}) {
      double& ws = out.worst_swapped[swap];
      ws = std::max(ws, violation(s, swap));
    }
    if (s.kind == Step::Kind::kUpdate) ++out.updates;
    if (s.kind == Step::Kind::kRemove && s.block == Block::kClone && s.keyframe)
      ++out.keyframes_left;
    if (s.kind == Step::Kind::kRemove && s.block == Block::kLandmark) ++out.landmarks_removed;
    if (s.kind == Step::Kind::kAugment && s.block == Block::kLandmark) ++out.promotions;
  });
  ImuMat P0 = ImuMat::Identity() * 1e-6;
  P0.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-4;  // corrections, so x̂ ≠ x̄
  filter.initialize(simu.truth(0.0), P0);

  const double dt = simu.imuDt();
  const int steps = static_cast<int>(duration / dt);
  (void)simu.imu(0.0);
  for (int k = 1; k <= steps; ++k) {
    filter.predict(simu.imu(k * dt), dt);
    if (filter.linearizationView().dim() != filter.covariance().rows()) ++out.layout_mismatches;
    if (k % 10 != 0) continue;
    filter.update(simu.stereoFeatures(k * dt));
    if (filter.linearizationView().dim() != filter.covariance().rows()) ++out.layout_mismatches;
    out.pair_tracks += filter.lastStats().pair_tracks_accepted;
    for (const auto& d : filter.lastLandmarkDiagnostics()) {
      if (d.outcome == ekf_vio::SchmidtMsckf::LandmarkOutcome::kGateRejected) ++out.gate_rejections;
    }
    for (const auto& d : filter.lastDiagnostics()) {
      if (d.outcome == ekf_vio::SchmidtMsckf::TrackOutcome::kGateRejected) ++out.gate_rejections;
    }
  }
  return out;
}

void expectContract(const ContractRun& run) {
  // The run covers every kind of step the contract has to hold through
  EXPECT_GT(run.updates, 100);
  EXPECT_GT(run.keyframes_left, 0);
  EXPECT_GT(run.promotions, 0);
  EXPECT_GT(run.landmarks_removed, 0);
  EXPECT_GT(run.pair_tracks, 0);
  EXPECT_GT(run.gate_rejections, 0);
  EXPECT_EQ(run.layout_mismatches, 0);
  for (const auto kind :
       {Step::Kind::kPredict, Step::Kind::kAugment, Step::Kind::kUpdate, Step::Kind::kRemove}) {
    ASSERT_TRUE(run.worst.contains(kind));
    EXPECT_LT(run.worst.at(kind), 1e-9) << "step kind " << static_cast<int>(kind);
    ::testing::Test::RecordProperty("worst_" + std::to_string(static_cast<int>(kind)),
                                    sci(run.worst.at(kind)));
  }
  // Negative controls: one block at its current value breaks the contract by far more
  for (const auto& [swap, w] : run.worst_swapped) {
    EXPECT_GT(w, 1e-6) << "swap " << static_cast<int>(swap);
    ::testing::Test::RecordProperty("swapped_" + std::to_string(static_cast<int>(swap)), sci(w));
  }
}

}  // namespace

TEST(FirstEstimateContractTest, HoldsAtEveryStep) {
  ekf_vio::SchmidtMsckf::Params params;
  params.gate_rms_px = 1.5;  // a second gate on the way
  const ContractRun run = runContract(params, 7U, 20.0);
  expectContract(run);
}

// The calibration and IMU intrinsics states have zero rows in N and no first estimate; the
// time offset enters the clone rows.  The contract must hold with all of them in P, in both
// modes.
TEST(FirstEstimateContractTest, HoldsWithCalibrationAndImuIntrinsics) {
  for (const auto mode :
       {ekf_vio::SchmidtMsckf::CalibMode::kEstimate, ekf_vio::SchmidtMsckf::CalibMode::kConsider}) {
    ekf_vio::SchmidtMsckf::Params params;
    auto& c = params.calibration;
    c.imu_extrinsics = c.stereo_extrinsics = c.time_offset = c.intrinsics = c.imu_intrinsics = mode;
    const ContractRun run = runContract(params, 8U, 20.0);
    EXPECT_GT(run.max_dim, ERR_DIM + ekf_vio::IMU_INTRINSICS_DIM + msckf::kCalibDim);
    expectContract(run);
  }
}

// The view itself: N has the documented rows, and zero rows where the contract says so
TEST(FirstEstimateContractTest, UnobservableDirectionsFollowTheTable) {
  View v;
  v.imu.first.T_wb = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.3)),
                                  Eigen::Vector3d(1.0, 2.0, 3.0));
  v.imu.first.v = Eigen::Vector3d(0.5, -0.1, 0.2);
  v.imu_intrinsics_dim = ekf_vio::IMU_INTRINSICS_DIM;
  v.calib_dim = msckf::kCalibDim;
  const Sophus::SE3d T_c(Sophus::SO3d::exp(Eigen::Vector3d(-0.3, 0.1, 1.0)),
                         Eigen::Vector3d(-1.0, 0.5, 2.0));
  v.clones.push_back({.value = Sophus::SE3d(), .first = T_c});
  v.landmarks.push_back(
      {.value = Eigen::Vector3d::Zero(), .first = Eigen::Vector3d(4.0, 5.0, 6.0)});
  const Eigen::MatrixXd N = ekf_vio::SchmidtMsckf::unobservableDirections(v);
  ASSERT_EQ(N.rows(), v.dim());
  const Eigen::Vector3d g = Eigen::Vector3d::UnitZ();
  EXPECT_TRUE(N.block(0, 0, 3, 3).isIdentity());
  EXPECT_TRUE(N.block(0, 3, 3, 1).isApprox(g.cross(v.imu.first.T_wb.translation())));
  EXPECT_TRUE(N.block(3, 3, 3, 1).isApprox(g.cross(v.imu.first.v)));
  EXPECT_TRUE(N.block(6, 3, 3, 1).isApprox(v.imu.first.T_wb.rotationMatrix().transpose() * g));
  const Eigen::Index fixed = ERR_DIM + ekf_vio::IMU_INTRINSICS_DIM + msckf::kCalibDim;
  EXPECT_TRUE(N.middleRows(9, fixed - 9).isZero());  // biases, scale, intrinsics, calibration
  EXPECT_TRUE(N.block(fixed, 3, 3, 1).isApprox(g.cross(T_c.translation())));
  EXPECT_TRUE(N.block(fixed + 3, 3, 3, 1).isApprox(T_c.rotationMatrix().transpose() * g));
  EXPECT_TRUE(N.block(fixed + 3, 0, 3, 3).isZero());
  EXPECT_TRUE(N.block(fixed + 6, 3, 3, 1).isApprox(g.cross(Eigen::Vector3d(4.0, 5.0, 6.0))));
}

// ==========================================================================
// Cost of the first estimates (FEJ++ phase 2): diagnostics and the two
// diagnostic Jacobian switches
// ==========================================================================

// The diagnostics only read the state: the estimate is bit for bit the same
TEST(FejCostTest, DiagnosticsDoNotChangeTheEstimate) {
  const auto run = [](bool diagnostics) {
    const sim::SimConfig cfg;
    sim::VioSimulator simu(cfg, sim::defaultCamera(), 5U);
    ekf_vio::SchmidtMsckf filter(simu.camera(), ekf_vio::SchmidtMsckf::Params{});
    if (diagnostics) {
      filter.setFejDiagnostics(true);
      filter.setDiagnosticJacobians(ekf_vio::SchmidtMsckf::JacobianPoint::kFirstEstimates,
                                    simTruth(simu));
    }
    ImuMat P0 = ImuMat::Identity() * 1e-6;
    P0.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-4;
    filter.initialize(simu.truth(0.0), P0);
    const double dt = simu.imuDt();
    (void)simu.imu(0.0);
    double rho = 0.0;
    for (int k = 1; k <= 2000; ++k) {
      filter.predict(simu.imu(k * dt), dt);
      if (k % 10 != 0) continue;
      filter.update(simu.stereoFeatures(k * dt));
      rho = std::max(rho, filter.lastFejStats().rhoTrack());
    }
    return std::make_tuple(filter.state().T_wb, Eigen::MatrixXd(filter.covariance()), rho);
  };
  const auto [T_off, P_off, rho_off] = run(false);
  const auto [T_on, P_on, rho_on] = run(true);
  EXPECT_EQ(T_off.matrix(), T_on.matrix());
  EXPECT_EQ(P_off, P_on);
  EXPECT_EQ(rho_off, 0.0);
  EXPECT_GT(rho_on, 0.0);
}

// Without a gap between estimate and first estimate, ΔH = 0: no cost.  The noise-free rig
// stays at the truth, so no update moves a state.
TEST(FejCostTest, NoGapNoCost) {
  const ekf_vio::SchmidtMsckf::Params params;
  NoiseFreeRig rig(params);
  rig.filter.setFejDiagnostics(true);
  for (int i = -20; i <= 20; ++i) {
    for (int j = 0; j < 4; ++j)
      rig.points[((i + 20) * 4) + j] = Eigen::Vector3d(4.0, 0.3 * i, -0.6 + (0.4 * j));
  }
  int rows = 0;
  for (int f = 0; f < 30; ++f) {
    rig.predict();
    rig.filter.update(rig.observe(rig.visible()));
    const auto& s = rig.filter.lastFejStats();
    rows += s.track_rows + s.landmark_rows;
    EXPECT_LT(s.rhoTrack(), 1e-20);
    EXPECT_LT(s.rhoLandmark(), 1e-20);
    for (const auto& c : s.clones) {
      EXPECT_LT(c.gap_p, 1e-9);
      EXPECT_LT(c.gap_theta, 1e-9);
    }
  }
  EXPECT_GT(rows, 0);
}

// The latest-estimate switch gives up the contract: its update rows see the yaw direction
// (H N ≠ 0), which is the false information first estimates remove.  The true-state Jacobians
// are not at the first estimates either.
TEST(FejCostTest, DiagnosticSwitchesBreakTheContract) {
  const ekf_vio::SchmidtMsckf::Params params;
  for (const auto point : {ekf_vio::SchmidtMsckf::JacobianPoint::kLatest,
                           ekf_vio::SchmidtMsckf::JacobianPoint::kTruth}) {
    const ContractRun run = runContract(params, 7U, 10.0, point);
    EXPECT_GT(run.worst.at(Step::Kind::kUpdate), 1e-6) << static_cast<int>(point);
  }
}

// The yaw test of the first estimates, with the latest-estimate switch: the yaw variance falls
// far below its prior, so the switch really removes the protection.
TEST(FejCostTest, LatestJacobiansAddYawInformation) {
  constexpr double s2 = 0.25;
  double min_ratio = 1e9;
  sim::VioSimulator simu(sim::SimConfig{}, sim::defaultCamera(), 21U);
  ekf_vio::SchmidtMsckf filter(simu.camera(), ekf_vio::SchmidtMsckf::Params{});
  filter.setDiagnosticJacobians(ekf_vio::SchmidtMsckf::JacobianPoint::kLatest);
  const ekf_vio::ImuState x0 = simu.truth(0.0);
  const Eigen::Vector3d g = Eigen::Vector3d::UnitZ();
  ImuVec N = ImuVec::Zero();
  N.segment<3>(0) = g.cross(x0.T_wb.translation());
  N.segment<3>(3) = g.cross(x0.v);
  N.segment<3>(6) = x0.T_wb.rotationMatrix().transpose() * g;
  filter.initialize(x0, ImuMat(ImuMat::Identity() * 1e-6 + s2 * N * N.transpose()));
  const double dt = simu.imuDt();
  (void)simu.imu(0.0);
  for (int k = 1; k <= 1000; ++k) {
    filter.predict(simu.imu(k * dt), dt);
    if (k % 10 != 0) continue;
    filter.update(simu.stereoFeatures(k * dt));
    const Eigen::Vector3d g_b = filter.state().T_wb.rotationMatrix().transpose() * g;
    min_ratio = std::min(min_ratio, g_b.dot(filter.imuCovariance().block<3, 3>(6, 6) * g_b) / s2);
  }
  RecordProperty("min_yaw_var_ratio", sci(min_ratio));
  EXPECT_LT(min_ratio, 0.1);
}

TEST(FejCostTest, TrueJacobiansNeedATruth) {
  ekf_vio::SchmidtMsckf filter(sim::defaultCamera(), ekf_vio::SchmidtMsckf::Params{});
  EXPECT_THROW(filter.setDiagnosticJacobians(ekf_vio::SchmidtMsckf::JacobianPoint::kTruth),
               std::invalid_argument);
}
