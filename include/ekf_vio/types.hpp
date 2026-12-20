// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <limits>

namespace ekf_vio {

// ---------------------------------------------------------------------------
// State vector layout (19-dimensional):
//   [0:2]   position       p  (world frame)
//   [3:5]   velocity       v  (world frame)
//   [6:9]   quaternion     q  (world←body, stored as [qx,qy,qz,qw])
//   [10:12] gyro bias      b_g (body frame)
//   [13:15] accel bias     b_a (body frame)
//   [16:18] gyro scale     s_g (per axis): ω = (1 + s_g) ∘ (ω_meas − b_g)
//
// Error-state / covariance is 18-dimensional (quaternion error = 3D rotation
// vector via the "boxplus" convention, so we lose 1 DOF):
//   [0:2]   δp, [3:5] δv, [6:8] δθ, [9:11] δb_g, [12:14] δb_a, [15:17] δs_g
// ---------------------------------------------------------------------------

constexpr int STATE_DIM = 19;  // full state
constexpr int ERR_DIM = 18;    // error-state (covariance lives here)

using ImuMat = Eigen::Matrix<double, ERR_DIM, ERR_DIM>;
using ImuVec = Eigen::Matrix<double, ERR_DIM, 1>;

// Nominal IMU navigation state (the covariance lives in the estimator)
struct ImuState {
  Sophus::SE3d T_wb;                              // pose: world←body
  Eigen::Vector3d v = Eigen::Vector3d::Zero();    // velocity
  Eigen::Vector3d b_g = Eigen::Vector3d::Zero();  // gyro bias
  Eigen::Vector3d b_a = Eigen::Vector3d::Zero();  // accel bias
  Eigen::Vector3d s_g = Eigen::Vector3d::Zero();  // gyro scale correction
  // IMU intrinsics (sensor model stage 4), zero = the model above.  With
  //   D_g = diag(s_g) + offdiag(m_g),  m_g = (d12, d13, d21, d23, d31, d32)
  //   D_a lower triangular,             d_a = (d11, d21, d22, d31, d32, d33)
  // the corrected readings are ω = (I + D_g)(ω_meas − b_g), a = (I + D_a)(a_meas − b_a − ΔT k_a),
  // with ΔT the IMU temperature change since the first reading [K] (0 without a temperature)
  // and k_a the accelerometer bias temperature slope [m/s²/K].
  // Their error states live in the estimator (SchmidtMsckf), not in the 18-dim IMU block.
  Eigen::Matrix<double, 6, 1> m_g = Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> d_a = Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Vector3d k_a = Eigen::Vector3d::Zero();
};

constexpr int IMU_INTRINSICS_DIM = 15;  // [δm_g (6), δd_a (6), δk_a (3)]
using ImuGamma = Eigen::Matrix<double, ERR_DIM, IMU_INTRINSICS_DIM>;

// IMU measurement bundle
struct ImuData {
  double timestamp;
  Eigen::Vector3d gyro;   // rad/s
  Eigen::Vector3d accel;  // m/s²
  // IMU temperature [°C]; NaN when the dataset has none (the temperature term is then off)
  double temperature = std::numeric_limits<double>::quiet_NaN();
};

// A triangulated stereo feature (left-camera frame)
struct Feature {
  int id;
  double u_l, v_l;      // left  pixel
  double u_r, v_r;      // right pixel
  Eigen::Vector3d p_c;  // 3-D point in left-camera frame (after triangulation)
  bool stereo = true;   // false: seen by the left camera only, u_r and v_r unused
};

// Camera intrinsics & stereo extrinsics
struct StereoCamera {
  double fx, fy, cx, cy;   // left camera intrinsics
  double baseline;         // metres (stereo baseline along camera X)
  Sophus::SE3d T_cam_imu;  // T_{cam←imu}
};

// Default gravity magnitude; a config can set its own (imu.gravity, TUM-VI 9.8077)
constexpr double GRAVITY = 9.81;

}  // namespace ekf_vio
