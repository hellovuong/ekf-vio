// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "analysis_log.hpp"

#include "ekf_vio/logging.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <iomanip>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ekf_vio {

namespace {

// Prefix of the names of a camera unit: none for the first, "u1_" for the second, ...
std::string unitPrefix(std::size_t unit) {
  return unit == 0 ? "" : fmt::format("u{}_", unit);
}

// Names of the calibration states in the order of the filter
std::vector<std::string> calibrationNames(const msckf::CalibLayout& layout) {
  std::vector<std::string> names(static_cast<std::size_t>(layout.dim));
  if (names.empty()) return names;
  names[static_cast<std::size_t>(layout.td)] = "t_d";
  for (std::size_t i = 0; i < layout.units.size(); ++i) {
    const auto set = [&](int start, const std::vector<std::string>& block) {
      if (start < 0) return;  // no right camera
      for (std::size_t k = 0; k < block.size(); ++k)
        names[static_cast<std::size_t>(start) + k] = unitPrefix(i) + block[k];
    };
    const auto& u = layout.units[i];
    set(u.theta_ci, {"th_ci_x", "th_ci_y", "th_ci_z"});
    set(u.p_ci, {"p_ci_x", "p_ci_y", "p_ci_z"});
    set(u.theta_s, {"th_s_x", "th_s_y", "th_s_z"});
    set(u.p_s, {"p_s_x", "p_s_y", "p_s_z"});
    set(u.xi0, {"fx0", "fy0", "cx0", "cy0", "k10", "k20", "k30", "k40"});
    set(u.xi1, {"fx1", "fy1", "cx1", "cy1", "k11", "k21", "k31", "k41"});
  }
  return names;
}
// IMU intrinsics: off-diagonal gyro (row, column), lower-triangular accelerometer, then the
// accelerometer bias temperature slope [m/s²/K]
constexpr std::array<const char*, IMU_INTRINSICS_DIM> kImuIntrinsicsNames = {
    "mg12", "mg13", "mg21", "mg23", "mg31", "mg32", "da11", "da21",
    "da22", "da31", "da32", "da33", "ka_x", "ka_y", "ka_z"};

// ",v0,v1,..."
template <typename Derived>
void appendRow(std::ostream& out, const Eigen::MatrixBase<Derived>& v) {
  for (const double x : v.reshaped())
    out << "," << x;
}

}  // namespace

AnalysisLog::AnalysisLog(const std::string& dir, const SchmidtMsckf& est) {
  std::filesystem::create_directories(dir);
  for (auto [file, name] : {std::pair{&state_, "/state.csv"}, {&tracks_, "/tracks.csv"}}) {
    file->open(dir + name);
    if (!*file) throw std::runtime_error("cannot write " + dir + name);
  }
  state_ << "# t,px,py,pz,qw,qx,qy,qz,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,sgx,sgy,sgz";
  for (int k = 0; k < ERR_DIM; ++k)
    state_ << ",P" << k;
  // Off-diagonal entries of the position and attitude blocks, for the full-block NEES
  state_ << ",P0_1,P0_2,P1_2,P6_7,P6_8,P7_8";
  // Calibration states: estimate minus prior mean, then the standard deviation
  const auto columns = [this](const auto& names) {
    for (const char* prefix : {",c_", ",sd_"}) {
      for (const auto& name : names)
        state_ << prefix << name;
    }
  };
  if (est.calibrationDim() > 0) columns(calibrationNames(est.calibrationLayout()));
  if (est.imuIntrinsicsDim() > 0) columns(kImuIntrinsicsNames);
  state_ << "\n";
  tracks_ << "# t,id,observations,outcome,rms_rejected,u,v,depth,rms,gamma,dof,promoted,"
             "ru_l,rv_l,ru_r,rv_r,shift_rejected,unit,x,y,z\n"
          << std::fixed;
}

void AnalysisLog::write(double t, const SchmidtMsckf& est) {
  writeState(t, est);
  writeTracks(t, est);
}

void AnalysisLog::writeState(double t, const SchmidtMsckf& est) {
  const ImuState& s = est.state();
  const auto& q = s.T_wb.unit_quaternion();
  state_ << std::fixed << std::setprecision(9) << t << std::setprecision(6);
  appendRow(state_, s.T_wb.translation());
  state_ << "," << q.w();
  appendRow(state_, q.vec());
  state_ << std::scientific << std::setprecision(6);
  for (const Eigen::Vector3d& v : {s.v, s.b_g, s.b_a, s.s_g})
    appendRow(state_, v);
  const ImuMat P = est.imuCovariance();
  appendRow(state_, P.diagonal());
  for (const auto& [i, j] : {std::pair{0, 1}, {0, 2}, {1, 2}, {6, 7}, {6, 8}, {7, 8}})
    state_ << "," << P(i, j);
  if (est.calibrationDim() > 0) {
    appendRow(state_, est.calibrationOffset());
    appendRow(state_, est.calibrationCovariance().diagonal().cwiseSqrt());
  }
  if (est.imuIntrinsicsDim() > 0) {
    appendRow(state_, s.m_g);
    appendRow(state_, s.d_a);
    appendRow(state_, s.k_a);
    appendRow(state_, est.imuIntrinsicsCovariance().diagonal().cwiseSqrt());
  }
  state_ << "\n";
}

void AnalysisLog::writeTracks(double t, const SchmidtMsckf& est) {
  for (const auto& d : est.lastDiagnostics()) {
    tracks_ << std::setprecision(4) << t << "," << d.feature_id << "," << d.observations << ","
            << int{std::to_underlying(d.outcome)} << "," << d.rms_rejected << ","
            << std::setprecision(2) << d.pixel.x() << "," << d.pixel.y() << ","
            << std::setprecision(3) << d.depth << "," << d.rms << "," << d.gamma << "," << d.dof
            << "," << d.promoted << "," << d.residual.x() << "," << d.residual.y() << ","
            << d.residual_right.x() << "," << d.residual_right.y() << "," << d.shift_rejected << ","
            << d.unit << "," << d.p_w.x() << "," << d.p_w.y() << "," << d.p_w.z() << "\n";
  }
}

StartEvaluationLog::StartEvaluationLog(const std::string& path) : out_(path) {
  if (!out_) throw std::runtime_error("cannot write " + path);
  out_ << "stamp,frames,vision_ok,imu_ok,status,landmarks,rms_px,variance_factor,"
          "chi2_per_dof,gravity_norm,tilt_sigma,velocity_sigma,qw,qx,qy,qz,vx,vy,vz,"
          "bgx,bgy,bgz,bax,bay,baz,solve_ms,fit_per_dof,decrement,vision_decrement";
  // Upper triangle of the (δv, δθ) block of P0, for a full consistency test
  for (int i = 3; i < 9; ++i) {
    for (int j = i; j < 9; ++j)
      out_ << fmt::format(",P{}{}", i, j);
  }
  out_ << "\n";
}

void StartEvaluationLog::write(const DynamicStart::Attempt& attempt, double solve_ms) {
  const auto& r = attempt.joint;
  const auto& q = r.x0.T_wb.unit_quaternion();
  out_ << fmt::format(
      "{:.6f},{},{},{},{},{},{:.4f},{:.4f},{:.4f},{:.5f},{:.6f},{:.6f},{:.8f},{:.8f},"
      "{:.8f},{:.8f},{:.6f},{:.6f},{:.6f},{:.7f},{:.7f},{:.7f},{:.6f},{:.6f},{:.6f},"
      "{:.2f},{:.5f},{:.3e},{:.3e}",
      attempt.stamp, attempt.frames, static_cast<int>(attempt.vision_ok),
      static_cast<int>(attempt.imu_ok && attempt.start_ok),
      attempt.start_ok ? std::to_underlying(r.status)
                       : 10 + std::to_underlying(attempt.init.status),
      attempt.vision.landmarks, r.pixel_rms, attempt.vision.variance_factor, r.imu_chi2_per_dof,
      attempt.init.gravity_norm, r.tilt_sigma, r.velocity_sigma, q.w(), q.x(), q.y(), q.z(),
      r.x0.v.x(), r.x0.v.y(), r.x0.v.z(), r.x0.b_g.x(), r.x0.b_g.y(), r.x0.b_g.z(), r.x0.b_a.x(),
      r.x0.b_a.y(), r.x0.b_a.z(), solve_ms, r.fit_per_dof, r.decrement, attempt.vision.decrement);
  for (int i = 3; i < 9; ++i) {
    for (int j = i; j < 9; ++j)
      out_ << fmt::format(",{:.6e}", r.P0(i, j));
  }
  out_ << "\n";
}

void writeCalibration(const std::string& path, const SchmidtMsckf& est) {
  std::ofstream f(path);
  const Eigen::VectorXd sd = est.calibrationCovariance().diagonal().cwiseSqrt();
  const Eigen::VectorXd off = est.calibrationOffset();
  const auto vec = [&](const Eigen::VectorXd& v) {
    std::ostringstream o;
    o << std::setprecision(10) << "[";
    for (Eigen::Index i = 0; i < v.size(); ++i)
      o << (i > 0 ? ", " : "") << v(i);
    o << "]";
    return o.str();
  };
  const auto mat = [&](const Sophus::SE3d& T) {
    const Eigen::Matrix4d M = T.matrix();
    Eigen::VectorXd v(16);
    for (int i = 0; i < 16; ++i)
      v(i) = M(i / 4, i % 4);
    return vec(v);
  };
  f << "# Online calibration at the end of the run (ekf_vio euroc_runner)\n";
  f << "time_offset: " << std::setprecision(10) << est.timeOffset() << "\n";
  for (int i = 0; i < est.cameras().size(); ++i) {
    const StereoRig& rig = est.rig(i);
    const std::string prefix = unitPrefix(static_cast<std::size_t>(i));
    f << prefix << "T_c0_imu: " << mat(rig.T_c0_i) << "\n";
    if (rig.has_right) f << prefix << "T_c1_c0: " << mat(rig.T_c1_c0) << "\n";
    f << prefix << "intrinsics0: " << vec(rig.cam0.intrinsics()) << "\n";
    if (rig.has_right) f << prefix << "intrinsics1: " << vec(rig.cam1.intrinsics()) << "\n";
  }
  f << "# Estimate minus prior mean and standard deviation, in the filter's error-state order\n";
  f << "names: [";
  const auto names = calibrationNames(est.calibrationLayout());
  for (std::size_t i = 0; i < names.size(); ++i)
    f << (i > 0 ? ", " : "") << names[i];
  f << "]\n";
  f << "offset: " << vec(off) << "\n";
  f << "sigma: " << vec(sd) << "\n";
  if (est.imuIntrinsicsDim() > 0) {
    Eigen::VectorXd k(IMU_INTRINSICS_DIM);
    k << est.state().m_g, est.state().d_a, est.state().k_a;
    f << "# IMU intrinsics: gyro (I + D_g), D_g = diag(gyro scale) + these off-diagonal entries;\n"
         "# accelerometer (I + D_a)(a - b_a - dT k_a), D_a lower triangular, k_a in m/s^2/K\n";
    f << "gyro_scale: " << vec(est.state().s_g) << "\n";
    f << "imu_intrinsics_names: [";
    for (std::size_t i = 0; i < kImuIntrinsicsNames.size(); ++i)
      f << (i > 0 ? ", " : "") << kImuIntrinsicsNames[i];
    f << "]\n";
    f << "imu_intrinsics: " << vec(k) << "\n";
    f << "imu_intrinsics_sigma: " << vec(est.imuIntrinsicsCovariance().diagonal().cwiseSqrt())
      << "\n";
  }
  for (int k = 0; k < est.numAuxiliary(); ++k) {
    using L = AuxiliaryLayout;
    const AuxiliaryImuState& aux = est.auxiliaryState(k);
    const Eigen::VectorXd sigma = est.auxiliaryCovariance(k).diagonal().cwiseSqrt();
    const std::string prefix = fmt::format("aux{}_", k);
    if (k == 0) f << "# Auxiliary IMUs in the order of the config, aux IMU → base IMU\n";
    f << prefix << "T_BS: " << mat(aux.T_base_aux) << "\n";
    f << prefix << "time_offset: " << aux.time_offset << "\n";
    f << prefix << "gyro_bias: " << vec(aux.b_g) << "\n";
    f << prefix << "accel_bias: " << vec(aux.b_a) << "\n";
    f << prefix << "gyro_scale: " << vec(aux.s_g) << "\n";
    f << prefix << "sigma_theta: " << vec(sigma.segment<3>(L::kTheta)) << "\n";
    f << prefix << "sigma_p: " << vec(sigma.segment<3>(L::kP)) << "\n";
    f << prefix << "sigma_time_offset: " << sigma(L::kTimeOffset) << "\n";
  }
}

}  // namespace ekf_vio
