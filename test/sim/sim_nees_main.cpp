// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

// ===========================================================================
//  sim_nees — Monte Carlo consistency check of the VIO estimator on the
//  synthetic simulator.
//
//  For each run the initial estimate is drawn from N(truth, P₀); the filter
//  then sees simulated IMU at 200 Hz and stereo features at 20 Hz.  At every
//  camera frame the tool records, averaged over runs:
//
//    ANEES_pos  = mean(δpᵀ P_pp⁻¹ δp)        expected 3
//    ANEES_ori  = mean(δθᵀ P_θθ⁻¹ δθ)        expected 3
//    ANEES_yaw  = mean(δψ² / σ_ψ²)           expected 1 (world-frame yaw)
//    RMSE_pos [m], RMSE_ori [deg]
//
//  A consistent filter keeps each ANEES inside the two-sided 95% band of
//  χ²(N·d)/N; for N = 50 runs: d=3 → [2.36, 3.72], d=1 → [0.65, 1.43].
//
//  Usage: sim_nees [runs=50] [duration_s=30] [out.csv] [sigma_pixel=1.0] [max_landmarks=20]
//                  [first_run=0]
//
//  first_run splits a study over processes: run r uses the same seeds (2000 + r
//  for the simulation, 99 + r for the initial noise) whether or not it is split.
// ===========================================================================

#include "ekf_vio/schmidt_msckf.hpp"
#include "ekf_vio/types.hpp"

#include "vio_simulator.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace ekf_vio;

namespace {

struct Row {
  double t = 0.0;
  double nees_pos = 0.0, nees_ori = 0.0, nees_yaw = 0.0;
  double se_pos = 0.0, se_ori = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
  const int runs = argc > 1 ? std::stoi(argv[1]) : 50;
  const double duration = argc > 2 ? std::stod(argv[2]) : 30.0;
  const std::string out_csv = argc > 3 ? argv[3] : "sim_nees.csv";

  sim::SimConfig cfg;
  cfg.duration = duration;
  if (argc > 4) cfg.sigma_pixel = std::stod(argv[4]);
  const int max_landmarks = argc > 5 ? std::stoi(argv[5]) : SchmidtMsckf::Params{}.max_landmarks;
  const int first_run = argc > 6 ? std::stoi(argv[6]) : 0;

  ImuMat P0 = ImuMat::Zero();
  P0.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 1e-4;
  P0.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-4;
  P0.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * 1e-5;
  P0.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * 1e-6;
  P0.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * 1e-4;
  P0.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * 2.5e-5;
  const Eigen::LLT<ImuMat> L0(P0);

  const int imu_per_cam = static_cast<int>(std::lround(cfg.imu_rate / cfg.cam_rate));
  const double dt = 1.0 / cfg.imu_rate;
  const int steps = static_cast<int>(duration / dt);
  const int frames = steps / imu_per_cam;
  std::vector<Row> rows(static_cast<std::size_t>(frames));

  for (int r = first_run; r < first_run + runs; ++r) {
    sim::VioSimulator simu(cfg, sim::defaultCamera(), 2000U + static_cast<unsigned>(r));

    SchmidtMsckf::Params params;
    params.imu = {.sigma_gyro = cfg.sigma_gyro,
                  .sigma_accel = cfg.sigma_accel,
                  .sigma_gyro_bias = cfg.sigma_gyro_bias,
                  .sigma_accel_bias = cfg.sigma_accel_bias};
    params.sigma_pixel = cfg.sigma_pixel;
    params.max_landmarks = max_landmarks;
    SchmidtMsckf filter(simu.camera(), params);

    std::mt19937 rng(99U + static_cast<unsigned>(r));
    std::normal_distribution<double> n(0.0, 1.0);
    ImuVec z;
    for (int i = 0; i < ERR_DIM; ++i)
      z(i) = n(rng);
    const ImuVec e0 = L0.matrixL() * z;

    // Estimate = truth ⊞ (−e0), so the initial error is e0 ~ N(0, P0)
    const ImuState truth0 = simu.truth(0.0);
    ImuState x0;
    x0.T_wb = Sophus::SE3d(truth0.T_wb.so3() * Sophus::SO3d::exp(-e0.segment<3>(6)),
                           truth0.T_wb.translation() - e0.segment<3>(0));
    x0.v = truth0.v - e0.segment<3>(3);
    x0.b_g = truth0.b_g - e0.segment<3>(9);
    x0.b_a = truth0.b_a - e0.segment<3>(12);
    x0.s_g = truth0.s_g - e0.segment<3>(15);
    filter.initialize(x0, P0);

    (void)simu.imu(0.0);
    int frame = 0;
    for (int k = 1; k <= steps && frame < frames; ++k) {
      const double t = k * dt;
      filter.predict(simu.imu(t), dt);
      if (k % imu_per_cam != 0) continue;

      filter.update(simu.stereoFeatures(t));

      const ImuState truth = simu.truth(t);
      const auto e = sim::errorState(filter.state(), truth);
      const ImuMat P = filter.imuCovariance();
      const Eigen::Matrix3d R = filter.state().T_wb.rotationMatrix();
      const double yaw_err = (R * e.segment<3>(6)).z();
      const double yaw_var = (R * P.block<3, 3>(6, 6) * R.transpose())(2, 2);

      Row& row = rows[static_cast<std::size_t>(frame)];
      row.t = t;
      row.nees_pos += sim::nees(e, P, 0, 3);
      row.nees_ori += sim::nees(e, P, 6, 3);
      row.nees_yaw += yaw_err * yaw_err / yaw_var;
      row.se_pos += e.segment<3>(0).squaredNorm();
      row.se_ori += e.segment<3>(6).squaredNorm();
      ++frame;
    }
  }

  std::ofstream f(out_csv);
  f << "t,anees_pos,anees_ori,anees_yaw,rmse_pos_m,rmse_ori_deg\n";
  double m_pos = 0.0;
  double m_ori = 0.0;
  double m_yaw = 0.0;
  for (const Row& row : rows) {
    const double ap = row.nees_pos / runs;
    const double ao = row.nees_ori / runs;
    const double ay = row.nees_yaw / runs;
    f << row.t << ',' << ap << ',' << ao << ',' << ay << ',' << std::sqrt(row.se_pos / runs) << ','
      << std::sqrt(row.se_ori / runs) * 180.0 / M_PI << '\n';
    m_pos += ap;
    m_ori += ao;
    m_yaw += ay;
  }
  const auto nf = static_cast<double>(rows.size());
  const Row& last = rows.back();
  std::printf("runs=%d duration=%.0fs frames=%zu\n", runs, duration, rows.size());
  std::printf("ANEES (time-avg)  pos=%.2f  ori=%.2f  yaw=%.2f   (expected 3, 3, 1)\n", m_pos / nf,
              m_ori / nf, m_yaw / nf);
  std::printf("ANEES (final)     pos=%.2f  ori=%.2f  yaw=%.2f\n", last.nees_pos / runs,
              last.nees_ori / runs, last.nees_yaw / runs);
  std::printf("RMSE  (final)     pos=%.3f m  ori=%.3f deg\n", std::sqrt(last.se_pos / runs),
              std::sqrt(last.se_ori / runs) * 180.0 / M_PI);
  std::printf("written: %s\n", out_csv.c_str());
  return 0;
}
