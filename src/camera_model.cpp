// Copyright (c) 2026, Long Vuong
// SPDX-License-Identifier: BSD-3-Clause

#include "ekf_vio/camera_model.hpp"

#include <cmath>

namespace ekf_vio {

namespace {
constexpr double kMinRadius = 1e-8;

// d(θ) and d'(θ) of the equidistant model
void distort(const CameraModel::Intrinsics& xi, double th, double& d, double& dd) {
  const double t2 = th * th;
  const double t4 = t2 * t2;
  const double t6 = t4 * t2;
  const double t8 = t4 * t4;
  d = th * (1.0 + (xi(4) * t2) + (xi(5) * t4) + (xi(6) * t6) + (xi(7) * t8));
  dd = 1.0 + (3.0 * xi(4) * t2) + (5.0 * xi(5) * t4) + (7.0 * xi(6) * t6) + (9.0 * xi(7) * t8);
}

// The point m = (x/z, y/z) with radial-tangential distortion, and the Jacobian D = ∂d/∂m.  Returns
// false where the distorted radius no longer increases with ‖m‖: the model is not invertible there.
bool distortRadtan(const CameraModel::Intrinsics& xi, const Eigen::Vector2d& m, Eigen::Vector2d& d,
                   Eigen::Matrix2d& D) {
  const double x = m.x();
  const double y = m.y();
  const double p1 = xi(6);
  const double p2 = xi(7);
  const double r2 = m.squaredNorm();
  const double radial = 1.0 + (xi(4) * r2) + (xi(5) * r2 * r2);
  const double slope = 2.0 * (xi(4) + (2.0 * xi(5) * r2));  // ∂radial/∂x = slope x
  d << (x * radial) + (2.0 * p1 * x * y) + (p2 * (r2 + (2.0 * x * x))),
      (y * radial) + (p1 * (r2 + (2.0 * y * y))) + (2.0 * p2 * x * y);
  const double cross = (x * y * slope) + (2.0 * p1 * x) + (2.0 * p2 * y);
  D << radial + (x * x * slope) + (2.0 * p1 * y) + (6.0 * p2 * x), cross,  //
      cross, radial + (y * y * slope) + (6.0 * p1 * y) + (2.0 * p2 * x);
  return D.determinant() > 0.0 && radial + (r2 * slope) > 0.0;
}
}  // namespace

bool CameraModel::project(const Eigen::Vector3d& p, Eigen::Vector2d& uv,
                          Eigen::Matrix<double, 2, 3>* J_p,
                          Eigen::Matrix<double, 2, 8>* J_xi) const {
  const double fx = xi_(0);
  const double fy = xi_(1);
  const double x = p.x();
  const double y = p.y();
  const double z = p.z();

  if (type_ == Type::kRadtan) {
    if (z <= 1e-9) return false;
    const double iz = 1.0 / z;
    const Eigen::Vector2d m(x * iz, y * iz);
    Eigen::Vector2d d;
    Eigen::Matrix2d D;
    if (!distortRadtan(xi_, m, d, D)) return false;
    uv << (fx * d.x()) + xi_(2), (fy * d.y()) + xi_(3);
    if (J_p != nullptr) {
      Eigen::Matrix<double, 2, 3> N;
      N << iz, 0.0, -m.x() * iz,  //
          0.0, iz, -m.y() * iz;
      *J_p = Eigen::Vector2d(fx, fy).asDiagonal() * D * N;
    }
    if (J_xi != nullptr) {
      const double r2 = m.squaredNorm();
      const double xy = m.x() * m.y();
      J_xi->setZero();
      (*J_xi)(0, 0) = d.x();
      (*J_xi)(0, 2) = 1.0;
      (*J_xi)(1, 1) = d.y();
      (*J_xi)(1, 3) = 1.0;
      J_xi->rightCols<4>() << fx * m.x() * r2, fx * m.x() * r2 * r2, 2.0 * fx * xy,
          fx * (r2 + (2.0 * m.x() * m.x())),  //
          fy * m.y() * r2, fy * m.y() * r2 * r2, fy * (r2 + (2.0 * m.y() * m.y())), 2.0 * fy * xy;
    }
    return true;
  }

  // Equidistant fisheye
  const double r2 = (x * x) + (y * y);
  const double r = std::sqrt(r2);
  const double th = std::atan2(r, z);
  if (th > max_theta_) return false;
  double d = 0.0;
  double dd = 0.0;
  distort(xi_, th, d, dd);
  if (dd <= 0.0) return false;  // d(θ) no longer increasing: not invertible

  if (r < kMinRadius) {
    // On the optical axis: d/r → 1/z, the pinhole limit
    if (z <= 0.0) return false;
    const double iz = 1.0 / z;
    uv << (fx * x * iz) + xi_(2), (fy * y * iz) + xi_(3);
    if (J_p != nullptr) {
      *J_p << fx * iz, 0.0, -fx * x * iz * iz,  //
          0.0, fy * iz, -fy * y * iz * iz;
    }
    if (J_xi != nullptr) {
      J_xi->setZero();
      (*J_xi)(0, 0) = x * iz;
      (*J_xi)(0, 2) = 1.0;
      (*J_xi)(1, 1) = y * iz;
      (*J_xi)(1, 3) = 1.0;
    }
    return true;
  }

  const double s = d / r;
  const double mx = s * x;
  const double my = s * y;
  uv << (fx * mx) + xi_(2), (fy * my) + xi_(3);
  if (J_p != nullptr) {
    const double rho2 = r2 + (z * z);
    const double A = (dd * z / (r2 * rho2)) - (d / (r2 * r));
    *J_p << fx * (s + (x * x * A)), fx * x * y * A, -fx * x * dd / rho2,  //
        fy * x * y * A, fy * (s + (y * y * A)), -fy * y * dd / rho2;
  }
  if (J_xi != nullptr) {
    J_xi->setZero();
    (*J_xi)(0, 0) = mx;
    (*J_xi)(0, 2) = 1.0;
    (*J_xi)(1, 1) = my;
    (*J_xi)(1, 3) = 1.0;
    // ∂d/∂k_i = θ^(2i+1)
    const double ux = fx * x / r;
    const double vy = fy * y / r;
    double tp = th * th * th;
    for (int i = 0; i < 4; ++i) {
      (*J_xi)(0, 4 + i) = ux * tp;
      (*J_xi)(1, 4 + i) = vy * tp;
      tp *= th * th;
    }
  }
  return true;
}

bool CameraModel::unproject(const Eigen::Vector2d& uv, Eigen::Vector3d& ray) const {
  const double mx = (uv.x() - xi_(2)) / xi_(0);
  const double my = (uv.y() - xi_(3)) / xi_(1);
  if (type_ == Type::kRadtan) {
    // Solve d(m) = target by Newton from m = target
    const Eigen::Vector2d target(mx, my);
    Eigen::Vector2d m = target;
    Eigen::Vector2d d;
    Eigen::Matrix2d D;
    for (int it = 0; it < 30; ++it) {
      if (!distortRadtan(xi_, m, d, D)) return false;
      const Eigen::Vector2d step = D.inverse() * (d - target);
      m -= step;
      if (step.norm() < 1e-14) break;
    }
    if (!distortRadtan(xi_, m, d, D) || (d - target).norm() > 1e-9) return false;
    ray = Eigen::Vector3d(m.x(), m.y(), 1.0).normalized();
    return true;
  }
  const double rd = std::sqrt((mx * mx) + (my * my));
  if (rd < kMinRadius) {
    ray = Eigen::Vector3d(mx, my, 1.0).normalized();
    return true;
  }
  // Solve d(θ) = r_d by Newton from θ = r_d
  double th = rd;
  for (int it = 0; it < 30; ++it) {
    double d = 0.0;
    double dd = 0.0;
    distort(xi_, th, d, dd);
    if (dd <= 0.0) return false;
    const double step = (d - rd) / dd;
    th -= step;
    if (std::abs(step) < 1e-15) break;
  }
  if (!(th >= 0.0) || th > max_theta_) return false;
  double d = 0.0;
  double dd = 0.0;
  distort(xi_, th, d, dd);
  if (std::abs(d - rd) > 1e-9 || dd <= 0.0) return false;
  const double st = std::sin(th);
  ray = Eigen::Vector3d(st * mx / rd, st * my / rd, std::cos(th));
  return true;
}

}  // namespace ekf_vio
