# Schmidt-MSCKF VIO — Mathematical Reference

The equations of the filter, the front end and the initialisers as the code implements them, with the
experiments behind the design choices. Results are dated by the state of the code they were measured on;
the current accuracy is in [benchmarks.md](benchmarks.md).

- [0. System Overview](#0-system-overview)
- [1. State Definition](#1-state-definition)
- [2. IMU Measurement Model](#2-imu-measurement-model)
- [3. Continuous-Time Kinematics (Nominal State)](#3-continuous-time-kinematics-nominal-state)
- [4. Predict — Full RK4 Integration](#4-predict--full-rk4-integration)
- [5. Continuous-Time Error-State Jacobian F (18×18)](#5-continuous-time-error-state-jacobian-f-1818)
- [6. Continuous Noise Input Matrix G and GQGᵀ](#6-continuous-noise-input-matrix-g-and-gqgᵀ)
- [7. Coordinate Frames and Transforms](#7-coordinate-frames-and-transforms)
- [8. Camera Models and the Stereo Measurement](#8-camera-models-and-the-stereo-measurement)
- [9. Keyframe Window — Stochastic Cloning](#9-keyframe-window--stochastic-cloning)
- [10. MSCKF Update — Stereo Reprojection](#10-msckf-update--stereo-reprojection)
- [11. Initial Covariance](#11-initial-covariance)
- [12. Numerical Safeguards](#12-numerical-safeguards)
- [13. Online Calibration and Time Offset](#13-online-calibration-and-time-offset)
- [14. IMU Intrinsics: Results](#14-imu-intrinsics-results)
- [15. Raw-Image Front End](#15-raw-image-front-end)
- [16. Open Findings](#16-open-findings)
- [17. Motion Prior for the Tracker](#17-motion-prior-for-the-tracker)
- [18. Keypoint Distribution](#18-keypoint-distribution)
- [19. Predicted Stereo Matches and an Edge-weighted Gate](#19-predicted-stereo-matches-and-an-edge-weighted-gate)
- [20. ECC Patch Alignment](#20-ecc-patch-alignment)
- [21. Reference Patches](#21-reference-patches)
- [22. Selection by Information](#22-selection-by-information)
- [23. Auxiliary IMUs](#23-auxiliary-imus)
- [24. Alignment with a Floorplan](#24-alignment-with-a-floorplan)

---

## 0. System Overview

The filter fuses two sensors running at different rates:

| Sensor | Rate | Role |
|--------|------|------|
| IMU (gyro + accel) | ~200 Hz | **Predict** — propagates pose, velocity; biases, gyro scale and IMU intrinsics keep their value |
| Stereo camera | ~20–30 Hz | **Update** — corrects state via reprojection residuals of both cameras |

The architecture is a **tightly-coupled error-state Kalman filter** over a window of cloned poses
(MSCKF) with optional Schmidt landmarks:
- The *nominal state* is propagated with full nonlinear kinematics (RK4).
- The *error state* (small perturbation δx) is kept Gaussian and propagated linearly.
- The covariance P lives entirely in error-state space: 18 dimensions for the IMU state, plus
  optional IMU intrinsics (15), camera calibration (29), the clones and the landmarks (section 1).
- Both cameras go through one interface (`CameraModel`: pinhole with radial-tangential
  distortion, or equidistant fisheye; raw images) and one rig (`StereoRig`: left camera ← IMU, right ← left), see section 8.

---

## 1. State Definition

### Nominal state (what we track)

| Symbol | Size | Description | Frame |
|--------|------|-------------|-------|
| `p` | 3 | Position | World |
| `v` | 3 | Velocity | World |
| `R_wb` (via `T_wb`) | SO(3) | Rotation world←body, Hamilton convention | — |
| `b_g` | 3 | Gyroscope bias | Body |
| `b_a` | 3 | Accelerometer bias | Body |
| `s_g` | 3 | Gyroscope scale correction, per axis | Body |
| `m_g` | 6 | Gyroscope misalignment, off-diagonal of `D_g` (section 2) | Body |
| `d_a` | 6 | Accelerometer scale and misalignment, lower triangle of `D_a` | Body |
| `k_a` | 3 | Accelerometer bias temperature slope, m/s²/K (section 2) | Body |

The full pose is stored as `Sophus::SE3d T_wb` (world←body). `m_g`, `d_a` and `k_a` are constant
(`calibration.imu_intrinsics`, default `fixed` at zero).

**Calibration states** (section 13). They have no process noise: prediction changes neither their
value nor their variance, only camera updates do, because they describe the rig and not its
motion. Each block is set in the config to one of three modes: `fixed` (the config value, taken as
exact and never updated), `consider` (the config value is kept, but its prior uncertainty is
accounted for in every update) or `estimate` (an ordinary filter state, corrected by every
update).

| Symbol | Size | Description |
|--------|------|-------------|
| `R_CI, p_CI` (`T_C0_I`) | 3 + 3 | Left camera ← IMU |
| `R_S, p_S` (`T_C1_C0`) | 3 + 3 | Right camera ← left camera |
| `t_d` | 1 | Time offset: an image stamped `t` was exposed at IMU time `t + t_d` |
| `ξ₀, ξ₁` | 8 + 8 | Intrinsics `[fx, fy, cx, cy, k1, k2, k3, k4]` of each camera |

### Error state (what the filter linearises over)

```
δx = [δp, δv, δθ, δb_g, δb_a, δs_g]  ∈ ℝ¹⁸
      0:3  3:6  6:9  9:12  12:15  15:18
```

`δθ ∈ ℝ³` is the rotation error vector (axis-angle), related to the true rotation by:

```
R_true = R_nominal · Exp(δθ)
```

where `Exp(·) : ℝ³ → SO(3)` is the matrix exponential on SO(3) (`Sophus::SO3d::exp`).

### Covariance

The estimator's covariance stacks, in this order,

```
[ δx (18) | δm_g, δd_a, δk_a (15) | auxiliary IMUs (9 + 16 each) | δθ_CI, δp_CI, δθ_S, δp_S, δt_d, δξ₀, δξ₁ (29) | clones (6N) | landmarks (3M) ]
```

The auxiliary block is present only with auxiliary IMUs (section 23), the intrinsics block only when
`imu_intrinsics` is not `fixed`, and the calibration
block (all 29 states) only when at least one camera block is not `fixed`. A `fixed` block inside a
present calibration block keeps a zero prior variance, so it receives no correction. Calibration
rotations are perturbed on the right like the body rotation (`R_CI = R̂_CI Exp(δθ_CI)`,
`R_S = R̂_S Exp(δθ_S)`), translations, `t_d` and `ξ` additively.

The 29 states are those of one stereo pair. With other cameras the block has `1 + 14·cameras` states
(section 8.1).

---

## 2. IMU Measurement Model

Raw IMU readings contain sensor noise, slowly-varying biases, and scale and axis errors.
**Corrected inputs** used for integration:

```
ω_c = (I + D_g)(ω_meas − b_g),    D_g = diag(s_g) + offdiag(m_g)     (angular velocity)
a_c = (I + D_a)(a_meas − b_a − ΔT k_a),    D_a lower triangular (d_a)   (specific force)

D_g = [ s_x  m₁₂  m₁₃ ]        D_a = [ d₁₁   0    0  ]
      [ m₂₁  s_y  m₂₃ ]              [ d₂₁  d₂₂   0  ]
      [ m₃₁  m₃₂  s_z ]              [ d₃₁  d₃₂  d₃₃ ]
```

`m_g = (m₁₂, m₁₃, m₂₁, m₂₃, m₃₁, m₃₂)` and `d_a = (d₁₁, d₂₁, d₂₂, d₃₁, d₃₂, d₃₃)`. With all of them
zero this is the earlier model, `ω_c = (1 + s_g) ∘ (ω_meas − b_g)` and `a_c = a_meas − b_a`.

**Why D_a is lower triangular.** Any invertible matrix factors as `M = Q L`, with `Q` a rotation
and `L` lower triangular (QL decomposition). For a general accelerometer matrix `I + D = Q (I + L)`,
the rotation `Q` only says that the accelerometer axes are turned against the body frame, and the
body frame is a convention: its rotation against the camera is `R_CI` and its attitude is in the
pose. So the body frame is defined by the accelerometer: its x axis along accelerometer x, its
y axis in the accelerometer x-y plane. That leaves the 6 entries of `L`. The gyroscope then has no
such freedom left, so `D_g` is a full matrix: `s_g` on the diagonal and 6 misalignments that
include the gyro's rotation against the accelerometer.

**IMU intrinsics.** `m_g` and `d_a` are constant, with priors `sigma_gyro_misalign` (3×10⁻³) and
`sigma_accel_scale` / `sigma_accel_misalign` (5×10⁻³ / 3×10⁻³). Section 14 has their effect on TUM-VI.

**Accelerometer temperature.** `ΔT` is the IMU temperature minus the first reading that has one
(`mav0/imu0/temperature.csv`, interpolated onto the samples), and `k_a` (3, constant, also in the
IMU-intrinsics block) the bias slope in m/s²/K. The prior `sigma_accel_temp` is 0.03 m/s²/K, three
times the typical offset drift of a consumer MEMS accelerometer (BMI160: ±1 mg/K); 0 turns it off.
Without temperatures `ΔT = 0`, the `k_a` columns are zero and `k_a` keeps its prior exactly.
At a constant `ΔT`, `δb_a = −ΔT δk_a` leaves `a_c` unchanged, so `k_a` is only observable through
a temperature change. Section 14.1 has the TUM-VI result.

**Gyro scale.** An unmodelled scale error `s` gives a yaw error of `s` times the net rotation:
0.14 % is 0.5° per turn. Random-walk noise cannot describe that, since it grows with √t. `s_g`
starts at zero with a σ of 0.5 % (`initial_covariance.gyro_scale`) and is a random walk, `ṡ_g = n_gs`, because the real scale drifts
slowly, mainly with temperature. While
the rate is constant, scale and bias have the same effect, so `s_g` is only observable when the
rate changes. Section 5.1 has the results.

**Noise spectral densities** (continuous time, from Allan variance / datasheet):

| Parameter | Symbol | Typical (EuRoC) | Units |
|-----------|--------|-----------------|-------|
| Gyro noise | σ_g | 1.7×10⁻⁴ | rad/s/√Hz |
| Accel noise | σ_a | 2.0×10⁻³ | m/s²/√Hz |
| Gyro bias walk | σ_bg | 1.9×10⁻⁵ | rad/s²/√Hz |
| Accel bias walk | σ_ba | 3.0×10⁻³ | m/s³/√Hz |
| Gyro scale walk | σ_gs | 1.0×10⁻⁵ | 1/s/√Hz |

---

## 3. Continuous-Time Kinematics (Nominal State)

The IMU mechanisation equations in the world frame:

```
ṗ = v
v̇ = R_wb · a_c + g          (specific force rotated to world + gravity)
Ṙ = R_wb · [ω_c]×           (rotation ODE on SO(3))
ḃ_g = 0                      (random walk modelled as noise only)
ḃ_a = 0
ṡ_g = 0                      (random walk as well; m_g, d_a and k_a are constant)
```

where `g = [0, 0, −g]ᵀ` (world frame, z-up convention) with `g = 9.81` m/s² by default and
`imu.gravity` in the config (TUM-VI, Munich: 9.8077). An error in `g` is a constant vertical
acceleration error (0.0023 m/s² between these two values), which the accelerometer z bias absorbs.

`[ω]×` denotes the 3×3 skew-symmetric matrix of ω:

```
[ω]× = [ 0    -ω_z   ω_y ]
       [ ω_z   0    -ω_x ]
       [-ω_y   ω_x   0   ]
```

---

## 4. Predict — Full RK4 Integration

The predict step integrates three coupled ODEs simultaneously over each IMU interval dt:
the **nominal state** (p, v, R), the **transition matrix** Φ, and the **discrete noise** Q_d.

### 4.0 Theory and Motivation

#### Why RK4 over Euler integration?

A naive first-order (Euler) discretisation of the state ODE gives:

```
x_{k+1} ≈ x_k + f(x_k) · dt          O(dt²) local, O(dt) global error
Φ ≈ I + F·dt                           same truncation order
P_{k+1} = Φ · P_k · Φᵀ + G·Q_c·Gᵀ·dt
```

At 200 Hz (dt ≈ 5 ms) this is marginally acceptable for slow motion, but it
accumulates significant error for aggressive manoeuvres and over long trajectories.

**4th-order Runge-Kutta (RK4)** evaluates the derivatives at the start, the midpoint (twice) and
the end of the interval and forms a weighted average. Its local error is O(dt⁵) (O(dt⁴) global) when
the angular rate is constant over the step. When the rate changes, the stage rotations of
section 4.1 limit it to O(dt³) local and O(dt²) global, against O(dt²) and O(dt) for Euler. Section 4.1
has the size of that error: far below the IMU noise.

#### The coupled ODE system

The predict step must integrate three quantities simultaneously because they are
mutually dependent:

```
ẋ  = f(x, u)           Nominal state kinematics  (depends on current R)
Φ̇  = F(x) · Φ          Transition matrix ODE     (depends on current F, which depends on x)
Q̇_d = F·Q_d + Q_d·Fᵀ + GQ_cGᵀ   Discrete noise ODE  (depends on current F and Q_d)
```

with initial conditions `Φ(0) = I₁₈`,  `Q_d(0) = 0₁₈` (and `Γ(0) = 0`, section 5.2).

Integrating them together with the same RK4 weights ensures that all three
quantities are consistent at the same intermediate rotation — a critical
property because F depends on R through the `−R·[a_c]×` block (see §5).

#### Exact SO(3) rotation integration

The rotation ODE `Ṙ = R · [ω_c]×` lives on the Lie group SO(3), not in ℝ⁹.
Integrating it with Euler (`R_{k+1} ≈ R_k + R_k·[ω_c]×·dt`) produces a matrix
that drifts off SO(3) (det ≠ 1, R·Rᵀ ≠ I) and must be re-orthonormalised.

Instead, we use the **matrix exponential** (Rodrigues formula):

```
R(t + τ) = R(t) · Exp(ω_c · τ)
```

where `Exp : ℝ³ → SO(3)` is computed exactly:

```
θ = ‖ω_c · τ‖
Exp(ω_c · τ) = I + (sinθ/θ)·[ω_c·τ]× + ((1−cosθ)/θ²)·[ω_c·τ]×²
```

This keeps R exactly on the manifold at every RK4 stage.  The p and v components
are still integrated in ℝ³ with standard RK4 arithmetic.

#### Derivation of the discrete noise ODE

Starting from the continuous Lyapunov equation for covariance propagation:

```
Ṗ = F·P + P·Fᵀ + G·Q_c·Gᵀ
```

We want the discrete-time equivalent:  given `P_k` at time t, find `P_{k+1}` at t+dt.
Factoring out `P_{k+1} = Φ·P_k·Φᵀ + Q_d`, the additive noise term Q_d satisfies
the **matrix differential equation**:

```
Q̇_d = F(t)·Q_d(t) + Q_d(t)·F(t)ᵀ + G·Q_c·Gᵀ,     Q_d(0) = 0
```

This is a Lyapunov-like ODE driven by the constant noise source `GQ_cGᵀ`.
Integrating it with the same RK4 weights as the state gives the discrete additive noise of that
interval to the accuracy of the integrator.

The transition matrix Φ satisfies its own matrix ODE:

```
Φ̇ = F(t) · Φ,     Φ(0) = I
```

RK4 on this equation gives Φ to the same order as the state (section 4.1), better than the
first-order `Φ ≈ I + F·dt`.

---

### 4.1 IMU Bracketing and Midpoint Interpolation

Two IMU readings bracket the interval: `[imu_prev, imu_curr]`.
Linear interpolation gives the midpoint:

```
ω_start = (I + D_g)(ω_prev − b_g),    a_start = (I + D_a)(a_prev − b_a − ΔT_prev k_a)
ω_end   = (I + D_g)(ω_curr − b_g),    a_end   = (I + D_a)(a_curr − b_a − ΔT_curr k_a)
ω_mid   = ½·(ω_start + ω_end)
a_mid   = ½·(a_start + a_end)
```

The stage rotations are computed once, with the SO(3) exponential:

```
R_mid = R₀ · Exp(ω_mid · ½·dt)
R_end = R₀ · Exp(ω_mid · dt)
```

Both are exact for a constant rate. For a rate that changes linearly over the step, with
`Δω = ω_end − ω_start = O(dt)`, each leaves an error:

```
R_end:  ∫₀^dt ω dt = ω_mid·dt is exact; the neglected Magnus term is (dt²/12) ω_start × ω_end  = O(dt³)
R_mid:  ∫₀^{dt/2} ω dt = ½dt·(¾ω_start + ¼ω_end), not ½dt·ω_mid: off by (dt/8)·Δω             = O(dt²)
```

`R_mid` has weight 4/6 in the velocity, so its error enters `v` as `(dt²/12)·‖Δω × a‖` per step, also
O(dt³). Against a finely integrated reference, with `ω̇` = 16 rad/s² and `a` ≈ 1 g, one 5 ms step
is off by 1.4×10⁻⁶ m/s and 9×10⁻⁸ rad, and halving dt divides both by 8. The white noise of one
step is `σ_a √dt` = 1.4×10⁻⁴ m/s and `σ_g √dt` = 1.2×10⁻⁵ rad, about 100 times more. Using
`½dt·(¾ω_start + ¼ω_end)` for `R_mid` and adding the Magnus term to `R_end` would give an O(dt⁴) local
error or better; the code does not do it, because the gain is below the noise.

**Image-time propagation.**  Images fall between IMU samples.  Before each visual update the
`Sequencer` propagates once more, from the last IMU sample to the exposure time of the image, with the
reading interpolated linearly between the samples around it (section 13.2).  Skipping this step would
leave an attitude error of `|ω|·(t_img − t_imu)` in the innovation, with `t_img − t_imu` uniform in
`[0, dt_imu)`, so `½·dt_imu` on average.

### 4.2 RK4 Stage Evaluation

Each stage computes derivatives `{dp, dv, dΦ, dQ_d}` given a (state, Φ, Q_d, IMU) tuple.
The per-stage derivative function `evalDeriv` evaluates:

```
dp      = v
dv      = R · a_c + g
F       = computeF(ω_c, a_c, R, s_g)  ← F re-evaluated at each stage's rotation
dΦ      = F · Φ                    ← transition matrix ODE:  Φ̇ = F·Φ
dQ_d    = F·Q_d + Q_d·Fᵀ + GQGᵀ  ← Lyapunov-like noise ODE
```

The four stages with their bracketed IMU readings and initial conditions `Φ(0) = I`, `Q_d(0) = 0`:

```
k1: evalDeriv(ω_start, a_start, pvq₀, I,              0           )
k2: evalDeriv(ω_mid,   a_mid,   pvq₂, I + ½dt·k1.dΦ, ½dt·k1.dQ_d)   pvq₂.R = R_mid
k3: evalDeriv(ω_mid,   a_mid,   pvq₃, I + ½dt·k2.dΦ, ½dt·k2.dQ_d)   pvq₃.R = R_mid
k4: evalDeriv(ω_end,   a_end,   pvq₄, I +  dt·k3.dΦ,  dt·k3.dQ_d)   pvq₄.R = R_end
```

### 4.3 Weighted Sum and State/Covariance Update

RK4 weighted combination `(1/6)·(k1 + 2·k2 + 2·k3 + k4)`:

```
p_new = p₀ + (dt/6)·(dp₁ + 2·dp₂ + 2·dp₃ + dp₄)
v_new = v₀ + (dt/6)·(dv₁ + 2·dv₂ + 2·dv₃ + dv₄)
R_new = R_end                          ← on SO(3) by construction

Φ   = I   + (dt/6)·(dΦ₁  + 2·dΦ₂  + 2·dΦ₃  + dΦ₄ )
Q_d =       (dt/6)·(dQ₁  + 2·dQ₂  + 2·dQ₃  + dQ₄ )

P_new = Φ · P_old · Φᵀ + Q_d
P_new = ½·(P_new + P_newᵀ)            ← force symmetry
```

Before `P_new` is formed, the δθ column of Φ is replaced by its first-estimates form (section 10.7).

---

## 5. Continuous-Time Error-State Jacobian F (18×18)

Linearising the kinematics around the nominal trajectory gives the error-state ODE:

```
δẋ = F(x) · δx + G · n
```

where `n = [n_a, n_g, n_bg, n_ba, n_gs]ᵀ` is the stacked noise vector.

**F matrix** (only non-zero 3×3 blocks shown):

```
       δp     δv     δθ           δb_g          δb_a    δs_g
δṗ  [  0      I      0             0             0       0                  ]   row 0:3
δv̇  [  0      0   −R_wb·[a_c]×    0       −R_wb(I+D_a)  0                  ]   row 3:6
δθ̇  [  0      0   −[ω_c]×      −(I+D_g)        0    diag(ω_meas − b_g)   ]   row 6:9
δḃ_g[  0      0      0             0             0       0                  ]   row 9:12
δḃ_a[  0      0      0             0             0       0                  ]   row 12:15
δṡ_g[  0      0      0             0             0       0                  ]   row 15:18
```

Key blocks:

| Block | Expression | Physics |
|-------|-----------|---------|
| F[0:3, 3:6] | I | Velocity drives position |
| F[3:6, 6:9] | −R_wb·[a_c]× | Rotation error couples into velocity via skew of specific force |
| F[3:6, 12:15] | −R_wb·(I + D_a) | Accel bias error drives velocity error |
| F[6:9, 6:9] | −[ω_c]× | Gyro reading drives rotation error (attitude dynamics) |
| F[6:9, 9:12] | −(I + D_g) | Gyro bias error drives rotation error |
| F[6:9, 15:18] | diag(ω_meas − b_g) | Gyro scale error drives rotation error, in proportion to the rate |

**Important:** F is re-evaluated at each RK4 stage using the stage's intermediate rotation R,
not the current state rotation. This is what makes the full RK4 accurate — F(x) changes as
R evolves through the interval. The bias and scale columns are the exception: `D_g`, `D_a` and
`ω_meas − b_g` in them are taken at one fixed linearisation point for the whole run (section 10.7).

### 5.1 Effect of the gyro scale state

The four unobservable directions of section 10.7 have zero `s_g` rows, so they are unchanged. The
scale adds directions of its own at a constant turn rate, also described there. The tables below
were measured before the `b_g` and `s_g` columns used first estimates, which changes none of the
TUM-VI values in them beyond the last digit.

**Simulator, NEES averaged over time** (position and orientation expect 3, yaw expects 1; the
simulated scale is constant):

| Case | σ_gs | position | orientation | yaw | `s_g` NEES (z, at the end, expect 1) |
|---|---|---|---|---|---|
| 50 × 300 s, no scale error, initial estimate off by 0.5 % (1σ) | 0 | 2.95 | 2.96 | 0.91 | 1.17 |
| 50 × 300 s, 0.14 % on z | 0 | 2.98 | 2.90 | 0.86 | 1.21 |
| 50 × 300 s, 0.14 % on z | 1×10⁻⁵ | 2.95 | 2.93 | 0.90 | 1.10 |
| 20 × 100 s, 0.14 % on z, yaw rate changes sign: without `s_g` | – | 4.53 | 5.28 | 1.79 | – |
| the same, with `s_g` | 1×10⁻⁵ | 3.08 | 3.06 | 1.02 | 0.94 |

**TUM-VI**, mean over 6 start frames. Yaw NEES is the median over time (a consistent filter has
about 0.45), against a mocap orientation smoothed with the gyro:

| Room | `s_g` | ATE [m] | RPE [m] | RPE [°] | yaw NEES | yaw outside 3σ | position NEES |
|---|---|---|---|---|---|---|---|
| room1 | without | 0.150 | 0.0145 | 0.424 | 7.1 | 34 % | 100 |
| room1 | with | 0.142 | 0.0143 | 0.420 | 4.6 | 13 % | 92 |
| room2 | without | 0.136 | 0.0152 | 0.651 | 1.3 | 13 % | 91 |
| room2 | with | 0.136 | 0.0152 | 0.649 | 2.0 | 5 % | 93 |
| room3 | without | 0.100 | 0.0147 | 0.717 | 5.7 | 38 % | 10 |
| room3 | with | 0.064 | 0.0130 | 0.711 | 2.3 | 13 % | 8 |

The z estimate ends at 0.8–0.9, 1.0–1.2 and 1.3–1.4 × 10⁻³ in rooms 1, 2 and 3. A fit of the raw
gyro to the mocap gives 1.37 ± 0.30, 1.43 ± 0.72 and 1.39 ± 0.42 × 10⁻³.

**Random walk.** `σ_gs` (`imu.gyro_scale_walk`) lets the scale drift with temperature and keeps its
σ from shrinking without limit. The value was chosen on the same TUM-VI rooms (ATE [m] / yaw NEES /
final z estimate [10⁻³]):

| σ_gs [1/s/√Hz] | start frames | room1 | room2 | room3 |
|---|---|---|---|---|
| 0 | 1 | 0.1397 / 5.8 / 0.79 | 0.1294 / 1.6 / 1.08 | 0.0614 / 3.4 / 1.49 |
| 1×10⁻⁵ | 1 | 0.1390 / 5.8 / 0.81 | 0.1286 / 1.6 / 1.00 | 0.0610 / 3.5 / 1.41 |
| 3×10⁻⁵ | 1 | 0.1386 / 6.1 / 0.86 | 0.1271 / 1.9 / 0.69 | 0.0614 / 4.4 / 0.75 |
| 0 | 6 | 0.1422 / 4.5 / 0.83 | 0.1369 / 2.0 / 1.12 | 0.0642 / 2.3 / 1.46 |
| 1×10⁻⁵ | 6 | 0.1416 / 4.6 / 0.85 | 0.1365 / 2.0 / 1.04 | 0.0638 / 2.3 / 1.37 |

With 3×10⁻⁵ yaw NEES rises in every room and the final scale leaves the mocap value in rooms 2 and
3, so 1×10⁻⁵ is used. Its effect is small.

**Limits.** On real data `s_g` stays overconfident, also with the random walk. In room3 it moves from
2.8 to 1.4 × 10⁻³ during the run, about 8 times its σ. It probably absorbs other errors that the
filter does not model. Yaw and position remain overconfident, and room2 does not improve clearly.

### 5.2 IMU intrinsics columns Γ

The intrinsics `k = [m_g, d_a, k_a]` are constant, so they enter as an input to the error ODE:

```
δẋ = F δx + B δk + G n,     B = ∂(δẋ)/∂k

B[6:9,  m_g] = O(u_g)          (δθ̇ ← gyro misalignment)
B[3:6,  d_a] = R_wb · L(u_a)   (δv̇ ← accel scale and misalignment)
B[3:6,  k_a] = −ΔT R_wb (I + D_a)   (δv̇ ← temperature slope: the b_a column of F times ΔT)
```

with `u_g = ω_meas − b_g`, `u_a = a_meas − b_a − ΔT k_a` (all at the first estimates) and `O(u) = ∂(offdiag(m) u)/∂m`,
`L(u) = ∂(lower(d) u)/∂d`:

```
O(u) = [ u_y  u_z   0    0    0    0  ]      L(u) = [ u_x   0    0    0    0    0  ]
       [  0    0   u_x  u_z   0    0  ]             [  0   u_x  u_y   0    0    0  ]
       [  0    0    0    0   u_x  u_y ]             [  0    0    0   u_x  u_y  u_z ]
```

The step transition of `[δx; δk]` is `[[Φ, Γ], [0, I]]`, where `Γ` solves `Γ̇ = F Γ + B`,
`Γ(0) = 0`, and is integrated with Φ in the same RK4 stages. The estimator then applies

```
A = [Φ  Γ]                                   (18 × 33)
P_I,X ← A P_[I;K],X                          (X: K, calibration, clones, landmarks)
P_II  ← A P_[I;K],[I;K] Aᵀ + Q_d
```

so only the IMU rows and columns change. A unit test checks Φ and Γ against finite differences of the
integrated state (largest error 3×10⁻⁶ over 1 s of large rates).

---

## 6. Continuous Noise Input Matrix G and GQGᵀ

The noise input matrix G maps raw sensor noises into error-state space:

```
G =  [ 0    0    0    0    0  ]   rows 0:3   (position — not directly excited)
     [-R    0    0    0    0  ]   rows 3:6   (velocity ← accel noise)
     [ 0   -I    0    0    0  ]   rows 6:9   (rotation ← gyro noise)
     [ 0    0    I    0    0  ]   rows 9:12  (gyro bias ← bias walk)
     [ 0    0    0    I    0  ]   rows 12:15 (accel bias ← bias walk)
     [ 0    0    0    0    I  ]   rows 15:18 (gyro scale ← scale walk)
```

The gyro noise strictly enters as `−(I + D_g)` and the accel noise as `−R(I + D_a)`. Those factors
differ from I by less than 1 % and are left out.

**Continuous process noise covariance Q_c:**

```
Q_c = diag(σ_a²·I₃, σ_g²·I₃, σ_bg²·I₃, σ_ba²·I₃, σ_gs²·I₃)    (15×15)
```

**Key insight — GQ_cGᵀ is rotation-invariant:**

Every G block touching rotation is either `±R` or `±I`.
Since `R · σ²I · Rᵀ = σ²·R·Rᵀ = σ²·I`, rotation cancels out.
Therefore **GQ_cGᵀ is a constant matrix** — computed once in the constructor:

```
GQGᵀ = diag(0,  σ_a²·I₃,  σ_g²·I₃,  σ_bg²·I₃,  σ_ba²·I₃,  σ_gs²·I₃)    (18×18)
         p     v           θ          b_g          b_a      s_g
```

This saves recomputing an 18×18 matrix product at every 200 Hz predict step.

---

## 7. Coordinate Frames and Transforms

```
World (w) ←── T_wb ── Body/IMU (I) ←── T_C0_I ── Left camera (C0) ←── T_C1_C0 ── Right camera (C1)
```

| Transform | Direction | Storage |
|-----------|-----------|---------|
| `T_wb` | world ← body | `ImuState::T_wb` (SE3d) |
| `T_C0_I = (R_CI, p_CI)` | left camera ← IMU | `StereoRig`, calibration states `θ_CI, p_CI` |
| `T_C1_C0 = (R_S, p_S)` | right camera ← left camera | `StereoRig`, calibration states `θ_S, p_S` |

Both rig transforms come from the config: `T_C0_I = T_BS0⁻¹` and `T_C1_C0 = T_BS1⁻¹ T_BS0`. The filter
updates either when its block is `estimate` (section 13).

**Rigid body.** The right camera ← IMU transform is not a state of its own: it is
`T_C1_I = T_C1_C0 · T_C0_I`, so whatever the filter estimates, the three sensors stay one rigid
body. Kalibr's `T_cam1_imu` in `dso/camchain.yaml` is the same composition of its `T_cn_cnm1` and
`T_cam0_imu` (they agree to 10⁻¹⁵), so it is no independent prior that a separate constraint could
add.

**World → cameras:**
```
p_I  = R_wbᵀ (p_w − p_wb)
p_C0 = R_CI p_I + p_CI
p_C1 = R_S p_C0 + p_S
```

---

## 8. Camera Models and the Stereo Measurement

Each camera has a `CameraModel` with intrinsics `ξ = [fx, fy, cx, cy, d1, d2, d3, d4]`, the last four
being `[k1, k2, p1, p2]` or `[k1, k2, k3, k4]`. For a point `p = [x, y, z]ᵀ` in that camera:

```
Radtan (pinhole with radial-tangential distortion, EuRoC):
  m = (x/z, y/z),  r² = ‖m‖²,  ρ = 1 + k1r² + k2r⁴
  a = m_x ρ + 2 p1 m_x m_y + p2 (r² + 2m_x²)
  b = m_y ρ + p1 (r² + 2m_y²) + 2 p2 m_x m_y
  u = fx·a + cx,   v = fy·b + cy

Equidistant fisheye (Kannala-Brandt, TUM-VI):
  r = √(x² + y²),  θ = atan2(r, z),  d(θ) = θ (1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸)
  u = fx·d·x/r + cx,   v = fy·d·y/r + cy
```

The radtan Jacobian is a product. With `s = 2k1 + 4k2r²` (so that `∂ρ/∂m = s m`),

```
∂(u, v)/∂p = diag(fx, fy) · D · [ I₂  −m ] / z

D = ∂(a, b)/∂m = [ ρ + s m_x² + 2p1 m_y + 6p2 m_x     s m_x m_y + 2p1 m_x + 2p2 m_y  ]
                 [ s m_x m_y + 2p1 m_x + 2p2 m_y      ρ + s m_y² + 6p1 m_y + 2p2 m_x ]
```

The inverse has no closed form: `unproject` solves `(a, b)(m) = ((u − cx)/fx, (v − cy)/fy)` by Newton with `D`.
Far from the axis the polynomial turns around (`d(rρ)/dr = ρ + s r² ≤ 0`) and points outside the field of view
would land inside the image, so the model refuses them. With zero distortion this is the ideal pinhole camera.

The fisheye Jacobian, with `ρ² = r² + z²`, `d' = 1 + 3k1θ² + 5k2θ⁴ + 7k3θ⁶ + 9k4θ⁸` and
`A = d'z/(r²ρ²) − d/r³`:

```
∂u/∂p = fx [ d/r + x²A,   x y A,       −x d'/ρ² ]
∂v/∂p = fy [ x y A,       d/r + y²A,   −y d'/ρ² ]
```

Near the optical axis (`r < 10⁻⁸`) the limit is the pinhole form. Both models are invariant to a
positive scale of `p`, which the inverse-depth triangulation relies on. The fisheye model refuses
points beyond `max_theta` or where `d(θ)` stops increasing, so `unproject` has a unique answer.

**Stereo measurement (4 rows).** A stereo observation is `z = [u_l, v_l, u_r, v_r]`,

```
z_l = π₀(p_C0),     z_r = π₁(p_C1)          (frames of section 7)
```

each row with noise `σ = sigma_pixel`. A feature without a right match (section
15) is a left-only observation with the 2 rows `z_l`.

The earlier model used 3 rows, `[u_l, v_l, u_r]`, and assumed `v_r = v_l`. That holds only for a
perfect rectification. The former rectified TUM-VI pair had a residual vertical offset of about 0.24 px
between the cameras (the 4-row filter splits it into mean `v` residuals of +0.12 px left and
−0.12 px right). With `v_r` as a row and `T_C1_C0` estimated, the offset is absorbed and the mean
`v_r` residual in the rooms drops from 0.10–0.16 px to 0.003–0.015 px. The cost is in section 16: the left and right vertical
errors are correlated, while the model treats the 4 rows as independent.

**Stereo triangulation**, used as the initial guess: the guided matcher (section 15) returns the inverse
range `λ` of the curve point nearest the match, and the initial point is `b/λ` on the left ray `b` (3 m for a
left-only feature). The filter re-triangulates over the whole track (section 10.2).

### 8.1 Several cameras

The rig is a list of **units** (`camera.units` in the config). A unit is a single camera or a stereo pair; the
default is one pair, cam0 and cam1. All images of a frame have one stamp and one exposure time, so one clone of
the body pose serves all units, and each unit `u` has its own chain:

```
p_C0ᵘ = R_CIᵘ R_wbᵀ (p_w − p_wb) + p_CIᵘ,     p_C1ᵘ = R_Sᵘ p_C0ᵘ + p_Sᵘ   (pairs only)
```

An observation carries its unit, and a single camera gives only the 2 rows `z_l`. Tracks stay within a unit:
each has its own tracker with up to `tracker.max_features` tracks, and the ids `u, u + U, u + 2U, …` of `U`
units never collide. A point seen by two units is two tracks. That loses the information that they are the same
point, but uses no measurement twice.

**Calibration states.** Each unit has the states of section 1 for its own cameras, and all share `t_d`:

```
c = [ δθ_CI⁰, δp_CI⁰, (δθ_S⁰, δp_S⁰), δt_d, δξ₀⁰, (δξ₁⁰) | δθ_CI¹, δp_CI¹, (…), δξ₀¹, (…) | … ]
```

A camera has 6 extrinsic and 8 intrinsic states, so the dimension is `1 + 14·cameras`: 29 for one pair and also
for two single cameras. The Jacobian of an observation is zero in the columns of the other units. One pair has
the order of section 1.

**Observability is unchanged.** With `N` the global translation and yaw, a camera sees the states only through
`p_I = R_wbᵀ(p_w − p_wb)`, and `(∂p_I/∂x) N = 0` with the first estimates of section 10.7. The chain of the unit
multiplies this from the left: `H N = Jᵘ (∂p_I/∂x) N = 0` for every `u`. The test
`HoldsWithSeveralCameraUnits` checks it for a pair and three single cameras with all extrinsics estimated.

**What single cameras lack.** Without a pair the scale comes from the IMU alone and is weakly observed at
constant velocity. Two parts of the system still assume a pair:

- The parallax rule (section 9.1) needs a range. A track without a stereo range counts as 3 m away, so a camera
  far from the scene overestimates the parallax and makes keyframes too often.
- The dynamic start (section 11.2) needs a pair: `mode: auto` then uses only the static start. The held start
  (section 11.5) needs no camera.

### 8.2 Rolling shutter

A rolling shutter exposes the rows one after the other. With `readout` `t_r` (config `camera.cam<N>.readout`, single
cameras only) and image height `H`, row `v` is exposed at

```
τ(v) = t_r (v/H − ½)
```

from the middle row. The clone is the pose at the middle row, so the time offset `t_d` is that of the middle row and
`|τ|` is at most `t_r/2`. The measured row `v` stands for the row of the prediction: 1 px of noise is 0.04 ms at
`t_r` = 31 ms and 720 rows.

**Row pose.** The clone keeps the motion of the body within the exposure, relative to the middle row:

```
T_row = T_clone Δ(τ),     Δ(τ) = (ΔR, Δp) = T_wb(0)⁻¹ T_wb(τ)
```

`Δ` comes from the corrected IMU readings between the first and the last row, integrated forward and backward from the
state at the middle row, and is interpolated between the readings. The `Sequencer` holds events back by 30 ms, so the
readings of the rows after the middle one are there when the filter gets the frame. The interpolation error is
`a dt²/8` and `ω̇ dt²/8` for a reading interval `dt`: 16 µm at 5 m/s² and 0.03 mrad at 10 rad/s² for 5 ms. A constant
rate and velocity would leave 0.6 mm and 1.2 mrad at the first and last row; the filter falls back to that only if
the readings have a gap. The error of the velocity estimate is not modelled in `Δ`; 0.05 m/s is 0.8 mm.

**Jacobian.** The measurement is linearised at `T_row`. With right perturbations and `Δ` constant,

```
δp_row = δp_c − R̄ [Δp]× δθ_c,     δθ_row = ΔRᵀ δθ_c
```

where `R̄` is the first estimate of the clone. `Δ` lives in the body frame, so a global translation or yaw moves
`T_row` and the clone together and `H N = 0` still holds (test `HoldsWithARollingShutter`).

In simulation (`RollingShutterModelIsConsistent`: front and back camera, 31 ms, fast motion, 4 runs) the position
NEES is 3.2 with the model and 358 without it, where 3 is ideal. The position RMSE is 13 and 122 mm. The motion of the
simulator is smooth, so the constant rate and velocity do as well there as the readings.

**Tracker.** The motion prior (section 17) is the camera motion between the middle rows of two frames. A feature that
moves from row `v₀` to `v₁` is exposed at `τ(v₀)` and `τ(v₁)`, so the prediction, the epipolar gate and the reference
patches use

```
T_row1,row0 = M₁(τ(v₁))⁻¹ T_c1c0 M₀(τ(v₀)),     M(τ) = T_CI Δ(τ) T_CI⁻¹
```

`v₁` of a prediction depends on the prediction. Each pass reduces the error by the factor `ω f t_r/H`, 0.03 at 3 rad/s
on the Hilti 2026 images, so two passes are enough. The gate uses the measured row. The newest image is tracked before
the readings of its lower half have arrived; for these rows the newest reading is held, with an error of up to
`ω̇τ²/2`, 0.3 px at 10 rad/s². This moves only the start of the search and the gate, not the filter's row poses.

---

## 9. Keyframe Window — Stochastic Cloning

The estimator state is the IMU error state, N cloned IMU poses and M Schmidt landmarks
(section 10.6):

```
x = [ x_I (18) | k (0/15) | c (0/29) | δp_c1, δθ_c1 | … | δp_cN, δθ_cN | δp_f1 … δp_fM ]
```

**Cloning** (once per stereo frame). The clone is a copy of the current pose, so with
`J = [I₃ 0 0 0 0 0 ; 0 0 I₃ 0 0 0]` (rows δp, δθ of x_I; with an estimated time offset J gets a
`t_d` column, section 13.2):

```
P ← [ P      P Jᵀ_full ]
    [ J P    J P_II Jᵀ ]
```

which encodes perfect correlation between the new clone and the current pose.

**Propagation** only touches the IMU block and its cross terms:
`P_II ← Φ P_II Φᵀ + Q_d`, `P_IC ← Φ P_IC`; clone rows are unchanged (with IMU intrinsics, see
section 5.2).

**Marginalisation** of a clone deletes its 6 rows and columns. This is exact for a
Gaussian, for any clone and not only the oldest: the marginal of a joint Gaussian is the
sub-block of its covariance. The clones that stay keep their first estimates (section 10.7).

### 9.1 Which frames stay

Every stereo frame is cloned. The window holds

- up to `max_keyframes` = 5 **keyframes**, which give the baseline and the overlap of views;
- the **2 newest frames**, which tie the current pose to the one before it in every frame.

A frame is judged when it leaves the two newest. With `K` the last keyframe and `F` the frame, it
becomes a keyframe if one of these holds:

| Rule | Condition | Purpose |
|---|---|---|
| field of view | share of the features of K that F also sees < 0.7 | keep enough common features between keyframes |
| parallax | median of `f ‖π(p + R_FKᵀ t_FK) − π(p)‖` > 10 px | enough baseline to constrain depth |
| time | `t_F − t_K` > 1 s | bound the age of the reference |

`p` is the stereo point of a feature in the camera of K, and `T_FK` the pose of K in F. The
projection `π(R p + t)` shifts for two reasons. With `R p + t = R (p + Rᵀ t)`, dropping the leading R
removes the part due to rotation, which is the same for all depths and says nothing about
depth. What is left is zero for a pure rotation and about `f ‖t‖ / Z` for a sideways motion.

Limits of the parallax rule:

- It is a prediction from the estimated translation and the stereo depth, not a measured image motion. Drift of
  the velocity adds to `t_FK` and can create extra keyframes.
- `f` is `fx` for both image axes. The cameras of TUM-VI and EuRoC have fx ≈ fy.
- When the camera moves forward, points near the centre of the image hardly shift, so the median stays small.
  There the field-of-view rule does the work.

When there are more than 5 keyframes, the one that leaves is the one with the smallest share of its
features visible in the current frame, the oldest of equals. The newest keyframe never leaves,
because it is the reference of the next decision.

### 9.2 Frames that are not keyframes

Their measurements are used before they leave. A track with `m` measurement rows (4 per stereo
and 2 per left-only observation) gives `m − 3` rows after its point is projected out, so a single
stereo frame gives one row at most. An ordinary frame therefore waits for the next one, and both
leave together. Each live track that both have seen gives a residual of up to 8 − 3 = 5 rows from
these two observations, which are then deleted from the track. So after an
update the window has at most 5 + 2 + 1 clones; the extra one is a frame that waits.

**Nothing is used twice.** Split the observations of one track into the set A of the pair and the rest B.
Their noise is independent, and each set is multiplied by the left nullspace of its own `H_f`:

```
r_A° = N_Aᵀ H_xA δx + N_Aᵀ n_A,     r_B° = N_Bᵀ H_xB δx + N_Bᵀ n_B,     E[n_A n_Bᵀ] = 0
```

Each residual is free of the point error and each measurement is in exactly one of them. The price is
information: the joint projection has `m_A + m_B − 3` rows, the two together `m_A + m_B − 6`. The
three missing rows say that A and B see the same point. This is a loss, not an inconsistency.

**Why the short-term part is needed.** A keyframe leaves only when a new one comes. While the camera stands
still, no track ends and no keyframe leaves. Without the pairs the filter then had no update for the
first 4 s of room3 and drifted 0.8 m on the IMU alone.

---

## 10. MSCKF Update — Stereo Reprojection

### 10.1 Observation model

Feature `p_f` (world) seen from clone `i` with pose `(R, p)`; with the frames of section 7,

```
p_I = Rᵀ (p_f − p),   p_C0 = R_CI p_I + p_CI,   p_C1 = R_S p_C0 + p_S
z_i = [π₀(p_C0); π₁(p_C1)]   (4 rows),   or  π₀(p_C0)  (2 rows, left only)
```

Linearising about the triangulated `p̂_f`, with `J₀ = ∂π₀/∂p` at `p_C0` and `J₁ = ∂π₁/∂p` at `p_C1`:

```
r_i = z_i − h(x̂, p̂_f) ≈ H_x,i δx + H_f,i δp_f + n_i,     n_i ~ N(0, σ²I)

          δp              δθ                  δp_f
left:   −J₀ R_CI Rᵀ      J₀ R_CI [p_I]×      J₀ R_CI Rᵀ
right:  −J₁ R_S R_CI Rᵀ  J₁ R_S R_CI [p_I]×  J₁ R_S R_CI Rᵀ

          δθ_CI               δp_CI     δθ_S            δp_S    δξ₀     δξ₁
left:   −J₀ R_CI [p_I]×      J₀        0               0       J_ξ0    0
right:  −J₁ R_S R_CI [p_I]×  J₁ R_S    −J₁ R_S [p_C0]×  J₁      0       J_ξ1
```

Right perturbation throughout (`R ← R Exp(δθ)`, likewise `R_CI` and `R_S`). `H_f,i` is minus the
position block, which the unit tests check. The clone and feature factors (`Rᵀ` and `p_I` inside
them) use first estimates (section 10.7); `J₀`, `J₁`, the calibration columns and the residual use
the current estimates. The time offset has no measurement column; it enters through the clone
(section 13.2). Every block is checked against finite differences to a relative error below 10⁻⁶.

### 10.2 Triangulation

Inverse-depth least squares (Levenberg-Marquardt) anchored at the left camera of the first in-window observation,
`p_A = (1/ρ)[α, β, 1]`, over all rows of all observations, seeded with the stereo point. Both
camera models are invariant to a positive scale, so each row is `π(R [α, β, 1] + ρ t)`. Rejected if the normal matrix is
ill-conditioned, the depth is outside [0.2, 60] m, or the RMS reprojection error exceeds 3 px.

### 10.3 Nullspace projection

Stack all observations of the track: `r = H_x δx + H_f δp_f + n` (m = 4 rows per stereo and 2
per left-only observation).
Let `A` (m × (m−3)) span the left nullspace of `H_f` (from the Householder QR of
`H_f`). Then

```
r_o = Aᵀ r = Aᵀ H_x δx + Aᵀ n,     cov(Aᵀ n) = σ² I    (A has orthonormal columns)
```

so the feature error is removed without putting the feature in the state. This is
algebraically the same as a SLAM update with the feature followed by marginalising it
(Yang, Maley & Huang, IROS 2017); `schmidt_msckf_test` checks the equivalence numerically.

### 10.4 Gating, compression and update

- **χ² gate**: `γ = r_oᵀ (H_o P H_oᵀ + σ²I)⁻¹ r_o < χ²₀.₉₅(m−3)` (Wilson–Hilferty quantile).
- **RMS gate** (`estimator.gate_rms_px`, 0.5 px on TUM-VI, off by default): a track that passed the
  χ² gate is rejected if `‖r_o‖ / √(m−3)` exceeds the threshold. For a correct track `r_o` is noise
  only, so its RMS measures the tracking error directly. Unlike γ it does not scale with
  `sigma_pixel` or with `P`, so the threshold can be set from the measured tracker error while
  `sigma_pixel` stays loose enough for the χ² gate. In the unit test a 0.8 px gate rejects 93.5 %
  of tracks with a 2 px outlier and 0.05 % of good tracks. On TUM-VI magistrale 2, the gate together
  with the fix to the stereo sub-pixel step, `sigma_pixel` 1.0, ten keyframes and no landmarks took
  the end yaw error from 36.7° to 3.9° (ATE 12.1 m → 3.5 m). It was 0.8 px until the reference patches (§21)
  lowered the tracker error. 0.5 instead of 0.8 px gives an ATE ratio of 0.94 over 21 sequences (95 % interval
  0.86–1.02): magistrale 1 falls from 1.52 to 1.12 m, corridor 2 rises from 0.16 to 0.27 m.
  The gate assumes that the state is good. When more than half of the tracks that reach it exceed the limit, counted
  with a memory of 1 s, it is the state that is wrong, and rejecting its tracks would keep it wrong. The gate then
  stays open until most tracks agree again. A Hilti 2026 recording diverged without this: 4 s after the start the
  gate rejected 56 % of the tracks, and soon all of them. In the other runs this share rarely exceeds 40 % (§13.4).
- **Shift gate** (`estimator.shift_gate_min_range`, 5 m on TUM-VI, off by default): where a near edge
  crosses a far one, the tracker sees a corner that is no point. From left to right it moves with one
  edge, over time with the other, so its stereo depth and its depth from motion disagree. The
  residual can still pass both gates above. The gate tests this one direction. A common shift `b` [px]
  of all right observations along the baseline adds `b s` to the residual, `s` = 1 on the `u_r` rows;
  after the projection `c = Q₂ᵀ s`. Without a shift `cᵀ r_o` has zero mean and variance
  `cᵀ H_o P H_oᵀ c + σ_g² cᵀc`, and the track is rejected if

```
(cᵀ r_o)² > t² (cᵀ H_o P H_oᵀ c + σ_g² cᵀc),   t = 2,  σ_g = 0.3 px
```

  (`shift_gate_sigmas`, `shift_gate_noise_px`). In the unit test it rejects 81 % of the tracks with a 4 px
  shift and 5 % of the good ones, as expected at 2 σ. It applies only beyond 5 m from the body: on nearer
  points it turned the heading on corridor 2 by 1.0–1.7° and made the ATE 2.4 times worse. The cause
  of that is not known. ATE ratio to the filter without the gate, 12 TUM-VI sequences, 3 runs each
  (bootstrap over runs):

| | ATE ratio |
|---|---|
| Slides 3 | 0.63 (2.09 → 1.36 m) |
| Slides 1 | 0.81 |
| Slides 2 | 0.92 |
| Corridors 1 / 2 / 3 / 4 | 1.25 / 1.02 / 0.88 / 0.93 |
| Rooms 1 / 2 / 3 / 4 / 5 | 1.14 / 0.92 / 0.97 / 1.02 / 0.99 |
| Mean of 12 | 0.94 (0.89–1.00) |
| Without slides 1 and 3 | 1.00 (0.94–1.06) |

  The gain is on slides 1 and 3, which cross a hall where a bridge and stairs stand in front of a glass
  roof. The 5 m were chosen on slides 2, 3 and corridor 2; other limits, `t` and `σ_g` were not tried
  with it. EuRoC is not tested, so `config/euroc.yaml` leaves it off.
- **Minimum support** (`estimator.min_update_tracks` = 5; 0 turns it off): an update with fewer accepted
  residuals (tracks plus landmark observations) than this is skipped. One stereo track of k
  observations gives `4k − 3` rows and is valid information if its matches are right and its point
  is fixed, but with one or two tracks no other track can expose a wrong match or a moving point
  that passes the gates. In a skipped update nothing is applied: `δx = 0`, `P` keeps its predicted
  value and the residuals of the leaving frames are dropped, so information is lost, never counted
  twice. A low count does not by itself mean a poor image: a track is used when it ends or its
  frames leave the window, so with 300 points in view about a quarter of the updates on TUM-VI
  slides 3 still use one to three tracks. The minimum is there for the cross-check, not for a
  measured gain: the ATE did not change significantly (section 18, last table).
- **Compression**: if the stacked track rows outnumber the clone and calibration columns, thin QR `H = Q₁ T_H` and use
  `(T_H, Q₁ᵀ r)`. Lossless because `Q₁ᵀ n` keeps covariance σ²I.
- **Update**. The clone measurement has zero IMU columns, so H is built over the clone
  columns C only (each track over just the clones that observed it), plus the 29 calibration
  columns when they are in the state:

```
P Hᵀ = P[:, C] H_Cᵀ,   S = H_C P_CC H_Cᵀ + σ² I,   K = P Hᵀ S⁻¹,   δx = K r
P ← P − K (P Hᵀ)ᵀ,  then  P ← ½(P + Pᵀ)
```

  For the optimal gain this equals the Joseph form exactly, with one n×m×n product
  instead of three n³ ones. Corrections go to the IMU state and every clone
  (`R ← R Exp(δθ)`).
- **Consider states.** Calibration blocks in `consider` mode, and all landmarks, get gain 0
  (section 10.6). The calibration block sits between active states, so the update uses a mask:
  with A the active and C the consider indices,
  `K_A = (P Hᵀ)_A S⁻¹`, `P_AA ← P_AA − K_A (P Hᵀ)_Aᵀ`, `P_AC ← P_AC − K_A (P Hᵀ)_Cᵀ`, `P_CC` unchanged.
  It equals the contiguous Schmidt update when the active states come first (unit-tested).
  `fixed` blocks are inactive and have zero variance, so they are neither corrected nor
  correlated with anything.

### 10.5 When tracks are used

A track is processed when it is lost, when a keyframe that has seen it is about to be
marginalised, or when it is promoted to a landmark (section 10.6). It needs at least
`min_track_length` in-window observations. Pairs of ordinary frames add a residual of up to 5
rows for each live track that both have seen (section 9.2).

### 10.6 Schmidt landmarks

The full state is `x = [x_I | clones | f_1 … f_M]`. The IMU state and clones are the
*active* states A; landmarks are *consider* states L (Schmidt-Kalman filter). Clones are
inserted before the landmark block, landmarks are appended after it.

**Promotion (delayed initialisation).** As long as there are fewer than `max_landmarks`
landmarks, live tracks become landmarks: first those that a leaving keyframe has seen, then the
longest ones with at least `min_track_length` observations. A landmark gives a residual in every
frame, while a track has to wait. With the Householder QR of its stacked `H_f`,

```
Qᵀ r = [ r_1 ]  = [ H_x1 ] δx + [ R_f ] δp_f + [ n_1 ]
       [ r_2 ]    [ H_x2 ]      [  0  ]        [ n_2 ]
```

`n_1` and `n_2` are independent with covariance σ²I because Q is orthonormal. The top
rows give `δp_f = R_f⁻¹ (r_1 − H_x1 δx − n_1)`, so the landmark is appended with

```
p̂_f ← p̂_f + R_f⁻¹ r_1,   P_fx = −R_f⁻¹ H_x1 P,   P_ff = R_f⁻¹ (H_x1 P H_x1ᵀ + σ²I) R_f⁻ᵀ
```

and the bottom rows `(H_x2, r_2)`, which are exactly the MSCKF nullspace residual, go
into the update. `n_1` is spent on the landmark and `n_2` on the state, so nothing is
counted twice. The landmark is inserted before the update so the update sees its
cross-covariance. Unit test: delayed initialisation followed by an optimal update gives the
same joint posterior as EKF-SLAM with a flat prior, to 1e-10.

**Observations.** A landmark seen in the current frame gives a 4-row (or 2-row, left only)
residual against the newest clone (which equals the current pose): `H = [H_pose on π_N, H_f on f_j]`,
gated with χ²₀.₉₅ of its row count. A landmark that fails the gate, or that the tracker lost, is marginalised.

**Schmidt update.** With `K = [K_A; 0]`, `K_A = (P Hᵀ)_A S⁻¹` and `S = H P Hᵀ + σ²I`, the
Joseph form `(I − KH) P (I − KH)ᵀ + σ² K Kᵀ` expands, block by block, to

```
P_AA ← P_AA − K_A S K_Aᵀ,     P_AL ← P_AL − K_A (H P)_L,     P_LL ← P_LL
```

and the landmark means are not changed. Because the Joseph form is the true error
covariance for any gain, the filter stays consistent. It is suboptimal: P_AA(Schmidt) ⪰
P_AA(EKF-SLAM). Both properties are unit-tested.

**Cost.** H is sparse (track rows touch the clone columns, each landmark row block touches
6 + 3 columns, both also the calibration columns when present), so `P Hᵀ` and `S` are formed block by block. Track rows are QR-compressed
over the clone (and calibration) columns before they are stacked with landmark rows.

### 10.7 First-estimates Jacobians

Stereo-inertial measurements do not depend on global position or on yaw about gravity. With
`ĝ` the gravity axis, these four directions of the error state are, per block,

```
N:   δp = [I₃ | ĝ×p],  δv = [0 | ĝ×v],  δθ = [0 | Rᵀĝ],  δb = 0      (clones the same)
     δp_f = [I₃ | ĝ×p_f]
     IMU intrinsics, calibration = 0
```

The filter gains no information along N if `Φ N_k = N_{k+1}` and `H N = 0`. N depends on
the state it is taken at. When each Jacobian uses the latest estimate, every update moves N,
the products are no longer zero, and the filter gains false yaw information (Li & Mourikis,
IJRR 2013). Evaluating every state at its *first* estimate keeps N fixed:

- **Φ** for a step `x0 → x1` uses `x0` as it was predicted, before the update that followed:

```
Φ_θθ = R1ᵀ R0
Φ_vθ = −[v1 − v0 − g dt]× R0
Φ_pθ = −[p1 − p0 − v0 dt − ½ g dt²]× R0
```

  The other blocks are those of the RK4 integration. At the actual start state these
  expressions equal the integrated ones.
- **Clones** are linearised at the pose they had when cloned (the predicted pose).
- **Landmarks** are linearised at the triangulated point used for their initialisation,
  because `P_fx = −R_f⁻¹ H_x1 P` was formed there.
- **Bias, scale and intrinsics** columns of F and B use one fixed linearisation point for the whole
  run (below).

The residual and `J_π` still use the current estimates. `H N = 0` does not depend on `J_π`,
which multiplies from the left.

**The contract and its test.** The table of first estimates per state block is at the top of
`schmidt_msckf.hpp`. Each value and its first estimate share one type, `Estimate<T> {value, first}`
(IMU, clone pose, landmark point), and `unobservableDirections` builds N block by block in a switch
without a default, so a new state block does not compile until its row of N is decided. Every step
of the filter is a linear map of the error state, and the contract is one identity per kind:

```
predict           Φ N(x̄_k) = N(x̄_k+1)       (Φ includes the Γ columns of the IMU intrinsics)
clone, promotion  A N(x̄) = N(x̄')            (A: the augmentation, δx' = A δx + independent noise)
removal           S N(x̄) = N(x̄')            (S: the selection that deletes the block)
update            H N(x̄) = 0                 (stacked rows after projection and compression)
```

For the promotion, `A = [I; −R_f⁻¹ H_x1]`, and `Q₁ᵀ(H_x N_x + H_f N_f) = 0` gives
`−R_f⁻¹ H_x1 N_x = N_f(p̄_f)`: the identity holds because the first estimate `Landmark::point.first` is the point `H_f`
was evaluated at, not the corrected `p_new`. For a clone with the time offset in the state the selector also has the
columns `v̂ δt_d` and `ω̂ δt_d`; they meet the zero row of `t_d` in N.

`FirstEstimateContractTest` records every step of a 20 s simulator run (pair tracks, keyframes
leaving, landmark promotion and removal, χ² and RMS gate rejections) and checks each identity: the
largest violation is 5·10⁻¹⁶ (predict), 1·10⁻¹³ (augmentation), 1.4·10⁻¹² (update) and 0
(removal), against a bound of 10⁻⁹; the same with all calibration and IMU intrinsics states in P,
in estimate and in consider mode. The update is checked row by row, `‖h_i N‖ / ‖h_i‖`, so a single
bad row is not diluted by the others. The norm of a row is floored at 10⁻³ of the largest: `H N = 0`
makes H rank deficient, so the QR compression of the track rows leaves rows of pure round-off
(about 10⁻¹⁵ ‖H‖) that give O(1) relative to their own norm whatever H is. The test also checks that
the dimension of the view equals that of P and of the matrix of each step, which catches a state
block missing from the layout. Negative controls evaluate N with the IMU, all clones or all
landmarks at their current value instead: the largest violation over the run is then 8·10⁻³ to
0.7. So the test detects a first estimate that is wrong for a whole category; a single clone with
the wrong first estimate is not tested separately. The full-state yaw test
(`FirstEstimatesJacobiansKeepYawDirectionOfFullState`) now compares `P_b − P_a` with `s² n̄ n̄ᵀ`, n̄ the
yaw column of N at the first estimates, to 5·10⁻¹⁰ relative, instead of comparing n with the
directions at the current estimates to 0.02.

**Bias, scale and intrinsics.** At a constant reading and temperature a bias error and an error of the sensor
matrix cannot be told apart. They cancel in the corrected reading along

```
gyro:    (I + D_g) δb_g = δD_g (ω_meas − b_g)      (δD_g from δs_g and δm_g)
accel:   (I + D_a)(δb_a + ΔT δk_a) = δD_a (a_meas − b_a − ΔT k_a)      (δD_a from δd_a)
```

These directions depend on the biases, `s_g`, `m_g`, `d_a` and `k_a`, so updates move them and the filter can
gain false information on how an error splits between bias and sensor matrix. Φ and Γ are the
identity on these states, so `Φ N = N` needs the *same* linearisation point in every step. The last
predicted value is not enough: it equals the current estimate, because prediction does not change
them. The filter therefore keeps one `ImuPropagator::LinPoint {b_g, s_g, m_g, b_a, d_a, k_a}`, taken at
initialisation, for every bias, scale and intrinsics column of F and B: `−(I + D_g)` and
`diag(ω_meas − b_g)`, `O(ω_meas − b_g)` for the gyro, and `−R(I + D_a)` and `R L(a_meas − b_a − ΔT k_a)`
for the accelerometer. The nominal state still uses the current estimates. The price is a relative error
in those columns of the size of the change in the estimates since the start. When the reading
changes, the directions are observable and there is nothing to protect. A unit test integrates 1 s of a constant
reading with an update halfway that moves the biases and intrinsics: with the fixed point the
transition `[[Φ, Γ], [0, I]]` maps the fifteen directions of `m_g`, `d_a` and `k_a` onto themselves to 10⁻¹², with the current
estimates they move by more than 10⁻⁵.

Before the IMU intrinsics existed only the gyro pair `δb_g = diag((ω_meas − b_g)/(1 + s_g)) δs_g`
was protected, by the initial `b_g` and `s_g`. This keeps the math consistent but has no measurable effect. On TUM-VI rooms 1–3 with
six start frames each, ATE, yaw NEES and the final scale agree with the version that uses the
current estimates to the digits in section 5.1. In the simulator (50 × 300 s, 0.14 % on z)
position / orientation / yaw NEES is 2.93 / 2.93 / 0.90 instead of 2.95 / 2.93 / 0.90, and the NEES
of the z scale 1.17 instead of 1.10. So it does not explain the overconfident scale on real data.

**Effect.** Measured while both variants existed in the code. Simulator, 50 runs of 300 s, σ = 1 px, 20 landmarks. The table gives the mean
NEES over the last 100 s of the 300 s, where the false information has built up (95 % band
for a single time: [2.36, 3.72] for position and orientation, [0.65, 1.43] for yaw):

| Jacobians | position | orientation | yaw | orientation RMSE, last 10 s |
|---|---|---|---|---|
| latest estimates (before) | 3.58 | 4.96 | 2.87 | 2.10° |
| first estimates | 3.01 | 2.98 | 0.90 | 0.96° |

Averaged over the whole 300 s, position / orientation / yaw NEES is 3.21 / 3.81 / 1.77 with
the latest estimates and 2.97 / 2.96 / 0.91 with the first estimates.

This holds for the simulator, whose noise matches the filter's model. On real data the
filter is still overconfident, for other reasons: see §10.8.

**Cost of first estimates.** *A study that is finished. Its diagnostics and switches are no longer in
the code; their last version is `src/schmidt_msckf.cpp` at commit dff65de.* A first estimate differs
from the current one by a gap `x̄ − x̂`, so the Jacobian used, `H(x̄)`, differs from the one at the
current estimate by `ΔH = H(x̂) − H(x̄)`. To first order the residual then carries the extra term
`ε = ΔH x̃`, with `x̃` the error of the current estimate. Its size was measured by ε itself (in the
simulator) and by its share of the innovation covariance, `ρ = var(unmodelled part) / tr(S)`.

For a landmark the variance is `tr(ΔH P ΔHᵀ)`. The point of a track is not in the state: it is
triangulated, so to first order `p̃ = −A(H_x x̃ + n)`, `A = (H_fᵀ H_f)⁻¹ H_fᵀ`, and the projected
rows carry

```
Q₂ᵀ(ΔH_x x̃ + ΔH_f p̃) = Q₂ᵀ(G x̃ + B n),     G = ΔH_x − ΔH_f A H_x,   B = −ΔH_f A
var = tr(Q₂ᵀ G P Gᵀ Q₂) + σ² ‖Q₂ᵀ B‖²_F
```

The cost would be material above the thresholds below. None is reached:

| | threshold | simulator, 50 × 300 s | TUM-VI |
|---|---|---|---|
| median ρ, track rows | 0.05 | 7.0·10⁻⁶ (p95 9.4·10⁻⁵, max 3·10⁻³) | about 2·10⁻⁴ on magistrale 2, less on rooms 1–3 |
| median ρ, landmark rows | 0.05 | 1.6·10⁻⁷ (p95 2.3·10⁻⁵) | |
| mean ε per clone | 0.05 px | median 0.0015 px, p99 0.021 px; 0.06 % of clones above | |
| RMSE, true-state Jacobians / first | below 0.91 | position 1.01 (95 % CI 0.98–1.05), orientation 1.08 (1.00–1.16) | |
| yaw change, latest vs first | 5° | | magistrale 2: 0.06° |

The TUM-VI ρ is the pose term as measured (3.2·10⁻⁵ on magistrale 2) times 5–6, the ratio of the full
ρ to the pose term in the simulator and on EuRoC V1_01. The reason for the small cost is the size of
the gap: 0.4 to 0.9 mrad and 3 to 6 mm in the median in the simulator. With focal length f, angular
gap δ, angle error σ_θ and pixel noise σ,

```
ρ ≈ (f δ σ_θ / σ)² ≈ (458 · 6·10⁻⁴ · 0.01 / 1)² ≈ 7.5·10⁻⁶,      ε ≈ f δ θ̃ ≈ 0.003 px
```

in line with the measurement. With the latest-estimate Jacobians instead, mean NEES over the last
100 s of the simulator runs rises from 3.2 / 3.0 / 0.9 to 4.7 / 8.0 / 5.9 (position / orientation /
yaw) and the final orientation RMSE from 1.0° to 2.8°, while the ATE of the TUM-VI rooms (nine starts
each) changes by less than 1 %.

So the contract prevents false yaw information that the simulator shows clearly, and costs nothing
measurable. There is no case for changing `H` away from the first estimates (FEJ2 or other).

### 10.8 Consistency on real data (TUM-VI)

On TUM-VI rooms 1–3 the errors are larger than the filter's covariance says. This section
describes the filter before the sensor-model work; the accelerometer scale it diagnoses below is
now estimated (section 14), which lowers the median position NEES of rooms 1–6 to 25, still far
from consistent. Median NEES (a consistent filter has about 0.45 for yaw and 2.4 for position),
mean over 6 start frames:

| Room | IMU data | yaw NEES | yaw outside 3σ | position NEES | ATE |
|---|---|---|---|---|---|
| room1 | as recorded | 7.1 | 34 % | 100 | 0.150 m |
| room1 | scale corrected | 1.9 | 1 % | 63 | 0.126 m |
| room2 | as recorded | 1.3 | 13 % | 91 | 0.136 m |
| room2 | scale corrected | 0.9 | 4 % | 75 | 0.130 m |
| room3 | as recorded | 5.7 | 38 % | 10 | 0.100 m |
| room3 | scale corrected | 3.5 | 19 % | 8 | 0.071 m |

"Scale corrected" multiplies the recorded gyro z by 1.0014 and accelerometer x and y by
1.005–1.009, and interpolates the IMU to each image time. The scales were fitted to the mocap
(the accelerometer ones on the other two rooms, the gyro one on all three), so this is a
diagnosis and not a result the filter can reach by itself.

**Yaw: gyroscope scale error.** The model `ω_m = ω + b_g + n_g` has no scale term. Fitting
`ω = (I + S) ω_m + b` to the mocap rotation over 2 s windows, without the filter, gives
`S_zz` = 1.37 ± 0.30, 1.43 ± 0.72 and 1.39 ± 0.42 (× 10⁻³) in the three rooms. The yaw error
is then `S_zz` times the net rotation, 0.5° per turn, while the filter's random-walk model
grows with √t. Scaling `ω_z` by 0, 0.7, 1.4 and 2.1 × 10⁻³ lowers the yaw NEES step by step in
all rooms, and −1.4 × 10⁻³ raises it.

The simulator shows the same direction but a much smaller effect. With a yaw rate that
changes sign, ±1.4 × 10⁻³ raises the mean yaw NEES from 0.73 to 1.02 and 1.23 (6 runs), and
without landmarks from 0.84 to 1.06. With
its default, nearly constant yaw rate nothing changes (0.54 and 0.53), as expected if the gyro
bias absorbs the error. So scale error alone may not explain the full size on real data.

**Position: only partly explained.** One test replaces the pixels by projections from the mocap
poses, with the corrected IMU, and adds either the measured tracking errors (control) or 0.5 px
white noise. Position NEES, one run per room:

| Pixels | room1 | room2 | room3 |
|---|---|---|---|
| real | 64 | 54 | 9 |
| projected + measured errors (control) | 67 | 65 | 11 |
| projected + white noise | 20 | 21 | 25 |

So the measured tracking errors raise the position NEES about three times in rooms 1–2, but not
in room3. The 20–25 that is left is not a measured floor: errors of the mocap pose shift all
projected pixels of a frame together, which the test itself adds. The control does not
reproduce the yaw of room2 (yaw NEES 7.9 instead of 0.7), so this test says nothing about yaw.
Accelerometer x and y scale errors of 0.4–1.0 % also contribute, mostly in room1; the mocap
scale could cause the same fit.

**Ruled out as the main cause.** Gravity tilt of the mocap frame (≤ 0.11°), camera–IMU time offset
(≤ 0.6 ms), initial covariance (100 times the orientation variance lowers yaw NEES by 25–53 %, position NEES by at most 13 %), and holding the last IMU reading until the image time. The
measured tracking errors are strongly correlated in time, about 0.8 from one frame to the next and
0.06 after 10 frames, while the filter treats them as independent. But AR(1) pixel noise with that
correlation (0.8 per frame, σ 0.55 px) raises the simulator's position NEES only from 1.3 to 2.0.

**Reference quality.** The mocap orientation jitters by about 0.15° per sample (median), five times the
filter's roll/pitch σ, so roll/pitch NEES cannot be judged with it. The yaw numbers above
use a mocap orientation smoothed with the gyro. Roll/pitch NEES stays at 20–50 even then, and
at 10–33 after also fitting a constant frame misalignment. That part is not explained either.

Larger noise settings do not replace a better model. Three times the gyro noise with
`sigma_pixel` = 3 gives yaw NEES 2.9 / 0.2 / 3.1 and position NEES 28 / 20 / 6, with ATE
between 11 % better and 7 % worse (one run per room). It would make the filter underconfident where its
model holds, as in the simulator.

### 10.9 Effect of the keyframe window

TUM-VI rooms 1–3, mean over six start frames. "Before" is a window of the 11 newest frames.
ATE and RPE as in CI; NEES is the median over time, and a consistent filter has about 2.4 for position and 0.45
for yaw.

| Room | Window | ATE | RPE, translation | RPE, rotation | position NEES | yaw NEES | yaw outside 3σ |
|---|---|---|---|---|---|---|---|
| room1 | before | 0.142 m | 0.0141 m | 0.382° | 92 | 4.6 | 13 % |
| room1 | keyframes | 0.137 m | 0.0131 m | 0.371° | 89 | 2.3 | 6 % |
| room2 | before | 0.137 m | 0.0142 m | 0.521° | 93 | 2.0 | 5 % |
| room2 | keyframes | 0.109 m | 0.0129 m | 0.515° | 74 | 9.5 | 42 % |
| room3 | before | 0.064 m | 0.0122 m | 0.557° | 8.3 | 2.3 | 14 % |
| room3 | keyframes | 0.066 m | 0.0105 m | 0.540° | 9.4 | 1.4 | 1 % |

Translation RPE improves by 7–13 % in every room. ATE improves
clearly only in room2. In room1 the sign depends on the machine, see below.
There are 7–12 keyframes per second, the window covers 0.5–0.8 s instead of 0.5 s, and parallax is the most frequent
rule (77–94 % of the keyframes). The time rule almost never fires while moving. An update takes
0.47 ms instead of 0.76 ms, because there are 7 or 8 clones instead of 11.

The table is from an Apple-silicon Mac. The CI machine (Linux) gives, before → keyframes:

| Sequence | ATE | RPE, translation | RPE, rotation |
|---|---|---|---|
| room1 | 0.133 → 0.140 m | 0.0144 → 0.0135 m | 0.385° → 0.373° |
| room2 | 0.148 → 0.122 m | 0.0144 → 0.0131 m | 0.524° → 0.514° |
| room3 | 0.063 → 0.063 m | 0.0121 → 0.0104 m | 0.564° → 0.541° |
| V1_01_easy | – | 0.0246 → 0.0255 m | 0.254° → 0.249° |
| V1_02_medium | – | 0.0247 → 0.0248 m | 0.200° → 0.234° |

On EuRoC (one run each, thresholds not tuned there) the keyframes bring no gain, and the rotation RPE of
V1_02 is 17 % worse.

**What gives the gain.** Earlier landmarks alone, with 11 clones, improve RPE by 2–8 % but
not ATE. Widening the plain window to 17 clones (0.8 s, room2, one run) made ATE and RPE worse
(0.140 m, 0.0180 m). So in room2 the better ATE comes from which frames are kept, not from the longer time span.

**Thresholds** (one start frame per room, prototype). ATE / yaw NEES:

| Rule | room1 | room2 | room3 |
|---|---|---|---|
| **overlap 0.7, parallax 10 px** | 0.134 / 2.4 | 0.109 / 11.0 | 0.063 / 0.4 |
| overlap 0.7, parallax 20 px | 0.147 / 2.3 | 0.102 / 18.1 | 0.074 / 0.5 |
| overlap 0.5, parallax 40 px | 0.142 / 3.4 | 0.110 / 15.6 | 0.071 / 0.6 |
| overlap 0.7 only | 0.149 / 1.0 | 0.101 / 20.3 | 0.082 / 0.3 |

**Known limitation: yaw in room2.** The yaw error grows to about 3° while the filter claims 1°. The
keyframes are not the cause: a plain window of 17 clones, which covers the same 0.8 s, has the same
yaw NEES (11.8, against 1.6 with 11 clones and 11.0 with keyframes). With the accelerometer scales
corrected as in section 10.8 it drops from 11.0 to 5.9, so part of it is an error of the IMU model
that a longer window exposes. The rest is not explained. Changes of exposure are not the cause: the
yaw error changes as much near them as elsewhere (0.164° and 0.165° rms per 0.5 s).

In the simulator, where the model holds, the filter stays consistent: 50 runs of 300 s with a 0.14 %
gyro scale error on z give position / orientation / yaw NEES 3.36 / 3.12 / 1.04, and 0.88 for the z scale (expected 3 / 3 / 1 / 1).

---

## 11. Initial Covariance

`P0` should describe the accuracy of the initial state. With ground-truth initialisation on
EuRoC, a cold-start `P0` (1.8° per axis) lets the first second of visual updates move the
attitude by 1–2° per frame. That is not a bug: a consistent filter does the same in
simulation (0.7–0.9° per update) as it uses up a loose prior. It is simply error that a
ground-truth start does not have. With `P0` at 1 cm and 0.18°, 10-frame rotation RPE is
0.27° (V1_01) and 0.28° (V1_02) instead of 0.46° and 0.65°. Tightening further to 1 mm and
0.06° changes the results by less than 2 %.

**Calibration and IMU intrinsics priors** (`calibration:` in the config). They are zero-mean
around the config values, because the datasets ship calibrated data and the states describe the
residual error:

| State | Key | Default σ |
|---|---|---|
| `θ_CI` | `sigma_theta_ci` | 5×10⁻³ rad |
| `p_CI` | `sigma_p_ci` | 3 mm |
| `θ_S` | `sigma_theta_s` | 2×10⁻³ rad |
| `p_S` | `sigma_p_s` | 0.5 mm |
| `t_d` | `sigma_time_offset` (mean `initial_time_offset`, 0) | 2 ms |
| `fx, fy` | `sigma_focal_rel` | 0.3 % of f |
| `cx, cy` | `sigma_center` | 1 px |
| `k1..k4` | `sigma_distortion` | 2×10⁻³ |
| `m_g` | `sigma_gyro_misalign` | 3×10⁻³ |
| diagonal of `D_a` | `sigma_accel_scale` | 5×10⁻³ |
| off-diagonal of `D_a` | `sigma_accel_misalign` | 3×10⁻³ |
| `k_a` | `sigma_accel_temp` (0 = off) | 0.03 m/s²/K |

None of them has process noise: they are constants. This is what makes them overconfident on
real data (section 16).

### 11.1 Start from rest (`initialization.mode: static`)

Without ground truth the first state comes from a window in which the device does not move
(`StaticInitializer`). At rest the corrected readings are `a = g Rᵀe_z` and `ω = 0`, so with the
window means `ā`, `ω̄` and the prior accel bias `b_a0`:

```
ẑ   = (I + D_a)(ā − b_a0) / ‖·‖        gravity axis in the body frame
R   : R ẑ = e_z, smallest rotation      yaw is free, position is zero
b_g = ω̄                                exact for any gyro scale and misalignment
v   = 0,   b_a = b_a0
```

**Covariance.** With `R_true = R̂ Exp(δθ)` and `Z = [ẑ]×`, linearising the accelerometer equation
gives `g Z δθ = −(I + D_a)(δb_a + n̄_a)`. The tilt error is therefore a function of the accel-bias
error. With `J = Z (I + D_a) / g`:

```
δθ⊥  = J (δb_a + n̄_a)
P_θθ = J (P_ba + C_a) Jᵀ + σ_yaw² ẑẑᵀ          P_θ,ba = J P_ba
P_bg = C_g + ω_E² I                             P_vv = σ_v² I
```

`P0` is not diagonal: tilt and horizontal accel bias are fully correlated until motion separates
them, and the filter then corrects both at once. The Schur complement of the `[θ, b_a]` block is
`J C_a Jᵀ + σ_yaw² ẑẑᵀ`, so `P0` is positive definite for any `P_ba`, and a looser bias prior
widens only the correlated direction. Yaw is the rotation about `ẑ`: its variance does not
touch the tilt. `ω_E` = 7.3×10⁻⁵ rad/s is the Earth rate, which the model ignores.

**Accel-bias prior.** It sets the tilt accuracy: `σ_tilt = σ_ba / g`. `accel_bias_sigma` is the
turn-on bias spread of the sensor: 0.2 m/s² for the ADIS16448 of EuRoC (20 mg), which gives
1.17°. The biases the filter converges to on V1_01, V1_02 and V2_01 are within 0.17 m/s² per
axis. The ground-truth bias of V1_01 (0.55 m/s² on y) is not a reference: the filter settles at
0.12–0.17 m/s² (σ 0.008) from a ground-truth start as well, and the difference, about 0.4 m/s²,
is 2.4° of tilt, the size of the offset between the ground-truth attitude of V1_01 and the
filter's (1.7–2.9° throughout the sequence).

**Variance of the means.** `C_a` and `C_g` are **measured**, from the spread of ten sub-window
means (9 degrees of freedom; with five, one start in five would underestimate the variance by
more than 2.5×), with the white-noise value `σ²/T` as lower bound. A platform at rest can
vibrate: EuRoC stands still for about 4 s with the rotors on, and the accelerometer sample σ is
0.2–1.1 m/s² (white noise alone: 0.028), the gyro's 0.014–0.08 rad/s. The 0.1 s means are steady
all the same:

| | at rest (V1_01, V1_02, V2_01, first 3–4 s) | moving |
|---|---|---|
| σ of the 0.1 s gyro means | ≤ 0.013 rad/s | ≥ 0.030 rad/s |
| σ of the 0.1 s accel means | ≤ 0.12 m/s² | 0.07–1.0 m/s² |
| median feature displacement over 1 s | 0.1–1.3 px | > 2 px within 0.25 s |

**Detection.** Rest is decided by the camera and confirmed by the IMU, over a sliding window
(default 1 s): the median displacement of the tracked features, first to last frame and frame
to frame, is below `max_feature_motion`; the spreads above are below `max_gyro_spread` and
`max_accel_spread`; `|‖ā‖ − g|` is below `max_gravity_error`. The camera test is needed because
constant velocity is invisible to the IMU. The IMU sample variance is not tested, because of
the vibration.

**Checks.** Simulation, 1000 starts with random attitude and biases drawn from the prior: tilt
RMS 0.585° per axis (predicted 0.584° for σ_ba = 0.1), 99.4 % of tilt errors inside 3σ. The mean
NEES of (tilt, `b_g`, `b_a`) is 7.09 for 8 degrees of freedom, against 7.03 expected:
`E[σ²/max(s², σ²)]` = 0.888 for the five components whose variance is measured, and the Earth
rate, absent in the simulation, adds 18 % to the `b_g` variance (2·0.888 + 3·0.888/1.18 + 3).

EuRoC, ATE over 11 start frames (every second frame over 1 s, the same frames for both columns),
mean ± standard deviation:

| Sequence | Ground-truth start | Start from rest |
|---|---|---|
| V1_01_easy | 0.078 ± 0.010 m | 0.082 ± 0.008 m |
| V1_02_medium | 0.070 ± 0.004 m | 0.075 ± 0.006 m |
| V2_01_easy | 0.079 ± 0.027 m | 0.079 ± 0.025 m |

A single run says little: on V2_01 a ground-truth start gives 0.043 to 0.123 m depending on the
start frame alone. The start from rest costs 0 to 7 % of ATE. Whether the tracker keeps the
features of the rest window or is restarted with the filter makes no difference (V2_01: 0.079 ±
0.025 m against 0.084 ± 0.028 m), nor does restarting it 1 s after a ground-truth start (0.076 ±
0.020 m).

A start in motion (all TUM-VI sequences) needs the dynamic path (§11.2).

### 11.2 Start in motion: preintegration and the solver

This section is the solver with the poses given; §11.3 is where the poses come from, the joint
adjustment that the runner uses, and the results on TUM-VI.

**Preintegrated readings** (`ImuPreintegrator`; Forster et al., RSS 2015). Between two keyframes
`i`, `j`:

```
R_j = R_i ΔR
v_j = v_i + g Δt + R_i Δv
p_j = p_i + v_i Δt + ½ g Δt² + R_i Δp
```

`ΔR, Δv, Δp` depend on the readings and the biases only, so a solver that changes `v_i`, `g` or
`R_i` never integrates again. They are the end state of the filter's own `ImuPropagator` started at
`(R, v, p) = (I, 0, 0)` with gravity off: the same RK4 on interpolated readings (§3) and the same
intrinsics model. The paper's discrete step holds each reading for one sample; on a handheld motion
at 200 Hz that costs 0.30° in 1 s against 7·10⁻⁴° for RK4 (gyro noise: 0.01°). With the chained `Φ`
and `Q` of that run and the error-state order of §2:

```
J   = Φ[p v θ ; b_g b_a]     ∂(Δp, Δv, Δθ)/∂(b_g, b_a)
cov = Q[p v θ ; p v θ]
ΔR(b) = ΔR Exp(J_θ δb),  Δv(b) = Δv + J_v δb,  Δp(b) = Δp + J_p δb      (δb = b − b̄)
```

Checked: `J` against central differences of a full re-integration, relative error below 10⁻⁴ per
block for 0.05 to 0.5 s; `cov` against 5000 noisy runs, diagonal within 10 %, mean NEES 1.0 ± 0.15;
the first-order bias correction for `|b_g| = 0.037 rad/s`, `|b_a| = 0.11 m/s²` over 0.1 s leaves
1.6·10⁻⁵ m/s, 40 × below the accel noise of the interval.

**Solver** (`DynamicInitializer`). Input: keyframe poses `(R̃_i, p̃_i)` in the first body frame `b0`
(metric: stereo) and the preintegrations between them. Unknowns, in `b0`: `v_0 … v_N`, `g`, `b_g`,
`b_a`. Residuals per pair:

```
r_R = Log( ΔR(b_g)ᵀ R̃_iᵀ R̃_j )
r_v = R̃_iᵀ (v_j − v_i − g Δt) − Δv(b)
r_p = R̃_iᵀ (p̃_j − p̃_i − v_i Δt − ½ g Δt²) − Δp(b)
```

1. `b_g` from `r_R` alone (three unknowns).
2. `v_i`, `g` from `r_v`, `r_p`, which are linear in them. `‖g‖` is free here; it must come out
   within 0.5 m/s² of the known magnitude or the window is refused.
3. Gauss-Newton on everything with `‖g‖` fixed, `g = Exp(E α) g₀` (`E`: two unit vectors normal to
   `g₀`), and Gaussian priors on the biases.
4. World: `z` along `−g`, yaw by the smallest rotation of `b0`, origin at the last keyframe.

**Noise of the residuals.** With `R̃_i = R_i Exp(ε_i)`, `p̃_i = p_i + η_i` (`ε_0 = η_0 = 0`), to first
order

```
r_p ← [Δp]× ε_i + R_iᵀ(η_j − η_i),    r_v ← [Δv]× ε_i,    r_R ← ε_j − ΔRᵀ ε_i
C = blockdiag(cov_i) + G Σ_e Gᵀ        (block tridiagonal: neighbouring pairs share a pose)
```

The shared pose error matters. Over 0.1 s the IMU contributes 4·10⁻⁵ m to `r_p` and vision 4·10⁻³ m,
so vision dominates; and the pose errors telescope (the rotation over the whole window is known to
`√2 σ_θ`, not `√(2N) σ_θ`). With independent pairs (only the diagonal blocks of `C`) the same 400
simulated starts gave a mean NEES per degree of freedom of 0.02 for `b_g` and 0.09 for the velocity
(covariance 10 to 50 × too large), and errors 1.6 to 4 × larger (tilt 0.80°, `b_g` 2.1·10⁻³ rad/s).
`C` is `9N × 9N` (360 rows for 2 s at 20 Hz) and is factored once, densely; one solve takes about
20 ms.

**P0.** With `K = H⁻¹JᵀC⁻¹`, the error of the estimate is `δz = Kν`, so `Cov(δz) = H⁻¹` and
`Cov(δz, ε_N) = K G Σ_e[·, ε_N]`. A gravity error `φ = E α̃` in `b0` is the attitude error
`R_wb0,true = R̂_wb0 Exp(−φ)`, and `R_N,true = R̃_N Exp(−ε_N)`, so in the filter's error state

```
δv = R_wb0 (δv_N + [v_N]× E α̃)
δθ = −R̃_Nᵀ E α̃ − ε_N
```

plus the yaw term `σ_yaw² ẑẑᵀ` as in §11.1.

**Fit check.** The predicted σ come from `H` and `C`, which do not depend on the data, so a wrong
pose cannot show in them. The window is therefore also refused when the weighted squared residual
`χ² = rᵀC⁻¹r + ‖b − b̄‖²_prior` exceeds 1.5 per degree of freedom (`9N + 6 − (3(N+1) + 8) = 6N − 5`,
235 for 2 s at 20 Hz, so one window has σ = √(2/235) = 0.09). Over the 400 simulated starts the
mean is 0.990. One pose off by 4.7 cm is refused with unchanged predicted σ. An interval without
duration or non-finite input is refused before any weight is formed.

**What the window can and cannot fix.** Gravity and the accel bias are separated by rotation only.
In a calm window the bias stays at its prior and the tilt carries `σ_ba / g`, as at rest; the
covariance says so, and the window is refused only if the predicted tilt σ exceeds 1.5° or the
velocity σ 0.1 m/s.

Simulated handheld motion (per axis up to 0.5 m/s, 2.8 m/s², ±8° and 0.6 rad/s), vision noise 2 mrad and 3 mm per
pose, biases drawn from the priors (`σ_ba = 0.1 m/s²`); 400 starts at 2 s, 100 for the other rows:

| Window | Tilt RMS / 95 % | Body velocity RMS | `b_g` RMS | `b_a` RMS | NEES per dof: tilt, v, `b_g`, `b_a` |
|---|---|---|---|---|---|
| 1 s | 0.85° / 1.62° | 0.014 m/s | 1.2·10⁻³ rad/s | 0.142 m/s² | 1.08, 1.12, 0.82, 1.09 |
| 2 s | 0.51° / 0.89° | 0.008 m/s | 5.0·10⁻⁴ rad/s | 0.083 m/s² | 0.99, 0.95, 0.95, 1.00 |
| 4 s | 0.33° / 0.62° | 0.005 m/s | 2.2·10⁻⁴ rad/s | 0.044 m/s² | 1.12, 0.98, 0.99, 0.94 |
| 2 s, 3 × the rotation | 0.27° / 0.54° | 0.010 m/s | 5.5·10⁻⁴ rad/s | 0.039 m/s² | 0.90, 1.06, 1.03, 0.94 |
| 2 s, almost at rest | 0.81° / 1.50° | 0.006 m/s | 5.3·10⁻⁴ rad/s | 0.139 m/s² | 0.92, 1.03, 1.07, 0.99 |

(RMS over three bias axes and two tilt axes: at rest `√2 · 0.58° = 0.83°`.) The errors are compared
in quantities that do not depend on the unobservable yaw of the world: the tilt, and the velocity in
the body frame. The vision noise here is independent between keyframes. Real poses share their
landmarks, so `solve()` also takes the full pose covariance (§11.3).

### 11.3 Start in motion on real data (`initialization.mode: dynamic`)

`DynamicStart` keeps the last 2 s of tracked frames and IMU readings. Once the window is full,
every 4th frame, as soon as the IMU readings have reached that frame:

1. **`StereoWindow`**: the pose of every frame relative to the first from the tracks alone. A bundle
   adjustment over the window (left-camera poses and landmarks in the first camera frame, left and
   right pixel residuals through the rig's camera models, Huber, landmarks eliminated,
   Levenberg-Marquardt). Pixel pairs above 3 × the measured noise are removed and the adjustment is
   repeated, twice. The pose covariance is `S⁻¹` of the reduced system times the variance factor
   `σ̂² = cost / (residuals − unknowns)`, so the pixel noise is measured and not a parameter.
   The result is used only if the adjustment ended at a minimum (see "Convergence" below).
2. **`ImuPreintegrator`** between consecutive frames (§11.2), ends interpolated to the frame stamps.
3. **`DynamicInitializer`** (§11.2) with those poses and their full covariance
   (`C = blockdiag(cov_i) + G Σ_e Gᵀ` with `Σ_e` from step 1, mapped to body poses by
   `ε = R_ic φ`, `η = R_ic(δt − R_i [p_ci]× φ)`). It refuses gross cases by the gravity magnitude
   and gives the start values of
4. **`VisualInertialWindow`**: body poses, velocities, gravity direction, biases and landmarks in one
   problem, with the IMU residuals of §11.2 weighted by the preintegration covariance alone and the
   pixel residuals of step 1. `P0` is the inverse of the reduced Hessian mapped as in §11.2, with
   the rotation error of the last pose now a state: `δθ = φ_N − R_Nᵀ E α̃`.

**Convergence.** Both adjustments stop when a step no longer lowers the cost, when no damping finds
a lower cost, or at the iteration limit. Only the first is a minimum, so the test is made at the
end, whatever stopped the loop: the Newton decrement `bᵀH⁻¹b`, the cost the linear model still
promises (with the landmarks eliminated, `Σ_l b_lᵀV_l⁻¹b_l + gᵀS⁻¹g`). The step `d = H⁻¹b` that is
left has `dᵀHd` equal to it, and `H⁻¹` is the covariance, so a decrement below 0.01 means no
direction is further than 0.1 σ from the minimum. Above it, step 1 gives no poses and step 4
reports `kNotConverged`. On room 1 the median is 2·10⁻⁷ (step 1) and 7·10⁻⁷ (step 4); 1 % of the
joint adjustments end above 90.

**Fit of vision and IMU.** The start of step 4 is the minimum of the pixel cost alone. Adding the
IMU adds `9(N−1)` residuals and 6 prior rows for `3N` velocities, 2 gravity angles and 6 bias
components, and the minimum of the sum is higher by

    Δ = cost(joint minimum) − pixel cost(start) ~ χ²(6N − 11)

when both sets of measurements have the noise they are weighted with (the cost that `k` more
measurements add at the new minimum is χ² with `k` minus the new unknowns degrees of freedom).
`fit_per_dof = Δ / (6N − 11)` has mean 1 and σ `√(2/229)` = 0.09 for 40 frames; a window above
`max_fit_per_dof` = 2 is refused (`kPoorFit`). The IMU residuals themselves are no test: the IMU
is weighted far above the pixels, so they are at most `(6N−11)/(9(N−1))` = 0.65 per component
after the fit, whatever the data. In simulation the mean is 0.93 and the largest of 60 is 1.17
(a few percent low because the start minimises the pixels under the weights of step 1, not of
step 4); readings with a gyro offset of 0.1 rad/s in the second half are refused.

On simulation steps 3 and 4 are two implementations of the same estimate and agree: 60 starts,
tilt 0.225° RMS and velocity 0.0029 m/s for both, NEES per degree of freedom 1.07 to 1.37, pose
covariance of step 1 against the pose errors 0.97, variance factor 0.359 for 0.3 px noise on a
0.5 px scale (expected 0.360).

**TUM-VI rooms, against motion capture.** `euroc_runner --init-eval` attempts a start every 0.2 s
over the whole sequence without running the filter; `scripts/evaluate_init.py` compares the tilt
and the body-frame velocity with the ground truth. The rooms are demanding: the median window
turns by 1.07 rad and moves 1.27 m in 2 s.

What the first version (steps 1 to 3 only, white pixel noise) gave on room 1, 696 attempts:

| | Result |
|---|---|
| Accepted by the fit check (χ² ≤ 1.5) | 87 of 696; median χ² per degree of freedom 2.8 |
| Tilt of the accepted | 0.69° median, 2.19° at 95 %, predicted σ 0.16° |
| Same solver with motion-capture poses in place of vision | 0.29° median, 1.04° at 95 % |
| Rotation of the last frame, vision against the gyro | 21 mrad median, 264 mrad at 90 % |
| Same, gyro against motion capture (bias not removed) | 5.0 mrad median, 9.5 mrad at 90 % |

So the IMU and the solver were sound and the vision-only rotation was the weak part: it drifts
2 % of the rotation and has gross failures, and its covariance (white pixel noise) is 3 to 5 times
too small. A camera-IMU time offset is not the cause: shifting the frame stamps by ±5 ms makes
the tilt error 0.95° and the velocity error 0.07 m/s, with the minimum at 0. Removing outlier
pixels (step 1) cut the 90 % rotation error from 264 to 52 mrad and the median to 13 mrad. The
joint adjustment (step 4) lets the gyro carry the rotation.

The pixel noise of step 4 is the noise measured in step 1 times `pixel_sigma_scale`, with a floor
of 0.3 px on the measured noise, so with the default factor it is never below 3 px.
`scripts/evaluate_init.py` tests the predicted covariance with the full blocks of `P0`, on
quantities free of the unobservable yaw: the direction of world z in the body, `δz = [z]× δθ`
(2 degrees of freedom), and the body-frame velocity, `δv_b = Rᵀδv + [v_b]× δθ` (3). NEES per
degree of freedom has mean 1 for a consistent start. Attempts 0.2 s apart share 90 % of their
window, so a sequence holds about 70 independent windows and the mean of a consistent start lies
in 0.76 to 1.24 (tilt) and 0.81 to 1.19 (velocity) with 95 %.

| Factor | Room 1: tilt median / 95 % | Room 1: NEES tilt / velocity | Room 1: fit per dof, median | Room 2: tilt median / 95 % | Room 2: NEES tilt / velocity |
|---|---|---|---|---|---|
| 1 | 0.27° / 1.08° (83 accepted) | 10.5 / 14.6 | 3.4 over all attempts | | |
| 4 | 0.44° / 1.14° | 5.64 / 5.76 | 0.29 | | |
| 8 | 0.35° / 0.92° | 1.41 / 1.69 | 0.08 | 0.36° / 0.86° | 2.04 / 3.41 |
| **10** | 0.33° / 0.82° | 0.90 / 1.12 | 0.05 | 0.34° / 0.83° | 1.35 / 2.31 |
| 12 | 0.30° / 0.76° | 0.62 / 0.81 | 0.04 | 0.33° / 0.81° | 0.98 / 1.68 |

The factor was chosen on room 1, where 10 puts both means inside the interval. Room 2 had no part
in the choice, and against the reference as it stands its means are above the interval at every
factor. They are carried by few windows: on room 2 the tilt error goes 0.64°, 2.71°, 0.92° over
three attempts 0.2 s apart.

**Those windows are errors of the reference, not of the start.** The rotation of the reference
over 0.2 s is compared with the integrated gyro readings, which are good to a few hundredths of a
degree over that time (their bias is taken from the same comparison and removed):

| | Room 1 | Room 2 |
|---|---|---|
| Disagreement, median / largest at an attempt | 0.26° / 1.25° | 0.30° / 3.12° |
| Median by rotation over the 0.2 s: below 5°, 5 to 10°, 10 to 20°, above 20° | 0.14°, 0.19°, 0.21°, 0.21° | 0.18°, 0.23°, 0.22°, 0.26° |
| Correlation with that rotation angle | 0.08 | −0.04 |
| Dropouts of the reference (intervals above 1.5 × its spacing) | 14 | 28, the longest 2.6 s |
| Disagreement above 2°: within 0.5 s of a dropout / elsewhere | 1.1 % / 0.0 % | 8.7 % / 0.0 % |
| Above 1°: within 0.5 s of a dropout / elsewhere | 12.6 % / 0.7 % | 25.8 % / 1.8 % |

A wrong gyro (scale, axes, or the rotation between the reference body and the IMU) would give a
disagreement that grows with the rotation; it does not. A time offset is excluded (on room 2 the
median is smallest at 0 ms and doubles at ±10 ms). And the large disagreements sit next to the
dropouts of the motion capture, which is known without the IMU and without the estimate. The five
largest tilt errors of room 2 are 2.89°, 2.71°, 1.64°, 1.41°, 1.34°, where the reference is off
by 3.12°, 2.52°, 1.88°, 1.97°, 1.96°.

(Consecutive attempts, one propagated to the next with the IMU, agree to 0.08° across the pair
where the error against the reference goes from 0.37° to 2.89°. That is the same fact seen from
the other side, not a second proof: the two attempts share 90 % of their data, and "the estimates
follow the gyro while the reference does not" is the disagreement above.)

`evaluate_init.py --imu` repeats the NEES in three ways that do not use the estimate to judge the
reference. At factor 10, tilt / velocity:

| | Room 1 | Room 2 (no part in the choice) |
|---|---|---|
| All attempts, reference as it is | 0.90 / 1.12 | 1.35 / 2.31 |
| More than 0.5 s from a dropout (563 of 610; 499 of 576) | 0.85 / 0.93 | 1.00 / 1.30 |
| All attempts, the reference's own error added to the covariance | 0.72 / 1.04 | 0.71 / 1.41 |
| Only where reference and gyro agree within 0.5° (538; 433) | 0.83 / 0.90 | 0.72 / 1.02 |

The third row has no threshold: the reference's attitude error `ε` turns the gravity direction by
`[z]× ε` and the body velocity by `[v_b]× ε`, and its variance per axis is the squared
disagreement at that attempt over 3 (the smaller of the spans before and after, which share the
sample at the attempt). The last row is the weakest: its threshold removes fast windows more often
than slow ones (room 2: all of the 21 attempts below 0.3 m/s are kept, 72 % of the 433 above
1 m/s), and the velocity NEES of room 2 keeps falling as the threshold tightens. By speed, with
the reference's error added, room 2 reads 0.34 / 0.42 below 0.3 m/s, 0.68 / 0.72 to 0.6 m/s,
0.75 / 1.38 to 1 m/s and 0.73 / 1.51 above.

What this supports at factor 10: **the tilt is consistent to cautious on both rooms by every
test** (0.71 to 1.00 on room 2). **The velocity is consistent on room 1 and between 1.0 and 1.4
on room 2**, above the interval (0.81 to 1.19) by the two tests without selection, and only for
the fast windows. How much of that is the reference's velocity is open: a noise of 0.009 m/s per
axis in it (the error the solver shows with motion-capture poses) brings the 1.41 to 0.82. At
factor 12 the velocity of room 2 is 0.94 to 1.08 and the tilt 0.54 to 0.71, so no factor fits
both, and 10 is kept. At 8 the tilt is 1.00 to 1.52 and the velocity 1.94 to 1.96 on room 2.

A check of consecutive attempts was considered as a gate and is not built: on these two rooms it
has nothing to refuse, and it would delay the start by one attempt.

What the factor stands for, from the rotation of the last frame, vision alone against the gyro
(room 1, after the outlier removal):

| | Value |
|---|---|
| Component along the rotation axis over the angle (a scale error would show here) | mean −0.003 to +0.0003 |
| RMS along the axis / per axis across it, at 1.95 s | 10 mrad / 9 mrad |
| RMS per axis at 0.45 s, 0.95 s, 1.95 s | 4, 6, 10 mrad |
| Correlation of the error size with the rotation angle | 0.27 to 0.45 |
| Correlation of the normalised tilt error with the landmark count / variance factor | 0.08 / 0.04 |

The error is zero-mean, the same in all directions and grows with time: a drift, as a random walk
of the frame-to-frame motion would give, not a focal-length or camera-IMU rotation error. A drift
is smooth, and velocities, gravity and biases absorb a smooth pose error, so it barely raises the
fit: by the fit alone the factor would be about 2 (median fit 3.4 at factor 1, which scales with
the inverse square). The fit therefore cannot set the factor; it is set by the errors against
motion capture, and stands for pixel errors that are correlated over the frames of a track. It is
a calibration on one sequence of one device, not a derived value; a second sequence confirms it
for the tilt and leaves the velocity between right and 20 % small in σ (above).

With the default (10): room 1, 621 of 696 attempts accepted (60 without visual poses, 7 refused at
the start values of step 3, 8 not converged); room 2, 654 of 711 (53, 1 and 3). An attempt takes
0.32 s (median), 0.46 s at 90 %.

Trajectory error, mean over six start frames, dynamic start against a ground-truth start at the
same time (the dynamic start needs 2 s, so the ground-truth runs skip 39 more frames):

| | Ground-truth start | Dynamic start |
|---|---|---|
| room 1 ATE | 0.043 ± 0.005 m | 0.043 ± 0.004 m |
| room 2 ATE | 0.041 ± 0.001 m | 0.041 ± 0.001 m |
| room 1 RPE | 0.0069 m / 0.372° | 0.0068 m / 0.375° |
| room 2 RPE | 0.0071 m / 0.503° | 0.0070 m / 0.508° |

**Open.** The velocity error does not fall with the
factor (0.019 to 0.025 m/s median); with motion-capture poses it was 0.009 m/s, so 0.02 m/s is
what the vision geometry costs. The gyro bias scatters by 0.003 rad/s between windows of one
sequence, far more than its true change. With the factor at 10 the fit test only refuses gross
disagreement (about 6 times the usual, in amplitude). Rooms 3 to 6, the EuRoC sequences and a start
with little motion have not been run.

### 11.4 Choosing the start (`initialization.mode: auto`)

Both starts run side by side on the same frames and readings, and the filter starts at the first
window either of them accepts. Nothing is decided beforehand.

| | Start at rest (§11.1) | Start in motion (§11.3) |
|---|---|---|
| Needs | 1 s without image motion (median below 1 px) and with steady IMU means | 2 s of tracked frames; predicted tilt σ ≤ 1.5°, velocity σ ≤ 0.1 m/s |
| Refuses | motion the image shows, also at constant velocity | pictures and IMU that disagree, an adjustment that did not converge |
| Earliest | 1 s | 2 s |

**The two are not complementary.** A moving platform is refused by the first, but a platform at
rest is *not* refused by the second: without rotation the tilt and the horizontal accel bias are
not separable, so its tilt σ is the prior's, `σ_ba / g` (EuRoC: 0.2 / 9.81 = 1.17°; TUM-VI: 0.58°),
below the limit of 1.5°, and stereo fixes the velocity. On V1_01 from the first frame the start
in motion accepts its first window, at rest, with a tilt σ of 1.168°. So at rest both accept, and
the order is decided by time alone: 1 s before 2 s. If the start at rest is refused for another
reason (too few features, vibration above its thresholds), the start in motion takes the same
window a second later, with the same information on the tilt (the accel-bias prior) and its own
covariance. The limit on the tilt σ only refuses where the prior is wider than 1.5° · g = 0.26 m/s².

**What "at rest" leaves open.** With `mode: static` the user says the platform is at rest; with
`auto` nobody does, so the velocity σ has to cover what the image test cannot see. A sideways
velocity `v` moves a feature at depth `Z` by `f v T / Z` pixels over the window `T`, so the test
with threshold `m` passes `|v| ≤ Z m / (f T)`. The velocity σ of the start at rest is now that
bound with the median stereo depth of the frame, and at least `velocity_sigma`:

    σ_v = max(velocity_sigma, Z_med · max_feature_motion / (f · window))

For `f` = 458 px, 1 px and 1 s: 0.007 m/s at 3 m, 0.022 m/s at 10 m, 0.066 m/s at 30 m. The bound
is for motion across the view and is used as 1 σ; along the optical axis a feature at a distance
`r` from the image centre moves `r / f` times as much, so less. On EuRoC the median depths are 2.2 to 3.0 m,
so 0.02 m/s stands and the results of `mode: static` are unchanged.

**Bias priors.** The start in motion has its own (`initialization.dynamic.gyro_bias_sigma`,
`accel_bias_sigma`). Without them it takes those of `initial_covariance`, which a config written
for a start from ground truth sets to the accuracy of the ground-truth biases (EuRoC: 0.001 rad/s
and 0.01 m/s², against true biases of 0.08 rad/s and above 0.1 m/s²). `config/euroc.yaml` sets the
turn-on spreads of the ADIS16448 as remembered from its datasheet, 3 °/s and 20 mg (0.05 rad/s,
0.2 m/s²); the datasheet was not at hand to check them.

**What it chose.**

| Data | Chosen | Check |
|---|---|---|
| EuRoC V1_01, V1_02, V2_01 from the first frame (at rest, rotors on) | at rest, after 1.05 s, 1.00 s, 1.00 s | V1_01 trajectory byte-identical to `mode: static` |
| The same, started 300 to 800 frames in (in flight), 18 runs | in motion, 16 at the first attempt, 2 at the fifth | table below |
| TUM-VI rooms 1 and 2 (handheld, never at rest) | in motion, at the first attempt | trajectories byte-identical to `mode: dynamic` |

EuRoC started in flight, mean over six start frames, against a start from ground truth at the
same frames (the automatic start is 2 s later). Rotation RPE over 10 frames, in the first 10 s
after the start and after them:

| | ATE, ground truth | ATE, auto | RPE rotation, ground truth: first 10 s / later | RPE rotation, auto: first 10 s / later |
|---|---|---|---|---|
| V1_01 | 0.054 ± 0.004 m | 0.052 ± 0.001 m | 0.25° / 0.22° | 0.46° / 0.22° |
| V1_02 | 0.035 ± 0.003 m | 0.036 ± 0.003 m | 0.19° / 0.15° | 0.45° / 0.15° |
| V2_01 | 0.068 ± 0.016 m | 0.053 ± 0.010 m | 0.18° / 0.13° | 0.81° / 0.15° |

The position error is the same within its spread. The rotation error is 2 to 4 times higher in
the first 10 s and the same afterwards: a transient while the filter corrects what the start left
(a correction is a change of attitude, which the relative error sees; a constant offset it would
not). Doubling `pixel_sigma_scale` to 20 does not shorten it (first 10 s: 0.51°, 0.46°, 0.92°;
ATE 0.055, 0.035, 0.064 m), so it is not an initial covariance that is merely too small.

**Open.** The start in motion is calibrated on TUM-VI (§11.3) and only run, not calibrated, on
EuRoC. There its covariance is too small. The reference attitude of EuRoC cannot show by how much
(§11.1: it is off by 2.4° on V1_01, which also enters the body-frame velocity), so the test is the
speed `‖v‖`, which needs no attitude: the error is 0.009 to 0.014 m/s (median), and its RMS over
the largest predicted velocity σ is 2.1, 1.3 and 2.1 on the three sequences (TUM-VI room 1: 0.8).
That ratio is a lower bound, since the σ along the velocity is at most the largest one. What the
transient of the first 10 s comes from (tilt, gyro bias or accel bias at the start) is not
separated. A start that is at rest for less than 1 s and then moves slowly is taken by the start
in motion with a prior-limited tilt; no data here has that case.

### 11.5 Start from a held device (`initialization.mode: held`)

Hilti 2026 has no stereo pair, and none of the five recordings studied has a second of rest with images. The IMU
starts 0.5 to 1.3 s before the first image, while the device is held nearly still. `HeldInitializer` uses those
readings and no features. With `R_i` the attitude at reading `i` relative to the last reading (from the gyro), `R` that
of the last reading in the world, and `Δv` the change of the velocity in the body frame over the window `T`,

```
f̄ = mean( R_i a_i ) = g Rᵀe_z + Δv/T + b_a
```

`f̄` takes the place of `ā` in section 11.1. A held device has a `Δv` of the size of its velocity `σ_v` (default
0.2 m/s), so

```
C_a = (σ_v/T)² I,     tilt σ = √(σ_v²/T² + σ_ba²) / g,     v = 0 ± σ_v
```

With `T` = 0.75 s the tilt σ is 1.6°. Differences to the start from rest:

- The mean gyro is not the bias, because the hands turn the device (22° in one recording). `b_g` stays at the prior.
- The readings are refused only if `|‖f̄‖ − g|` exceeds 3 σ of the same model. A device that already moves at a
  constant velocity passes, and then `v = 0` is wrong. Use this mode only for recordings that begin with the device
  held still.
- `Δv` makes the velocity and tilt errors correlated. P0 leaves this out.

---

## 12. Numerical Safeguards

| Safeguard | Where | Why |
|-----------|-------|-----|
| `P = ½(P + Pᵀ)` | After every prediction and update | Round-off asymmetry accumulates over thousands of steps; PSD is checked in the unit tests |
| Cholesky on S (not LU) | Kalman gain solve | S is PD by construction; Cholesky is faster and more stable |
| Triangulation checks | Before linearisation | Rejects ill-conditioned or implausible feature positions |
| `dx.allFinite()` | State correction | Skip NaN correction rather than corrupt state |

---

## 13. Online Calibration and Time Offset

Each camera block of section 1 has a mode (`calibration:` in the config):

| Mode | Prior | Update |
|---|---|---|
| `fixed` (default) | zero variance | never changes; the block is not in P unless another block needs it |
| `consider` | σ of section 11 | gain 0 (Schmidt): its uncertainty enters `S` and the cross-covariances, its mean stays |
| `estimate` | σ of section 11 | ordinary EKF update |

With several camera units a mode applies to that block of every unit (section 8.1).

`consider` makes the filter account for a calibration error it does not try to correct. The
calibration states have zero process noise, so an estimated block can only become more certain.

### 13.1 Observability

With rotation about at least two axes the camera-IMU extrinsics and the time offset are
observable (Mirzaei & Roumeliotis, T-RO 2008; Li & Mourikis, IJRR 2014). Two cases matter for a ground robot or a slow handheld run, and
the tests check that the filter gains no information there (the prior variance is kept to ≥ 95 %):

- **Lever arm along the rotation axis.** Under rotation about a single axis, `p_CI` along that axis
  only shifts all points of the camera, which a shift of the trajectory explains.
- **Time offset at constant velocity without rotation.** Then `δp_c = v δt_d` is a constant shift of
  every clone, again a shift of the trajectory. With rotation the offset is observable, because it
  turns the body-frame direction of travel.

### 13.2 Time offset

An image stamped `t` was exposed at IMU time `t + t_d`. The `Sequencer` delivers IMU samples and frames in
the order of their exposure time `t + t̂_d`: it propagates the IMU to that time, with the reading
linearly interpolated between the two samples around it, then the filter clones the pose. `t̂_d`
changes while the filter runs, so events are held back by 30 ms and sorted when they leave. A frame
whose exposure time falls before the last processed IMU sample is processed at once and counted as
late. A gap between IMU samples longer than 0.5 s is not integrated; the state jumps over it and
the gap is counted and reported.

The clone is the pose at the true exposure time, `t + t̂_d + δt_d`, so to first order

```
δp_c = δp + v̂ δt_d,       δθ_c = δθ + ω̄ δt_d          (right perturbation, ω̄ in the body frame)
```

and the clone's row of `J` (section 9) gets these `t_d` columns. `ω̄` is the mean corrected gyro
over the last 40 ms. A single sample would be wrong here: it carries the full white noise of the gyro,
`σ_g/√Δt` = 2.4×10⁻³ rad/s at 200 Hz, and a Jacobian coefficient that is pure noise gives the offset
information it does not have. With one sample the offset variance fell by 30 % in 20 s with no rotation
at all; with the 40 ms mean (8 samples, 1/8 of the noise variance) it keeps 95 %.

The output trajectory labels each pose with its exposure time. With a 10 ms offset injected into
TUM-VI room 1 and estimated online (10.04 ms), the rotation RPE is 0.373°, the same as without an
offset (0.374°); labelling with the image stamp instead gives 1.15°.

### 13.3 Results

Simulator, all camera blocks estimated: a 5 mm lever arm, 0.2°, 3 ms, 0.3 % focal error and
1.25×10⁻³ rad left-right rotation are all recovered within 3σ (most within 1σ), with σ below a
third of the prior except for the lever arm along the optical axis (1.78 mm of 3 mm after 40 s,
1.12 mm after 160 s).

TUM-VI rooms on the former rectified images (ATE m / yaw NEES), before the IMU intrinsics:

| | room1 | room2 | room3 | room4 | room5 | room6 | magistrale 2 ATE |
|---|---|---|---|---|---|---|---|
| Camera blocks fixed | 0.110 / 9.2 | 0.054 / 3.4 | 0.067 / 6.9 | 0.041 / 0.6 | 0.106 / 3.4 | 0.079 / 5.0 | 1.31 m |
| All camera blocks estimated | 0.087 / 56 | 0.078 / 3.9 | 0.058 / 4.8 | 0.038 / 0.4 | 0.093 / 6.6 | 0.050 / 6.4 | 2.54 m |
| Left-right and time offset only | 0.106 / 9.0 | 0.058 / 2.6 | 0.071 / 7.3 | 0.044 / 0.4 | 0.101 / 2.8 | 0.074 / 2.5 | 3.81 m |

The left-right block does what it should: it absorbs the vertical offset of section 8. The
camera-IMU block is not repeatable: between rooms `p_CI` z ranges from 4.1 to 7.7 mm with σ of
0.4–0.7 mm, and `θ_CI` x from −0.4 to −5.1 mrad with σ of 0.1–0.2 mrad. The estimates also move
with the scale states (focal +0.5 % and baseline +0.6–1.0 mm in every room), which is what an
unmodelled accelerometer scale looks like. Section 16 has the likely reason. Section 15 has the
results on the fisheye images, where `config/tumvi_room.yaml` now estimates both extrinsics and the
time offset.

### 13.4 Lens calibration of the Hilti 2026 rig

With `intrinsics` and `distortion` fixed at the dataset's calibration the heading drifts by 2–8° over a recording, in the
same direction in all five unscored recordings, against a predicted σ of 0.4–0.5°. A regression of the yaw error per half
second on the yaw turned gives a scale error of 0.14 ± 0.03 %.

**Why a lens error turns into heading.** The extrinsic states absorb only the part of a lens error that looks like a
rotation of the camera. For an equidistant lens a rotation by `α` across the image direction of a point at angle `θ` from
the axis moves that point by `f α θ cot θ`, while an error `δc` of the image centre moves every point by `δc`. The best
rotation, `α = δc / f`, leaves

```
δc (1 − θ cot θ)  =  0.04 δc at 20°,   0.40 δc at 60°,   0.75 δc at 80°
```

at the points far from the axis, where a fisheye has much of its image. For `δc` = 1.4 px that is 0.6 px at 60°, more than
the usual residual of a track (0.25 px). An error of the focal length scales every image rotation, and the filter moves the
gyro scale to agree: the estimate for the axis that points up falls from 0.38 % to 0.17 % on average when the lens is
estimated, a change of the size of the yaw scale error above.

**Estimates.** The five recordings are from three days, and each starts from the dataset's values (half-size images):

| Offset, mean ± spread of 5 | `fx` [px] | `fy` [px] | `cx` [px] | `cy` [px] | `k1` [10⁻³] | `k2` [10⁻³] |
|---|---|---|---|---|---|---|
| cam0 | +0.97 ± 0.09 | +0.72 ± 0.09 | +1.42 ± 0.16 | −0.16 ± 0.19 | +1.0 ± 0.6 | −3.6 ± 0.5 |
| cam1 | +0.85 ± 0.18 | +0.60 ± 0.17 | +0.37 ± 0.19 | +0.28 ± 0.42 | +2.4 ± 0.7 | −3.3 ± 0.5 |

The σ of the filter is 0.05–0.18 px for the first four, so unlike the camera-IMU block of section 13.3 these estimates
repeat from one recording to the next.

**Results.** ATE in metres, both cameras, held start, one run each:

| Recording | Lens fixed | Focal lengths and centres | and distortion |
|---|---|---|---|
| floor 2, 2025-10-28, run 2 | 0.164 | 0.078 | 0.069 |
| floor 2, 2025-10-28, run 1 | 0.586 | 0.308 | 0.209 |
| floor 1, 2025-05-05, run 1 | 0.239 | 0.205 | 0.093 |
| floor 2, 2025-05-05, run 1 | 0.350 | 0.234 | 0.129 |
| floor UG1, 2025-10-16, run 1 | 0.220 | 0.173 | 0.165 |
| **Mean** | **0.312** | **0.200** | **0.133** |

What did not help: a corrected prior for the gyro and extrinsics (0.31 m), `sigma_pixel` 0.5 (0.32 m), and a parallax
rule for keyframes that uses the measured directions of a single camera (0.31 m). Starting from the mean lens offsets of
the other four recordings gives 0.159 m, and 0.145 m with priors of a third to a half of the default, so
`config/hilti_2026.yaml` keeps the dataset's calibration as the prior. A heading drift of 1–3° in the same direction
remains, above the predicted σ.

---

## 14. IMU Intrinsics: Results

TUM-VI rooms on the former rectified images (ATE m / median position NEES / median yaw NEES):

| | room1 | room2 | room3 | room4 | room5 | room6 |
|---|---|---|---|---|---|---|
| Gravity 9.8077 only | 0.108 / 130 / 9.6 | 0.054 / 30 / 3.4 | 0.067 / 32 / 7.3 | 0.040 / 11 / 0.6 | 0.099 / 82 / 2.2 | 0.079 / 144 / 5.5 |
| IMU intrinsics estimated | 0.079 / 40 / 8.2 | 0.070 / 23 / 2.4 | 0.075 / 20 / 9.1 | 0.037 / 15 / 0.5 | 0.082 / 48 / 2.1 | 0.055 / 27 / 13.2 |

The intrinsics lower the position NEES in five of six rooms (the median over the rooms goes from
57 to 25) and improve ATE in rooms 1, 4, 5 and 6, but rooms 2 and 3 get worse (0.054 → 0.070 m,
0.067 → 0.075 m). On magistrale 2, ATE is 1.17 m against 1.31 m before this change and gravity
setting, and the vertical end error −2.19 m against −2.55 m.

The accelerometer scale is observable when it is the only change. Rooms 2 and 3 with the
accelerometer readings scaled by 0.992 and by 1.008 give scale estimates that differ by 1.52–1.58 %
per axis, against the 1.6 % injected, all within 0.8σ. The z accelerometer bias then differs by
0.008 and 0.003 m/s² between the two copies, where it differed by 0.16–0.17 m/s² without the
intrinsics. That is the expected size: without a scale state the bias absorbs the scale error
times gravity, 1.6 % × 9.81 m/s² = 0.157 m/s².

The entries are not repeatable between sequences: the accelerometer x scale ranges from −0.1 to
+4.9 × 10⁻³ over rooms 1–6 with σ of 0.2–0.6 × 10⁻³, and the TUM-VI calibration sequences
calib-imu 1, 3 and 4 disagree on gyro misalignments by more than 2σ (calib-imu 2 diverges in every
version of the filter, cause unknown).

### 14.1 Accelerometer temperature (stage 6)

**Offline.** Windows of 2 s (accel) and 4 s (gyro) against the mocap, in the IMU frame, fitted per
axis with `b₀ + k (T − T̄) + D u` (and the time offset for the gyro), for rooms 1–6 and
magistrales 1–6; then pooled, with a common `k`, a common time drift `c`, or both (scripts and
tables: `tumvi_study/temperature/` in the project files).

| accel x | k [10⁻³ m/s²/K] | c [10⁻³ m/s²/min] |
|---|---|---|
| rooms | +19.9 ± 2.0 | −14.3 ± 1.3 |
| magistrales | +20.2 ± 1.1 | −5.0 ± 0.3 |
| all 12, both terms | +12.1 ± 1.4 | −2.8 ± 0.4 |

The temperature slope is the same in short and long runs, the time rate is not, so temperature
explains the x drift better than time; but per-run slopes scatter beyond their errors (17–33 in the
magistrales that cool by a few K) and a time term stays significant. Accel z: −5.4 ± 0.7, from
the magistrales. Accel y and all gyro axes: nothing (gyro |k| < 1.5σ).

**Online** (`config/tumvi_room.yaml`, one run from the first frame, `sigma_accel_temp` 0 against
0.03; ATE m / median position NEES after a rigid alignment):

| | room1 | room2 | room3 | room4 | room5 | room6 | magistrale 2 |
|---|---|---|---|---|---|---|---|
| off | 0.079 / 19 | 0.054 / 7.7 | 0.093 / 38 | 0.032 / 5.0 | 0.110 / 64 | 0.037 / 6.2 | 3.27 / 77 |
| on | 0.080 / 20 | 0.054 / 7.8 | 0.094 / 38 | 0.035 / 5.7 | 0.108 / 60 | 0.038 / 5.4 | 3.28 / 73 |
| k_a x (σ) | 0.013 (0.004) | 0.025 (0.007) | 0.005 (0.008) | −0.013 (0.017) | 0.013 (0.007) | −0.011 (0.017) | −0.001 (0.005) |

In the rooms that cool by 1–2 K the estimated x slope agrees with the offline fit. It changes
nothing because the bias random walk already followed the drift: in room 1 the x bias moves by
−0.032 m/s² over the run without the term and by −0.006 with it, the rest going into `ΔT k_a`.
On magistrale 2 the filter finds no slope (−0.001 ± 0.005 against +0.021 offline): its bias moves
by only −0.019 m/s² over 538 s either way, while the drift it should see is about −0.06; the
position error there (3.3 m) comes from elsewhere.

These runs predate the frontend work of sections 17 to 20. With it, rooms 1–3 from six starts each
(ATE m, mean ± standard deviation over the starts):

| | room1 | room2 | room3 |
|---|---|---|---|
| off | 0.0430 ± 0.0020 | 0.0425 ± 0.0013 | 0.0555 ± 0.0027 |
| on | 0.0462 ± 0.0025 | 0.0413 ± 0.0019 | 0.0577 ± 0.0020 |

RPE changes by less than 1 %. On the 20 indoor sequences (`initialization.mode: auto`, one run each)
the ATE ratio on / off is 1.01, 95 % bootstrap interval 0.91–1.12, better on 9. The term is on in the
config because it models a measured effect; neither a gain nor a loss of accuracy is established.

---

## 15. Raw-Image Front End

The tracker works on the raw images with the `StereoRig` of the filter. Only the camera model of the config
(`model: radtan` for EuRoC, `model: equidistant` for TUM-VI) tells the two apart: nothing is rectified, so no
image is resampled before matching and an estimated left-right transform takes effect in the next frame.

**Detection** keeps to the rays within `tracker.max_detect_theta` of the optical axis: 1.2 rad
(69°), chosen on the TUM-VI rooms against 57° and 83°. The EuRoC images end at about 50°.

**Left-to-right matching on the epipolar curve** (`guided_matcher`). A left pixel has the unit ray
`b = π₀⁻¹(u_l)`. The point at inverse range `λ` on it is `b/λ` in the left camera and
`R_S b/λ + p_S` in the right one; since the projection is scale invariant, its right pixel is

```
c(λ) = π₁(R_S b + λ p_S),     λ ∈ [0, 1/r_min]      (λ = 0: at infinity)
```

For an ideal rectified pair `c` would be the image row; through a real lens it is a curve. The matcher

1. seeds `λ` from the feature's range, predicted to this frame (section 19; a search ±30 % around it
   follows only if that fails), or else takes the best ZNCC along `c`, sampled at most 1 px apart;
2. refines the right pixel in two dimensions with Lucas-Kanade from the seed, not constrained to `c`;
3. accepts if the ZNCC there is at least `tracker.min_zncc`, the nearest curve point has `λ` in range,
   and the distance `e` of the pixel from the curve passes

```
|e| ≤ max(1 px, 3 σ_e),     σ_e² = nᵀ J P_S Jᵀ n        (min_gate_px, gate_sigmas)
```

with `n` the unit normal of `c`, `J = ∂c/∂(θ_S, p_S)` and `P_S` the filter's covariance of the
left-right transform. The gate widens while the transform is uncertain and never drops below
1 px, so a confidently wrong transform cannot starve itself of the matches that would correct it.
This is where the estimated left-right transform is used for matching.

The gate needs a transform that is right to about a pixel. The calibration of the EuRoC data set is not in the V2
recordings: the filter finds the left-right rotation 3.7 mrad about the baseline away from it, the same in V2_01
and V2_02, which moves the right pixel by `f δθ` = 458 · 0.0037 = 1.7 px across the curve. With the transform
fixed 9 % of the V2_01 features pass, with `stereo_extrinsics: estimate` 80 %: the prior (`σ_θ` = 2 mrad) opens
the gate to about 3 px at the start and it closes as the estimate settles.

On a textured plane rendered through both cameras of the TUM-VI pair the matcher is accurate to 0.06 px RMS,
and the curve passes within 8×10⁻⁵ px of the true match for 100 random depths. On TUM-VI 94–97 % of
room features and 86.5 % on magistrale 2 get a right match. The others stay as left-only features
(2 rows, section 8). The fisheye front end takes 5.7 ms per frame.

**Outlier rejection** is now the edge-weighted gate of section 19. Its
fallback, and the only test when these results were measured, is an essential-matrix RANSAC on normalised coordinates `(x/z, y/z)` of the
rays. A pixel error grows there by about `1/cos²θ`, so the 1 px threshold is stricter off-axis:
on synthetic rays it keeps 85 % of inliers at 45–60°, 52 % at 60–75° and 25 % at 75–78°. An angular
gate keeps about 98 % at every angle, but on raw magistrale 2 the extra edge tracks doubled the end
yaw error (2.3° → 4.5°) and raised ATE from 1.37 to 2.22 m. Edge tracks seem to carry a systematic
error, from the calibration or the noise model away from the centre, which the strict gate happens
to filter. The gate of section 19 is strict there on purpose, until that is understood.

**Results when the fisheye input was added** (ATE m / median position NEES / median yaw NEES),
against the former rectified input, camera blocks fixed:

| | room1 | room2 | room3 | room4 | room5 | room6 | magistrale 2 ATE |
|---|---|---|---|---|---|---|---|
| Rectified | 0.079 / 40 / 8.2 | 0.070 / 23 / 2.4 | 0.075 / 20 / 9.1 | 0.037 / 15 / 0.5 | 0.082 / 48 / 2.1 | 0.055 / 27 / 13.2 | 1.17 m |
| Fisheye | 0.059 / 12 / 0.9 | 0.071 / 45 / 3.9 | 0.080 / 32 / 3.6 | 0.031 / 7 / 16 | 0.115 / 210 / 1.5 | 0.039 / 6 / 0.6 | 1.37 m |

Fisheye input was better in rooms 1, 4 and 6 and worse in rooms 3 and 5 and on magistrale 2 (whose
vertical end error was however −0.80 m against −2.19 m). Room 5 is worse on fisheye input in every
variant tried, cause unknown. Fisheye input tracks 1.09–1.14 times the features of rectified input;
the limit is the detection policy (new corners only below 150 tracked, at most 300), not the field
of view.

**Results with the sensor model complete** (`config/tumvi_room.yaml` before the frontend work of sections
17 to 19, ATE m, one run from the first frame). These use the
corrected ground truth, which can start a frame later than the runs above:

| Camera calibration | room1 | room2 | room3 | room4 | room5 | room6 | magistrale 2 |
|---|---|---|---|---|---|---|---|
| fixed | 0.077 | 0.059 | 0.094 | 0.034 | 0.114 | 0.034 | 2.25 |
| camera-IMU, left-right and time offset estimated (shipped) | 0.079 | 0.054 | 0.093 | 0.032 | 0.110 | 0.037 | 3.27 |

Means over six start frames, rooms 1–3: 0.071 / 0.068 / 0.098 m fixed and 0.074 / 0.061 / 0.096 m
estimated; both pass the CI regression limits. The estimated time offset ends at 0.02–0.09 ms in
rooms 4–6. Magistrale 2 moves from 1.37 to 2.25 m with fixed calibration only because its run starts
one frame later, which shows how much single runs there vary.

---

## 16. Open Findings

- **Calibration states are overconfident on real data.** Camera-IMU extrinsics and IMU intrinsics
  differ between TUM-VI sequences by many times their σ (sections 13.3 and 14). With zero
  process noise and a filter that is still overconfident (median position NEES 25, yaw NEES 5 on
  rooms 1–6), every unmodelled error that resembles a calibration change is absorbed into a state
  whose σ shrinks as if the information were real. `config/tumvi_room.yaml` estimates both
  extrinsics and the time offset anyway; check the result against ground truth on new data.
- **Correlated left and right errors.** The right point is matched from the left one, so its error
  is correlated with the left error: on accepted tracks of rooms 1–4, `ρ` is 0.64–0.76 for `v` and
  0.29–0.53 for `u`. The filter treats the 4 rows as independent, which over-weights `v_r`. The 4-row
  model also makes results depend more on the start frame (standard deviation of rotation RPE
  over room 3 starts 2–10, local runs: 0.0079° against 0.0010° with 3 rows). Modelling the correlation (`σ²[[I, C], [C, I]]`, `ρ` = 0.4 / 0.7)
  lowered the yaw NEES in 5 of 6 rooms but gave mixed ATE and a worse magistrale 2, so it is not
  used.
- **Edge tracks on fisheye input** (section 15) seem to carry a systematic error, cause unknown. The
  gate of section 19 down-weights them instead of modelling it.
- **Single runs on magistrale 2** vary by more than 1 m of ATE between nearly identical
  configurations, so ranking small changes there needs several runs.

## 17. Motion Prior for the Tracker

The filter knows the camera motion between two frames before the second image is tracked. The
runner (`tracker.motion_prior`) gives it to the tracker, which starts the optical flow of each
feature at its predicted pixel. Study and measurements behind the design:
[frontend study](https://claude.ai/artifact/CqgVnCGgexBjSkzjmvJdHB).

**Relative motion.** With `T_wb0` the body pose at the previous frame's exposure (its pose after
the update, or a prediction if the filter has not reached that frame yet) and `T_wb1` a mean-only
propagation of the current state to the new exposure `t + t̂_d` over the buffered IMU readings
(same RK4 integrator, biases and IMU intrinsics of the state, no covariance,
`ImuMeanPredictor`), the left camera moves by

```
T_c1c0 = T_ci T_wb1⁻¹ T_wb0 T_ci⁻¹ = (R, t)
```

**Predicted pixel.** A feature on the unit ray `b` of its previous pixel, at inverse range `λ`
(from its last stereo match), is `b/λ` in the previous camera. Its new pixel, with the projection's
scale invariance, is

```
û = π₀(R b + λ t)
```

A track without a range uses the median `λ` of the frame; with no range at all, `λ = 0`
(rotation only). `λ` changes to `λ / ‖R b + λ t‖` in the new frame.

**Error of the prediction**, to first order, with `f` the focal length:

```
δû ≈ J_π (−[R b]× δθ + λ δt + t δλ),     ‖J_π‖ ≈ f
```

Over a 50 ms TUM-VI frame interval the terms are: gyro bias error 10⁻³ rad/s → 0.01 px; time offset
error 1 ms at 20 rad/s² → 0.2 px; velocity error 5 cm/s at 2 m → 0.2 px; 10 % range error at 2 m
and 1 m/s → 0.5 px. Leaving out the translation, as rotation-only predictors do, costs 4.8 px in the
same case. Measured on room 1 (526,000 tracks): the distance from the starting guess to the flow's
result is 13.1 px median and 33.8 px at the 99th percentile from the previous pixel, 3.0 / 10.9 px
with the gyro rotation alone, 0.12 / 1.33 px with `π₀(R b + λ t)`.

**Flow.** Each pyramid level doubles the reach of Lucas-Kanade. From the prediction the flow
uses a 15 px window and one level above the base (`lk_win_size`, `lk_max_level` of
`motion_prior`) instead of 21 px and three. The pyramid of each image is built once and kept as the
previous one for the next frame.

**Bad prior.** From the prediction the flow reaches about `win/2 · 2^levels` ≈ 14 px. A prior that
is off by more (a velocity error of ~1.5 m/s or a rotation error of ~0.07 rad at `f` = 190,
`λ` = 1 m⁻¹, 50 ms) starts it outside that reach, where on texture it still converges, to the
wrong place: the flow status does not show it, the outlier test does. If fewer than
`min_tracked_ratio` of the previous points survive the flow and the outlier test, all points are
tracked again from their previous pixels with the full window and pyramid and tested with
RANSAC, and the result with more inliers is kept, so a diverging filter cannot take the front end
down with it (`lk_fallback` in the tracker's statistics; a synthetic 0.1 rad error keeps as many
correct tracks as no prior). On TUM-VI the test also fires in the few frames after an
auto-exposure step (about 2× in brightness), where most tracks are lost with or without the
prior. There the two flows land on the same pixels where both converge, so before the second
RANSAC the fallback checks that: if at least half of the points tracked by both agree to 1 px, the
prior is sound and its result stays.

**Bookkeeping** (`MotionPriorSource`). The filter runs behind the tracker: a frame waits in the
sequencer until the IMU covers its exposure. When a frame is tracked the filter has either updated
with the previous tracked frame (its posterior pose there is `T_wb0`, and the current state, at
or after that exposure, is predicted on to the new one), or not reached the previous frame yet
(the state is predicted to it, then on), or passed it without an update (the frame was dropped as
late: no prior). Both poses come from the same estimate, so the relative motion is IMU integration
only. The prediction integrates the mean only (`ImuPropagator::propagateMean`, the nominal part of
the same RK4 step without Φ, Q_d and Γ).

**Epipolar-arc gate.** A static point seen along `b` must appear in the
new frame on the arc of directions

```
a(λ) = (R b + λ t) / ‖R b + λ t‖,     λ ∈ [0, 1/r_min]
```

A track is kept if `f d ≤ gate_px + f (λ σ_t + |ω| σ_td)`, with `d` the angle of its new ray from
the arc (the out-of-plane angle where the ray projects onto the arc, the angle to the nearer end
otherwise), `σ_t` the translation error allowed for the prediction and `|ω| σ_td` the rotation
error of a time-offset error `σ_td` at the frame's mean rate `|ω| = ‖log R‖ / Δt` (2 rad/s and 1 ms:
2 mrad, 0.4 px at `f` = 190, 0.9 px at `f` = 458). Gyro bias (σ_bg Δt ≈ 5·10⁻⁵ rad) and scale errors
are smaller and left out. Constant `σ_t`, `σ_td` are a simplification; the filter's covariance
(`σ_t ≈ √P_vv Δt`) would be the better source, to try when the gate is enabled. A frame in which fewer than
`min_inlier_ratio` of the tracks pass uses RANSAC instead. Unlike RANSAC the gate bounds the range,
has no degenerate case under pure rotation (a synthetic turn: RANSAC passes 4 % wrong tracks, the
gate none) and costs 0.03 ms instead of 1.6 ms. The version described here is uniform in angle and is no longer in the
code: on raw magistrale 2 it keeps fisheye edge tracks that the RANSAC threshold on `x/z` drops
(section 15), and the error grew from 3.19 to 4.06 m (six starts, ±0.5 m spread), while
prediction with RANSAC gave 3.47 m. Section 19 has the edge-weighted version that replaced it.

**Results at this stage** (`config/tumvi_room.yaml`; rooms: mean ± standard deviation over six starts;
magistrale 2: six starts from its first ground-truth frame; RPE over 10 frames):

| | room1 ATE | room2 ATE | room3 ATE | rooms RPE trans | magistrale 2 ATE | Track (room1) |
|---|---|---|---|---|---|---|
| No prior | 0.081 ± 0.024 | 0.059 ± 0.007 | 0.099 ± 0.013 | 1.05 cm | 3.19 ± 0.48 | 6.6 ms |
| **Prior, RANSAC** | 0.071 ± 0.006 | 0.063 ± 0.007 | 0.076 ± 0.004 | 0.91 cm | 3.47 ± 0.57 | 5.8 ms |
| Prior and gate | 0.070 ± 0.005 | 0.053 ± 0.014 | 0.074 ± 0.003 | 0.84 cm | 4.06 ± 0.54 | 4.7 ms |

EuRoC (60 s subsets, one run, ATE / RPE trans / RPE rot): V1_01 0.077 m / 2.41 cm / 0.239° without
the prior, 0.076 m / 2.37 cm / 0.236° with it; V1_02 0.064 m / 2.23 cm / 0.195° and 0.061 m /
2.09 cm / 0.174°. The prior is always on.

## 18. Keypoint Distribution

Where the features are matters as much as how many there are. A feature constrains the pose along
its own ray only, so a frame whose tracks bunch on one textured patch leaves the motion poorly
determined in the directions that patch does not see (to first order, the information of the update
is `Σ Hᵢᵀ Hᵢ / σ²` over the features, and features with similar bearings contribute nearly the same
rows). The previous detector added the strongest FAST corners (threshold 20) only when fewer than
`max_features / 2` tracks were left, so features gathered on high-contrast texture and the rest of
the image stayed empty until the count halved.

**Grid detection** (`tracker.grid`). Every frame the image is divided into 24 px cells. FAST runs
with a low threshold (7), so that weak-texture cells have candidates, outside an 8 px disc around
every tracked point and inside the detection mask. Corners are taken best first in two
passes: first the best corner of every cell without a feature, then further corners up to
`max_per_cell` = 2 per cell until `max_features`, each at least 8 px from every other point.

**Ranking** by the Shi-Tomasi score, the smaller eigenvalue of the 2×2 gradient matrix
`G = Σ ∇I ∇Iᵀ` over a 7×7 window, instead of the FAST response. The patch aligner's sub-pixel
covariance is `σ² G⁻¹`, so `λ_min(G)` bounds its worst-direction error: the score ranks a corner
by how well it can be tracked, which the FAST response (contrast around a circle) does not.

**Results** (`config/tumvi_room.yaml`, with the motion prior of section 17; six starts each):

| | room1 ATE | room2 ATE | room3 ATE | rooms RPE trans | magistrale 2 ATE | features | Track |
|---|---|---|---|---|---|---|---|
| Strongest corners | 0.073 ± 0.007 | 0.063 ± 0.007 | 0.078 ± 0.004 | 0.92 cm | 3.47 ± 0.57 | 200 | 5.9 ms |
| Grid, FAST 20, FAST response | 0.052 ± 0.006 | 0.051 ± 0.009 | 0.059 ± 0.006 | 0.81 cm | | 150 | |
| **Grid, FAST 7, Shi-Tomasi (default)** | 0.036 ± 0.004 | 0.044 ± 0.002 | 0.052 ± 0.002 | 0.72 cm | 3.19 ± 0.30 | 275 | 17.2 ms |

Track: room 1, start 0, one run alone. EuRoC (60 s subsets, one run, ATE / RPE trans / RPE rot):
V1_01 0.076 m / 2.37 cm / 0.236° → 0.051 m / 2.26 cm / 0.233°; V1_02 0.061 m / 2.09 cm / 0.174° →
0.034 m / 2.00 cm / 0.141°.

**Cost.** Tracking time about triples. It grows mostly in two places, measured on room 1: stereo matching, 4.0 → 7.0 ms, because there are more
features and more of them have no right match (85 % matched against 96 %), so the curve search
runs for them every frame; and the essential-matrix RANSAC, 1.4 → 5.8 ms. 70 % of the RANSAC time
is in 120 frames (of 2,818) where fewer than half the tracks agree and RANSAC runs to its 1,000
iteration limit, and 106 of those 120 frames follow an auto-exposure step (the image brightness
changes by about 2×, the top 5 % of frame-to-frame changes), which breaks the brightness constancy
of the optical flow; weak-texture tracks suffer most. Two fixes were tried and dropped:

- Scaling the previous image by the exposure gain (ratio of median brightness over unsaturated
  pixels; it fits the steps to 0.6-4 grey levels, against 3-10 for matching mean and spread) cut
  tracking to 10.9 ms but made the rooms worse (0.045 / 0.049 / 0.059 m), plausibly because
  8-bit scaling by 0.4 loses gradient resolution and tracks that survive the step carry a bias.
- Capping RANSAC at 200 iterations saved little time and made room 1 worse (0.039 m).

Section 19 (predicted left-right matches, left-only retry every few frames) cuts the stereo
time. A gain-invariant patch aligner for the exposure steps was tried and dropped (section 20).

**Patch check** (`tracker.min_flow_zncc` = 0.5; 0 turns it off). Optical flow minimises
`Σ (I₁(x + d) − I₀(x))²`. After an exposure step `I₁ = a I₀ + b` the residual at the true match is
`(a − 1) I₀ + b`, not 0, and the minimum can move to another place. The ZNCC of the 15 px patches
around both ends of a track does not change under `a` (> 0) and `b`, so it is high at the true match
and usually low at a wrong one. A track below the limit is dropped as lost, before the outlier test, so wrong
tracks no longer count in the gate's inlier ratio. The limit follows from noise: a patch with
texture variance `σ_s²` and noise variance `σ_n²` in both frames has an expected ZNCC of about
`σ_s² / (σ_s² + σ_n²)` at the true match, so 0.5 is where noise equals texture. A stricter limit drops
faint, distant points, which hold the heading (section 20).

On the 199 brightness steps above 15 % of TUM-VI slides 3 (one run) it lowers the kept matches that are more than
3 px wrong from 1262 to 774 and those more than 30 px wrong from 434 to 118; the share of points kept
within 1 px goes from 44.8 to 42.9 %. The reference is optical flow on a brightness-matched image that
tracks back within 0.5 px. It does not bring back the tracks that a step loses.

ATE relative to neither setting (shipped TUM-VI calibration, automatic start, each run drops a random
5 % of the new corners; ratio and 95 % interval; six runs on the rooms, four on the others):

| | room1 | room2 | room3 | corridor 1 | slides 3 |
|---|---|---|---|---|---|
| Minimum of 5 tracks (10.4) | 1.12 (0.98–1.27) | 0.99 (0.94–1.05) | 0.98 (0.95–1.00) | 1.07 (0.66–1.74) | 1.04 (0.96–1.12) |
| Minimum of 5 and patch check | 1.08 (0.95–1.21) | 0.96 (0.91–1.01) | 1.04 (1.01–1.07) | 1.25 (0.85–1.85) | 1.07 (0.99–1.16) |

Neither improves the ATE: the filter's own gates already reject almost all wrong matches. Both are
on because they remove data that nothing else checks. A forward-backward check removes more wrong
matches (92 left of 1262) but also a fifth of the right ones on those frames, and made room 1 1.4 times worse.

## 19. Predicted Stereo Matches and an Edge-weighted Gate

Stage 2 tripled the tracking time (section 18). On room 1 the time went to the left-right search
(6.8 ms) and the essential-matrix RANSAC with its bad-prior check (8.4 ms).

**Predicted range.** With the motion prior, a tracked feature with inverse range `λ` along its ray
`b` is at `(R b + λ t)/λ` in the new frame, so its inverse range there is

```
λ' = λ / ‖R b + λ t‖
```

and that, not last frame's `λ`, seeds its left-right match.

**Direct refinement**. The match of a seeded feature starts at the curve
point `c(λ') = π₁(R_S b' + λ' p_S)` and goes straight to the 2-D refinement, without the ZNCC
search along ±30 % of `λ`. A range error `δλ` moves the start by about `f ‖p_S‖ δλ` ≈ 190 · 0.1 m
· δλ, under a pixel for `δλ` < 0.05 m⁻¹, well inside the refinement's reach; the ZNCC and
curve-distance checks still apply. If the direct refinement fails (a wrong or drifted seed), the
same call searches the seed's ±30 % window as before, so a bad seed cannot keep a track left-only
for good; this costs time only on failures. Seeds are moved only when the prior was trusted: not
after a bad-prior fallback (section 17) and not when the gate itself fell back to RANSAC.

**Left-only retry** (`stereo_retry_interval`). A tracked feature without a right match has no
seed and searches the whole curve (hundreds of ZNCC samples). It now does so every 5th frame and
stays a left-only observation in between; new corners always search. A match beyond 30 m
(`λ` < 1/30 m⁻¹, under a pixel of disparity) stores no seed, so it too joins this schedule. The
pyramids of both images are built once per frame and shared with the refinement.

**Edge-weighted gate** (`motion_prior.gate_px`). The angle gate of section 17 is uniform over
the sphere. The edge-weighted gate is the same test, but its whole threshold, the allowance for the prior's errors included,
is multiplied by `c²`, `c = max(min(cos θ₀, cos θ₁), 0.2)`, θ the angle of each ray from the
optical axis:

```
keep  ⇔  f·d ≤ c² · (gate_px + f (λ σ_t + |ω| σ_td))
```

This is **not** a RANSAC equivalent. On the normalised plane `(x/z, y/z)` an angle at θ grows by
`1/cos²θ` radially but `1/cos θ` tangentially, and RANSAC's Sampson distance is measured across
the epipolar line, which under forward motion is mostly the tangential direction. So at the 69°
detection limit this gate is up to `1/cos θ` ≈ 2.8× tighter than RANSAC, and tighter still for
the allowance terms, which RANSAC has no counterpart for. It is a deliberate down-weighting of
edge tracks, which carry the largest systematic error (section 15). Rays with `c` < 0.2 (beyond
78.5°, only tracks that drifted out past `max_detect_theta`) get the tightest threshold; they are
tested, not passed. The gate costs 0.05 ms instead of RANSAC's search and works from the prior's
motion instead of a 5-point hypothesis from the noisy tracks.

**Ablation of the edge scaling** (six starts each; magistrale 2 from frames 44 to 64; corridor 1 is
held out: it was not used to choose anything):

| Gate | room1 | room2 | room3 | magistrale 2 | corridor 1 |
|---|---|---|---|---|---|
| RANSAC (stage 2) | 0.036 ± 0.004 | 0.044 ± 0.002 | 0.052 ± 0.002 | 3.19 ± 0.30 | 0.22 ± 0.13 |
| **c², allowance scaled (default)** | 0.043 ± 0.002 | 0.042 ± 0.002 | 0.055 ± 0.003 | **2.49 ± 0.11** | **0.18 ± 0.04** |
| c², allowance unscaled | 0.041 ± 0.005 | 0.045 ± 0.003 | 0.047 ± 0.001 | 2.99 ± 0.12 | 0.27 ± 0.10 |
| exact plane scale `‖J_π(b₁) n̂⊥‖`, allowance scaled | 0.036 ± 0.005 | 0.043 ± 0.003 | 0.054 ± 0.002 | 3.41 ± 0.13 | 0.25 ± 0.05 |
| exact plane scale, allowance unscaled | 0.040 ± 0.004 | 0.047 ± 0.003 | 0.050 ± 0.003 | 3.55 ± 0.22 | 0.28 ± 0.08 |
| angle gate, rays beyond 69° dropped | 0.055 ± 0.005 | 0.050 ± 0.003 | 0.070 ± 0.001 | 2.33 ± 0.08 | 0.24 ± 0.05 |

The exact normalised-plane scale, the one that does match RANSAC, gains nothing on magistrale 2:
the gain comes from tightening at the edge, and the more it tightens (allowance scaled, or a hard
θ cap) the better magistrale 2 gets. The hard cap costs the rooms most; `c²` with the allowance
scaled is the best compromise and the only variant better than RANSAC on held-out corridor 1:
0.18 ± 0.04 m against 0.24 ± 0.05 m for the same code with RANSAC (`gate: false`), 2.3 standard
errors. The gate falls back to RANSAC in about 1 % of magistrale
2's frames (97 to 101 of 10,750 per start).

**Results** (`config/tumvi_room.yaml`, six starts each; Track: room 1, start 0, one run alone):

| | room1 ATE | room2 ATE | room3 ATE | rooms RPE trans | magistrale 2 ATE | Track |
|---|---|---|---|---|---|---|
| Stage 2 (grid, RANSAC) | 0.036 ± 0.004 | 0.044 ± 0.002 | 0.052 ± 0.002 | 0.72 cm | 3.19 ± 0.30 | 17.2 ms |
| + predicted stereo, retry 5 | 0.036 ± 0.003 | 0.047 ± 0.004 | 0.053 ± 0.004 | 0.72 cm | 3.40 ± 0.20 | 14.5 ms |
| + angle gate | 0.045 ± 0.003 | 0.045 ± 0.002 | 0.048 ± 0.002 | 0.72 cm | 3.69 ± 0.18 | |
| **+ edge-weighted gate (default)** | 0.043 ± 0.002 | 0.042 ± 0.002 | 0.055 ± 0.003 | 0.69 cm | **2.49 ± 0.11** | 12.4 ms |

Predicted stereo and the retry alone do not improve accuracy (magistrale 2 3.19 → 3.40, 1.4
standard errors, noise); they are for speed. The accuracy gain is the gate's. All starts come
from one recording per sequence, so the spreads measure sensitivity to the start frame, not
variation across recordings.

EuRoC kept RANSAC at this stage, on rectified images (V1_01 / V1_02 with the plane gate 0.053 / 0.035 m, with
RANSAC 0.051 / 0.034 m). It now runs on the raw images with the same tracker settings as TUM-VI, this gate
included ([results](benchmarks.md#euroc)).

## 20. ECC Patch Alignment

*An experiment, no longer in the code: it was off in every shipped config and was removed with the
other unused paths. The derivation and the results are kept here; the last version of the code is
`src/patch_aligner.cpp` at commit 2e21d8c.*

Lucas-Kanade minimises the sum of squared differences `Σ (I(x + d) − T(x))²`, which assumes the
brightness does not change. TUM-VI's auto-exposure changes it in steps of about 2× (section 18),
and the two cameras of the pair differ in gain and vignetting. ECC (enhanced correlation
coefficient, Evangelidis and Psarakis 2008) instead maximises the zero-mean normalised correlation

```
ρ(p) = t̂ᵀ î(p) / ‖î(p)‖
```

with `t̂` the zero-mean template scaled to unit norm and `î(p)` the zero-mean patch at `p`. `ρ` does
not change under `I → a I + b`. Linearising `î(p + Δ) ≈ î + G Δ` (`G` the zero-mean gradients of
the patch, `n × 2`), the maximum of the linearised `ρ` over `Δ` is

```
Δ = (GᵀG)⁻¹ Gᵀ (κ t̂ − î),    κ = (‖î‖² − îᵀ P î) / (t̂ᵀ î − t̂ᵀ P î),    P = G (GᵀG)⁻¹ Gᵀ
```

iterated from the start (`patch_aligner.hpp`, translation only, at most 10 steps of at most 4 px
in all). It is local, which the motion prior makes sufficient: the start is 0.12 px median and
1.3 px at the 99th percentile from the answer. The cost per iteration is that of an LK iteration
on one level. On a synthetic shift with gain 0.45 and offset 40, LK lands 3.6 px off on average,
ECC 0.06 px (the 8-bit quantisation of the darker image).

ECC could replace LK in the temporal tracking from the predicted pixel (`motion_prior.ecc`; window
15 px, coarse to fine over the same pyramid levels as the predicted flow, accepted at ZNCC ≥
`ecc_min_score` = 0.5) and in the left-right refinement (`stereo_ecc`; the matcher's ZNCC and gate
checks unchanged). A bad prior still falls back to the full LK pyramid (section 17). **Both were off
(opt-in) in the shipped configs**, for the results below.

**Two flaws, found on a held-out sequence.** The first version (one level, ZNCC ≥ 0.8) made
TUM-VI corridor 1, a sequence not used for any tuning, 2.5× worse than LK (0.18 → 0.45 m). The
error was heading drift: −3.6° at the end against −1.8° with LK. It is not ECC's precision (on
real frame pairs its forward-backward error is 0.02 px against LK's 0.01 px, with no mean bias),
not exposure steps (ECC on only those frames, or on all but those, is as bad), and not wrong
tracks (a forward-backward check does not help). Two causes:

- *Basin.* A single level only has the basin of its window. From a start 3 px off, a quarter of
  the corners on corridor 1 converge to a wrong optimum, biased towards the start (0.16 px on
  average); one coarser level first brings that to 0.003 px. Rotations shift the prediction
  error consistently, so this bias turns into a heading bias. (`alignEccPyramid`; corridor 1
  0.45 → 0.34 m.)
- *Acceptance.* ZNCC ≥ 0.8 drops faint, blurred points far down a corridor, which constrain the
  heading most. At 0.5 the heading drift is LK's again (−1.9°); corridor 1 0.34 → 0.25 m (0.7:
  0.31 m).

**Results** (six starts each; magistrale 2 from frames 44 to 64; corridor 1 held out):

| | room1 | room2 | room3 | magistrale 2 | corridor 1 | EuRoC V1_01 / V1_02 |
|---|---|---|---|---|---|---|
| **LK (stage 3, default)** | 0.043 ± 0.002 | 0.042 ± 0.002 | 0.055 ± 0.003 | 2.49 ± 0.11 | **0.18 ± 0.04** | **0.051 / 0.034** |
| ECC, one level, ZNCC ≥ 0.8 | 0.034 ± 0.002 | 0.057 ± 0.001 | 0.027 ± 0.001 | 1.99 ± 0.14 | 0.45 ± 0.02 | 0.053 / 0.031 |
| ECC, coarse to fine, ZNCC ≥ 0.5 | 0.032 ± 0.002 | 0.053 ± 0.001 | 0.028 ± 0.002 | 2.23 ± 0.21 | 0.25 ± 0.05 | 0.056 / 0.045 |
| + review fixes (opt-in) | 0.033 ± 0.002 | 0.054 ± 0.001 | 0.029 ± 0.001 | 2.46 ± 0.24 | 0.27 ± 0.06 | |
| ECC stereo only (LK temporal) | 0.044 ± 0.003 | 0.048 ± 0.002 | 0.058 ± 0.003 | 2.35 ± 0.16 | 0.25 ± 0.12 | |

The review fixes (stereo ECC coarse to fine as well; a coarse level moves the start only if it
matches at ZNCC ≥ `ecc_min_score`; patches near the border extended by replication instead of
dropped) are correctness fixes; their effect is within noise on the rooms and corridor 1, and
magistrale 2's 0.23 m loss is 1.8 standard errors. ECC halves the error on rooms 1 and 3, is level
with LK on magistrale 2, and is worse on room 2 (error spread
over the whole run, not a scale error), on corridor 1 (0.27 against 0.18 m) and on EuRoC. Its
right-match share is higher (92 % against 84 %). With only rooms 1 and 3 clearly better and room 2,
corridor 1 and EuRoC worse, it stayed opt-in (the study's prototype showed the same room 2 loss).

## 21. Reference Patches

**Problem.** Matching a feature against its patch in the previous frame measures the step
`d_k = u_k − u_{k−1} + e_k`. The pixel after `n` steps carries the sum of the errors,

```
δu_n = Σ e_k,    σ(δu_n) = σ_e √n  (independent errors),    |δu_n| = n |μ|  (a common bias μ)
```

and the filter, which models every observation with an independent error, sees a slow motion of the
point. Part of `e_k` is systematic: a translation-only match ignores that the patch also turns,
scales and, on the fisheye, distorts between the two frames.

**Reference patch** (`tracker.reference_patches`). Each feature keeps a 41 px cut-out of the frame
where it was detected, its pixel `u₀`, its inverse range `λ` there, and the camera motion since,
`T = (R, t)`, chained from the motion priors (section 17). In every frame the patch is resampled for
that motion. For a surface of constant range around the point

```
w(u) = π(R π⁻¹(u) + λ t),    A = ∂w/∂u at u₀   (central differences, ±2 px)
```

and `T(x) = I₀(u₀ + A⁻¹ x)` is what the feature should look like now (`patchWarp`,
`makeTemplate`). An error of the chained motion only bends the template, to second order in the
patch size; it does not enter the measured position. The match then has the error of one
alignment, whatever the age of the track.

**Alignment.** What is left is a shift, found together with a gain `a` and an offset `b`:

```
min over d, a, b of  Σ (I(p + x + d) − a T(x) − b)²
```

With `T` zero-mean, let `g` be its gradient with the parts along `T` and along the constant
removed. For small `d`, `I(p + x) ≈ a (T(x) − ∇Tᵀ d) + b`, and since `Σ g T = Σ g = 0`

```
Σ g I = −a (Σ g gᵀ) d     ⇒     d = −(Σ g gᵀ)⁻¹ (Σ g I) / a,     a = Σ T I / Σ T²
```

The matrix belongs to the template and is inverted once; an iteration needs the five sums
`Σ I, Σ I², Σ T I, Σ g I` over 16×16 pixels. The search is at full resolution, from the predicted
pixel. A shift has the same bilinear weights at every pixel, so the sums vectorise.

**Fallback.** A match counts if it converges, its ZNCC is at least 0.85 and it lies within 3 px of the
prediction. All other features go through the optical flow of section 17, and the flow's pixel is
then refined on the reference patch (ZNCC ≥ 0.8, within 2 px), before the outlier test. If that fails
too, the feature keeps the flow's pixel and gets a new reference in this frame. If the tracks contradict
the motion prior (section 17), all references start again. So a strict ZNCC does not drop faint, distant
points, which was the flaw of the ECC experiment (section 20). The gates of sections 17 to 19 run on
all of them. The left-right match of a feature with a range uses the same aligner with
`T = T_c1_c0` and the current left patch, before the Lucas-Kanade refinement.

**Track error.** TUM-VI room 1, distance of the new ray from the epipolar plane of the first
observation under ground-truth poses, in pixels at the image centre (median; share above 2 px):

| Age of the track | Previous frame | Reference patch (after optical flow) |
|---|---|---|
| 1 frame | 0.23 (0.9 %) | 0.22 (0.8 %) |
| 10 frames | 0.73 (12.2 %) | 0.55 (7.5 %) |
| 20 frames | 0.91 (21.7 %) | 0.60 (12.2 %) |

The ground truth's own error is part of these numbers.

**Limits.** The patch is taken to lie at one range: slanted surfaces and occlusion edges break this.
Without a motion prior the references start again.

## 22. Selection by Information

Section 18 fills empty cells with their best corner. That spreads the features, but does not ask
what each one adds. To first order a feature with unit ray `b` at inverse range `λ` measures a
small camera motion `(θ, p)` through

```
H = (f cos θ_b / σ) · P [ [b]×   λ I ],     P: the two directions across b
σ² = σ_s² + σ_n² / λ_min(G)                 σ_s = 0.3 px, σ_n = 5 grey levels
```

`σ` is the matching error of section 18 with a floor for what the patch model misses, and `cos θ_b`
gives edge features less weight, as the gate of section 19 does. A distant point (`λ → 0`) measures
only rotation, a near one both.

**Greedy choice.** With `C` the covariance that the tracked features
and the corners taken so far leave, a corner multiplies the determinant of the information by

```
det(C⁻¹ + HᵀH) / det(C⁻¹) = det(I₂ + H C Hᵀ)
```

The corner with the largest factor, divided by one plus the number of features in its cell, is taken,
`C` is updated (a 2×2 inverse), and so on up to `max_features`. The log-determinant is monotone and
submodular in the set, so the greedy choice without the cell factor reaches at least `1 − 1/e` of the
best possible gain; the cell factor is a heuristic for errors that neighbouring features share. The
minimum distance and the cap per cell of section 18 stay. A new corner has no range yet and takes a
mean of the tracked ranges, weighted by about the inverse fourth power of the distance. A stereo match
beyond 30 m counts as a point at 50 m, not as one without a range. The three strongest corners of each cell
compete first; the next ones follow while the frame still misses features.

**Results.** Together with the reference patches, and with 150 instead of 300 features, the ATE over 21 TUM-VI
sequences falls to 0.70 of the previous front end's (95 % interval 0.60–0.83), better on 18. Magistrales 2 and 3
get about 50 % worse. On magistrale 2,
150 features chosen by grid give 1.45 m and 150 chosen by information 0.79 m, both without reference patches.

## 23. Auxiliary IMUs

Further IMUs on the same rigid body (`imu.auxiliary`). The base IMU alone propagates the filter. The readings
of an auxiliary IMU between two frames `i` and `j` are preintegrated (section 11.2) into `(ΔR, Δv, Δp)` and used
as one measurement of the relative motion. The filter thus needs no common sampling times, and an IMU that
fails only stops giving measurements.

**Prediction.** With the pose `X = (R_x, l)` of the auxiliary IMU in the base IMU, the bias- and
scale-corrected base rate `ω` and `T = t_j − t_i`:

```
ΔR̂ = R_xᵀ R_iᵀ R_j R_x
Δv̂ = R_xᵀ [ R_iᵀ (v_j + R_j (ω_j × l) − v_i − g T) − ω_i × l ]
Δp̂ = R_xᵀ [ R_iᵀ (p_j + R_j l − p_i − v_i T − ½ g T²) − l − (ω_i × l) T ]
```

`ω × l` is the velocity of the lever arm. A shift of the position and a turn about gravity leave all three
unchanged, so `H N = 0` for the unobservable directions of section 10.7 when the Jacobians on `p`, `v`, `θ` use
the first estimates. The test holds this to 1e-9.

**States.** The covariance gets a copy of `(p, v, θ)` at the start of the interval (9), and for each IMU

| States | Size | Default prior |
|---|---|---|
| Gyro and accelerometer bias | 3 + 3 | 0.1 rad/s, 0.5 m/s² |
| Gyro scale | 3 | 5e-3 |
| Rotation and lever arm to the base IMU | 3 + 3 | 0.01 rad, 5 mm |
| Time offset `t_a`: stamp + `t_a` = time of the base IMU | 1 | 1 ms |

The copy is not one of the camera clones, because it needs the velocity and must not depend on which frames
stay in the window. The biases start at zero. Their priors have to cover the true bias: with 0.01 rad/s, the
gate rejected every measurement of an IMU whose gyro bias was 0.08 rad/s, and it never recovered.

**Noise.** `R` is the preintegration covariance plus that of the two base readings in `ω_i` and `ω_j`
(`σ_g²/dt` each). Those two readings are also part of the propagation, and this small correlation is neglected. A χ²
gate at 95 % with 9 degrees of freedom decides on each measurement.

**Lever arm Jacobian.** The column of `Δv` on `l` is `R_xᵀ (R_ij [ω_j]× − [ω_i]×)`. If it uses the same noisy
rates as the residual, their product has a mean that is not zero, and the lever arm is pulled towards zero, by
up to 12 mm in simulation. The Jacobian therefore takes the change `ω_j − ω_i` from older readings, which are independent of
those in the residual. The column of `Δp`, `R_ij − I − T [ω_i]×`, is a small difference of large terms, so
the rate also has to agree with the rotation of the interval: `T ω_i = Log(R_ij) − ½ T (ω_j − ω_i)`.

**Simulation** (`auxiliary_imu_test`; every IMU has the noise of the base IMU, the mounting errors are drawn from the
priors):

| Check | Result |
|---|---|
| Position and attitude NEES, two auxiliary IMUs, 4 runs of 30 s | 3.6 and 3.5 (ideal 3) |
| Normalised innovation per degree of freedom, after the gate | 0.88 |
| RMSE with two auxiliary IMUs against none, 6 runs that end with 5 s without images | position 0.75, attitude 0.84 |
| An IMU that sends wrong readings or none from 10 s on | the error stays below 1.5 times that of the run without a failure |

**Limits.** The estimated time offset is somewhat overconfident: over 12 runs its error had an RMS of 2.0 times the
stated σ of about 0.09 ms. The Ouster IMU below has 17 to 44 % of its measurements rejected, so its noise is not
well described by 1.5 times the data sheet values.

**Known second IMU.** EuRoC V1_01 with an IMU made from the first one (rotated, 3 ms late, with a bias and added
noise): the filter recovers the time offset to 0.01 ms and the zero lever arm to 0.4 mm.

**Real IMUs.** Hilti SLAM Challenge 2021, UZH Tracking Area Run 2 (90 s, motion capture), front stereo pair at
half resolution. The base IMU is the BMI085, the auxiliary ones the ADIS16445 and the IMU of the Ouster lidar. With
images throughout, the ATE hardly changes: 0.122 m without, 0.126 m with the ADIS16445, 0.114 m with both. The gain
shows when the images are black for 4 s. Position error at the end of the blackout, one run each for nine starts:

| Auxiliary IMUs | RMS | Median | Lower than without |
|---|---|---|---|
| none | 0.38 m | 0.23 m | |
| ADIS16445 | 0.27 m | 0.18 m | 6 of 9 |
| ADIS16445 and Ouster | 0.25 m | 0.18 m | 6 of 9 |

The blackout with the largest error (0.96 m) dominates the RMS, and one recording is a small sample.

## 24. Alignment with a Floorplan

`scripts/align_floorplan.py` puts a finished trajectory in the frame of a building floorplan (Localization task of the
Hilti-Trimble SLAM Challenge 2026). It runs after the filter and does not change it.

**Start pose.** The filter cannot see its global position and heading (§10.7). One published pose of cam0, about 5 s into
the recording, gives both. Of the rotation only the part about gravity is used,
`ψ₀ = 2 atan2(q_z, q_w)` of `q_start ⊗ q_filter⁻¹`, because roll and pitch are observable. A heading error `δψ` moves the
path by `δψ · d` at the distance `d`: 1° is 0.9 m after 50 m.

**Wall points.** Every track that the filter accepts has a triangulated point (`x, y, z` in `tracks.csv`). Points between
0.6 m below and 1.6 m above the camera, seen from less than 8 m, are kept, which leaves out the floor and the ceiling.
Many of them lie on walls and columns, the rest on material and equipment that the plan does not show.

**Unknowns.** A planar correction `x_k = (d_k, ψ_k)` at a knot every 3 s, linear in between. A point `q` seen at time
`t` from the camera position `m(t)` moves to

```
q' = Rz(ψ(t)) (q − m(t)) + m(t) + d(t)
```

**Cost.** With `D` the distance to the nearest wall surface in the plan and `ρ` the Geman-McClure kernel of scale `s`:

```
Σ_i w ρ_s(D(q'_i)) / σ_d²                                 points on walls
+ Σ_k (ψ_{k+1} − ψ_k)² / (σ_ψ² Δt)                        heading drift
+ Σ_k ‖d_{k+1} − d_k − ½(ψ_k + ψ_{k+1}) J Δm_k‖² / (σ_p² Δt)   position drift, J = 90° turn
+ (x(t₀)) in the metric of the start pose
```

The third term is zero when a heading error turns the rest of the path rigidly, so a heading correction found in one room
carries on into the next. `ρ` limits what a point on unmapped material can do, and `w` = 0.1 allows for the errors that
neighbouring points share. Gauss-Newton solves it; all terms but the first are quadratic.

**Capture range.** The kernel sees a wall only within `3s`, and a wide one also catches material that stands in front of a
wall. The path is therefore matched outwards from the start pose, 15 s more at a time. The random walk predicts the
correction of the new part from the part before it, so the error to capture is the drift of 15 s and not that of the
whole recording, and `s` can start at 0.25 m.

**Unscored recordings.** Horizontal error without any alignment, and the score of the challenge (100 at 0 m, 1 at 10 m).
The settings were chosen on these five:

| Recording | Start pose only | | With the walls | |
|---|---|---|---|---|
| | RMSE | Score | RMSE | Score |
| floor 2, 2025-10-28, run 2 | 0.110 m | 95.8 | 0.078 m | 96.9 |
| floor 2, 2025-10-28, run 1 | 0.282 m | 89.9 | 0.053 m | 97.9 |
| floor 1, 2025-05-05, run 1 | 0.169 m | 93.4 | 0.062 m | 97.7 |
| floor 2, 2025-05-05, run 1 | 0.150 m | 94.2 | 0.068 m | 97.2 |
| floor UG1, 2025-10-16, run 1 | 0.545 m | 81.8 | 0.254 m | 92.4 |
| **Mean** | **0.251 m** | **91.0** | **0.103 m** | **96.4** |

The settings matter little: with the narrow first kernel, a third of the point weight and other height limits change the
mean score by at most 0.2. What matters is the capture range. Mean score of the five recordings with drift added on purpose:

| Added drift | Start pose only | Whole path at once | Outwards from the start |
|---|---|---|---|
| Heading ±2° per 100 s | 85 | 93 | 96 |
| Jump of 1 m within 5 s | 76 | 85 | 94 |
| Jump of 2 m within 5 s | 68 | 69 | 74 |

**Refined path.** `--refined-trajectory` takes a more accurate path of the same recording, for example from an offline
batch solution. Each point keeps its place in the camera that saw it: `q → p₁ + R₁R₀ᵀ (q − p₀)`, with the pose of the
filter `(R₀, p₀)` and the refined one `(R₁, p₁)` at the time of the point. The random walk is then tighter
(0.03 °/√s and 0.008 m/√s instead of 0.12 and 0.03): with the wide one the matching left the correct walls on floor UG1
and the score fell to 64. On the five recordings above the mean score is 97.5 instead of 96.4, and 97.3 instead of
92.4 on floor UG1. A twofold change of the random walk or a threefold one of the point weight changes the mean by at most
0.2.

**Length.** A refined path drifts so little that an error of its length can be told from drift. Its correction has a
fourth component, the scale `s_k`: `q' = (1 + s) Rz(ψ) (q − m) + m + d`, and `½(s_k + s_{k+1}) Δm_k` joins the turn in the
third term of the cost. The scale is a random walk of 0.001 /√s, held near zero by σ = 0.005 for every 20 s. On its own
this makes floor UG1 worse, because the scale lets the path follow material next to the walls. Points therefore count
fully only on tall structure: the points within 10 cm in plan and 20 s span more than 0.6 m in height. The others get a
weight of 0.1. Mean score of the five recordings with a length error added over 80 s:

| Largest length error added | No scale | Scale | Scale and tall structure |
|---|---|---|---|
| none | 97.5 | 97.3 | 97.5 |
| +2 % | 95.8 | 96.4 | 97.0 |
| −2 % | 95.4 | 97.3 | 97.4 |
| +4 % | 92.3 | 95.2 | 95.9 |

**Limits.** A jump of 2 m within a few seconds is not recovered: the path then stays where the filter put it, or locks onto
a parallel wall. In large halls with few walls (floor UG1) single stretches stay up to 0.7 m off.

**Scored recordings.** One run each on the 24 recordings of the task, with the settings frozen before. The refined paths
come from an offline batch solution that is not part of this repository yet.

| | Filter, start pose only | Filter, with the walls | Refined path, start pose only | Refined path, walls without scale | Refined path, walls with scale |
|---|---|---|---|---|---|
| Total score (of 2400) | 2042 | 2267 | 2261 | 2327 | 2334 |
| Mean RMSE | 0.42 m | 0.18 m | | 0.08 m | 0.07 m |
| Median RMSE | 0.34 m | 0.09 m | | 0.05 m | 0.06 m |

The evaluation server gave 2267.36 for the second column. The other totals were computed with the published ground truth
and the formula of the challenge. With the path of the filter, 22 of the 24 recordings gain from the walls and two lose
0.1 and 0.4 points. The scale and the tall structure were added after the fourth column showed 86 points for floor UG1,
2025-12-03, run 1, whose refined path is up to 2 % too long; it now gets 94.5. The gain is not uniform: floor 6,
2025-07-07, run 1 falls from 98.4 to 95.8, and eleven others lose up to 0.8.

---

*Source references: `src/imu_propagator.cpp`, `src/msckf_math.cpp`, `src/schmidt_msckf.cpp`,
`src/camera_model.cpp`, `src/guided_matcher.cpp`, `src/stereo_tracker.cpp`, `src/motion_prior.cpp`,
`src/patch_aligner.cpp`, `src/feature_selector.cpp`,
`src/static_initializer.cpp`, `src/imu_preintegration.cpp`, `src/dynamic_initializer.cpp`,
`src/stereo_window.cpp`, `src/vi_window.cpp`, `src/dynamic_start.cpp`, `src/auxiliary_imu.cpp`, `include/ekf_vio/sequencer.hpp`, `include/ekf_vio/types.hpp`, `scripts/align_floorplan.py`*
