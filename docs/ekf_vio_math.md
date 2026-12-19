# Schmidt-MSCKF VIO — Mathematical Reference

---

## 0. System Overview

The filter fuses two sensors running at different rates:

| Sensor | Rate | Role |
|--------|------|------|
| IMU (gyro + accel) | ~200 Hz | **Predict** — propagates pose, velocity; biases and gyro scale keep their value |
| Stereo camera | ~20–30 Hz | **Update** — corrects state via reprojection residuals |

The architecture is a **tightly-coupled Error-State EKF** (ES-EKF):
- The *nominal state* is propagated with full nonlinear kinematics (RK4).
- The *error state* (small perturbation δx) is kept Gaussian and propagated linearly.
- The EKF covariance P lives entirely in error-state space (18×18 for the IMU state).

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

The full pose is stored as `Sophus::SE3d T_wb` (world←body).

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

```
P ∈ ℝ¹⁸ˣ¹⁸   (symmetric positive-definite)
```

Indexed in the same order as δx above.

---

## 2. IMU Measurement Model

Raw IMU readings contain sensor noise and slowly-varying biases. The gyroscope also has
a small scale error per axis:

```
ω_meas = ω_true / (1 + s_g) + b_g + n_g   (gyroscope, per axis)
a_meas = a_true + b_a + n_a               (accelerometer)
```

**Corrected inputs** used for integration:

```
ω_c = (1 + s_g) ∘ (ω_meas − b_g)     (corrected angular velocity)
a_c = a_meas − b_a                   (corrected specific force)
```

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
```

where `g = [0, 0, −9.81]ᵀ` m/s² (world frame, z-up convention).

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

**4th-order Runge-Kutta (RK4)** achieves O(dt⁵) local truncation error (O(dt⁴) global)
by evaluating derivatives at four intermediate points within the interval and
forming a weighted average.  For the same 5 ms step, RK4 reduces integration
error by a factor of roughly (dt)² ≈ 2.5×10⁻⁵ compared to Euler —
negligible compared to IMU noise.

#### The coupled ODE system

The predict step must integrate three quantities simultaneously because they are
mutually dependent:

```
ẋ  = f(x, u)           Nominal state kinematics  (depends on current R)
Φ̇  = F(x) · Φ          Transition matrix ODE     (depends on current F, which depends on x)
Q̇_d = F·Q_d + Q_d·Fᵀ + GQ_cGᵀ   Discrete noise ODE  (depends on current F and Q_d)
```

with initial conditions `Φ(0) = I₁₅`,  `Q_d(0) = 0₁₅`.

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
Integrating it with the same RK4 weights as the state gives the correct
discrete additive noise for that interval without approximation.

The transition matrix Φ satisfies its own matrix ODE:

```
Φ̇ = F(t) · Φ,     Φ(0) = I
```

RK4 on this equation gives an O(dt⁴) accurate state transition matrix — far
better than the `Φ ≈ I + F·dt` first-order approximation.

---

### 4.1 IMU Bracketing and Midpoint Interpolation

Two IMU readings bracket the interval: `[imu_prev, imu_curr]`.
Linear interpolation gives the midpoint:

```
ω_start = (1 + s_g) ∘ (ω_prev − b_g),    a_start = a_prev − b_a
ω_end   = (1 + s_g) ∘ (ω_curr − b_g),    a_end   = a_curr − b_a
ω_mid   = ½·(ω_start + ω_end)
a_mid   = ½·(a_start + a_end)
```

Exact intermediate rotations are pre-computed via SO(3) exponential (no linearisation):

```
R_mid = R₀ · Exp(ω_mid · ½·dt)
R_end = R₀ · Exp(ω_mid · dt)
```

Under linear ω(t), `∫₀^dt ω dt = ½·(ω_start + ω_end)·dt = ω_mid·dt`, so the full step uses the
midpoint rate.  The neglected Magnus commutator term is `(dt²/12)·[ω_start × ω_end]`, i.e. O(dt³).

**Image-time propagation.**  Images fall between IMU samples.  Before each visual update the runner
propagates once more from the last IMU sample to the image timestamp, holding that sample (ZOH).
Skipping this leaves an attitude error of `|ω|·(t_img − t_imu)` in the innovation, with
`t_img − t_imu` uniform in `[0, dt_imu)`, so `½·dt_imu` on average.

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
R_new = R_end                          ← exact SO(3) rotation, no approximation

Φ   = I   + (dt/6)·(dΦ₁  + 2·dΦ₂  + 2·dΦ₃  + dΦ₄ )    O(dt⁵) error
Q_d =       (dt/6)·(dQ₁  + 2·dQ₂  + 2·dQ₃  + dQ₄ )    O(dt⁵) error

P_new = Φ · P_old · Φᵀ + Q_d
P_new = ½·(P_new + P_newᵀ)            ← force symmetry
```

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
δv̇  [  0      0   −R_wb·[a_c]×    0          −R_wb     0                  ]   row 3:6
δθ̇  [  0      0   −[ω_c]×   −diag(1+s_g)      0    diag(ω_meas − b_g)   ]   row 6:9
δḃ_g[  0      0      0             0             0       0                  ]   row 9:12
δḃ_a[  0      0      0             0             0       0                  ]   row 12:15
δṡ_g[  0      0      0             0             0       0                  ]   row 15:18
```

Key blocks:

| Block | Expression | Physics |
|-------|-----------|---------|
| F[0:3, 3:6] | I | Velocity drives position |
| F[3:6, 6:9] | −R_wb·[a_c]× | Rotation error couples into velocity via skew of specific force |
| F[3:6, 12:15] | −R_wb | Accel bias error drives velocity error |
| F[6:9, 6:9] | −[ω_c]× | Gyro reading drives rotation error (attitude dynamics) |
| F[6:9, 9:12] | −diag(1 + s_g) | Gyro bias error drives rotation error |
| F[6:9, 15:18] | diag(ω_meas − b_g) | Gyro scale error drives rotation error, in proportion to the rate |

**Important:** F is re-evaluated at each RK4 stage using the stage's intermediate rotation R,
not the current state rotation. This is what makes the full RK4 accurate — F(x) changes as
R evolves through the interval. The `δb_g` and `δs_g` columns are the exception: the filter takes
`b_g` and `s_g` in them at their initial values (section 10.7).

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

The gyro noise strictly enters as `−diag(1 + s_g)`. That factor is below 1 % and is left out.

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
World (w) ←──── T_wb ────── Body/IMU (b) ←──── T_cam_imu ────── Camera (c)
```

| Transform | Direction | Storage |
|-----------|-----------|---------|
| `T_wb` | world ← body | `state_.T_wb` (SE3d) |
| `T_cam_imu` | camera ← IMU/body | `cam_.T_cam_imu` (SE3d, fixed extrinsic) |

**World → Camera:**
```
p_c = T_cam_imu · T_wb⁻¹ · p_w
    = R_ci · R_wbᵀ · (p_w − t_wb) + t_ci
```

**Camera → World:**
```
p_w = T_wb · T_cam_imu⁻¹ · p_c
```

---

## 8. Stereo Projection Model

For a 3D point `p_c = [x, y, z]ᵀ` in the left camera frame:

```
Left image:   u_l = fx·x/z + cx,      v_l = fy·y/z + cy
Right image:  u_r = fx·(x−b)/z + cx,  v_r = v_l      (rectified horizontal stereo)
```

where `b` is the stereo baseline (metres). The right camera shifts the x-coordinate only —
`v_r = v_l` because the cameras are rectified to the same horizontal plane.

**Stereo triangulation** (inverse of projection):

```
d = u_l − u_r          (disparity, always > 0 for points in front)
Z = fx·b / d
X = (u_l − cx)·Z / fx
Y = (v_l − cy)·Z / fy
```

---

## 9. Keyframe Window — Stochastic Cloning

The estimator state is the IMU error state, N cloned IMU poses and M Schmidt landmarks
(section 10.6):

```
x = [ x_I (18) | δp_c1, δθ_c1 | … | δp_cN, δθ_cN | δp_f1 … δp_fM ]      dim = 18 + 6N + 3M
```

**Cloning** (once per stereo frame). The clone is a copy of the current pose, so with
`J = [I₃ 0 0 0 0 0 ; 0 0 I₃ 0 0 0]` (rows δp, δθ of x_I):

```
P ← [ P      P Jᵀ_full ]
    [ J P    J P_II Jᵀ ]
```

which encodes perfect correlation between the new clone and the current pose.

**Propagation** only touches the IMU block and its cross terms:
`P_II ← Φ P_II Φᵀ + Q_d`, `P_IC ← Φ P_IC`; clone rows are unchanged.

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
- `f` is `fx` for both image axes. The rectified cameras of TUM-VI and EuRoC have fx ≈ fy.
- When the camera moves forward, points near the centre of the image hardly shift, so the median stays small.
  There the field-of-view rule does the work.

When there are more than 5 keyframes, the one that leaves is the one with the smallest share of its
features visible in the current frame, the oldest of equals. The newest keyframe never leaves,
because it is the reference of the next decision.

### 9.2 Frames that are not keyframes

Their measurements are used before they leave. A track of `k` stereo observations gives `3k − 3`
rows after its point is projected out, so one frame alone gives none. An ordinary frame therefore
waits for the next one, and both leave together. Each live track that both have seen gives a
3-row residual from these two observations, which are then deleted from the track. So after an
update the window has at most 5 + 2 + 1 clones; the extra one is a frame that waits.

**Nothing is used twice.** Split the observations of one track into the set A of the pair and the rest B.
Their noise is independent, and each set is multiplied by the left nullspace of its own `H_f`:

```
r_A° = N_Aᵀ H_xA δx + N_Aᵀ n_A,     r_B° = N_Bᵀ H_xB δx + N_Bᵀ n_B,     E[n_A n_Bᵀ] = 0
```

Each residual is free of the point error and each measurement is in exactly one of them. The price is
information: the joint projection has `3(a + b) − 3` rows, the two together `3(a + b) − 6`. The three
missing rows say that A and B see the same point. This is a loss, not an inconsistency.

**Why the short-term part is needed.** A keyframe leaves only when a new one comes. While the camera stands
still, no track ends and no keyframe leaves. Without the pairs the filter then had no update for the
first 4 s of room3 and drifted 0.8 m on the IMU alone.

---

## 10. MSCKF Update — Stereo Reprojection

### 10.1 Observation model

Feature `p_f` (world) seen from clone `i` with pose `T_wb,i`; camera point
`p_c = R_cb R_wbᵀ (p_f − p_wb) + p_cb`. Rectified stereo gives
`z = [u_l, v_l, u_r]` (section 8). Linearising about the triangulated `p̂_f`:

```
r_i = z_i − h(x̂, p̂_f) ≈ H_x,i δx + H_f,i δp_f + n_i,     n_i ~ N(0, σ²I₃)

H_pose,i = J_π · [ −R_cw ,  R_cb [p_b]× ]     (3×6, columns δp_ci, δθ_ci)
H_f,i    = J_π · R_cw                          (3×3)
```

with `p_b = R_wbᵀ (p_f − p_wb)` and right perturbation `R ← R Exp(δθ)`. Note
`H_f,i = −(position block of H_pose,i)`, a property the unit tests check.

### 10.2 Triangulation

Inverse-depth Gauss-Newton anchored at the first in-window observation,
`p_A = (1/ρ)[α, β, 1]`, seeded with the stereo point. Rejected if the normal matrix is
ill-conditioned, the depth is outside [0.2, 60] m, or the RMS reprojection error exceeds 3 px.

### 10.3 Nullspace projection

Stack all observations of the track: `r = H_x δx + H_f δp_f + n` (m = 3k rows).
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
- **Compression**: if the stacked rows exceed `dim(x)`, thin QR `H = Q₁ T_H` and use
  `(T_H, Q₁ᵀ r)`. Lossless because `Q₁ᵀ n` keeps covariance σ²I.
- **Update**. The clone measurement has zero IMU columns, so H is built over the clone
  columns C only (each track over just the clones that observed it):

```
P Hᵀ = P[:, C] H_Cᵀ,   S = H_C P_CC H_Cᵀ + σ² I,   K = P Hᵀ S⁻¹,   δx = K r
P ← P − K (P Hᵀ)ᵀ,  then  P ← ½(P + Pᵀ)
```

  For the optimal gain this equals the Joseph form exactly, with one n×m×n product
  instead of three n³ ones. Corrections go to the IMU state and every clone
  (`R ← R Exp(δθ)`).

### 10.5 When tracks are used

A track is processed when it is lost, when a keyframe that has seen it is about to be
marginalised, or when it is promoted to a landmark (section 10.6). It needs at least
`min_track_length` in-window observations. Pairs of ordinary frames add a 3-row residual for each
live track that both have seen (section 9.2).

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

**Observations.** A landmark seen in the current frame gives a 3-row residual against the
newest clone (which equals the current pose): `H = [H_pose on π_N, H_f on f_j]`, gated with
χ²₀.₉₅(3). A landmark that fails the gate, or that the tracker lost, is marginalised.

**Schmidt update.** With `K = [K_A; 0]`, `K_A = (P Hᵀ)_A S⁻¹` and `S = H P Hᵀ + σ²I`, the
Joseph form `(I − KH) P (I − KH)ᵀ + σ² K Kᵀ` expands, block by block, to

```
P_AA ← P_AA − K_A S K_Aᵀ,     P_AL ← P_AL − K_A (H P)_L,     P_LL ← P_LL
```

and the landmark means are not changed. Because the Joseph form is the true error
covariance for any gain, the filter stays consistent. It is suboptimal: P_AA(Schmidt) ⪰
P_AA(EKF-SLAM). Both properties are unit-tested.

**Cost.** H is sparse (track rows touch the clone columns, each landmark row block touches
6 + 3 columns), so `P Hᵀ` and `S` are formed block by block. Track rows are QR-compressed
over the 6N clone columns before they are stacked with landmark rows.

### 10.7 First-estimates Jacobians

Stereo-inertial measurements do not depend on global position or on yaw about gravity. With
`ĝ` the gravity axis, these four directions of the error state are, per block,

```
N:   δp = [I₃ | ĝ×p],  δv = [0 | ĝ×v],  δθ = [0 | Rᵀĝ],  δb = 0      (clones the same)
     δp_f = [I₃ | ĝ×p_f]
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
- **Gyro bias and scale** columns of F use the initial `b_g` and `s_g` for the whole run (below).

The residual and `J_π` still use the current estimates. `H N = 0` does not depend on `J_π`,
which multiplies from the left.

**Gyro bias and scale.** At a constant rate `ω_meas` a bias error and a scale error cannot be told
apart. They cancel in `δθ̇` along

```
N_bs:   δb_g = diag((ω_meas − b_g) / (1 + s_g)) δs_g,   all other blocks 0
```

This direction depends on `b_g` and `s_g`, so updates move it and the filter can gain false
information on how the error splits between the two. Φ is the identity on bias and scale, so
`Φ N_bs = N_bs` needs the *same* linearisation point in every step. The last predicted value is not
enough: it equals the current estimate, because prediction does not change bias and scale. F
therefore uses the initial `b_g` and `s_g` in these two columns. The nominal state still uses the
current estimates. The price is a relative error in the columns of the size of the change in `s_g`,
and of `b_g` over the rate. When the rate changes, N_bs is observable and there is nothing to protect.

This keeps the math consistent but has no measurable effect. On TUM-VI rooms 1–3 with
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

### 10.8 Consistency on real data (TUM-VI)

On TUM-VI rooms 1–3 the errors are larger than the filter's covariance says. Median NEES
(a consistent filter has about 0.45 for yaw and 2.4 for position), mean over 6 start frames:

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

---

## 12. Numerical Safeguards

| Safeguard | Where | Why |
|-----------|-------|-----|
| `P = ½(P + Pᵀ)` | After every covariance update | Floating-point asymmetry accumulates over thousands of steps |
| Symmetrise after `P − K·HP` | Covariance update | Removes round-off asymmetry; PSD is checked in the unit tests |
| Cholesky on S (not LU) | Kalman gain solve | S is PD by construction; Cholesky is faster and more stable |
| Triangulation checks | Before linearisation | Rejects ill-conditioned or implausible feature positions |
| `dx.allFinite()` | State correction | Skip NaN correction rather than corrupt state |

---

*Source references: `src/imu_propagator.cpp`, `src/msckf_math.cpp`, `src/schmidt_msckf.cpp`, `include/ekf_vio/types.hpp`*
