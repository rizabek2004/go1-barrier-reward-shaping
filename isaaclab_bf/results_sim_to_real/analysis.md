# Batch analysis

Training logs: `logs/rsl_rl/bf_go1`

## Convergence (M env steps until the smoothed training curve reaches the threshold; seeds in order)

Final vanilla return of the vanilla arm (last 50 iterations, mean over seeds): 19.93

| threshold | trotdrvanilla | trotdrbfpos | trotdrbfposvel |
|---|---|---|---|
| 90% of vanilla's final return | 76 | 68 | 56 |
| velocity error² ≤ 0.15 | 16 | 16 | 15 |
| pitch reward ≥ 0.75 | 64 | 58 | 56 |
| yaw-rate error² ≤ 0.15 | 48 | 39 | 33 |

## Posture and joint-limit margins (video run, nominal physics)

| run | walk 1 m/s: mean abs hip / thigh / calf (rad) | walk: base height (m) | crouch cmd 0.22 m: base height (m) | crouch cmd 0.22 m: calf margin to −2.818 (rad) | smallest margin of any joint (rad) | falls |
|---|---|---|---|---|---|---|
| trotdrbfpos_s1 | 0.05 / 1.16 / -1.80 | 0.289 | 0.288 | 0.66 | 0.27 (RL_calf_joint) | 0 |
| trotdrbfposvel_s1 | 0.06 / 1.13 / -1.82 | 0.290 | 0.288 | 0.66 | 0.33 (FR_calf_joint) | 0 |
| trotdrvanilla_s1 | 0.10 / 1.04 / -1.85 | 0.286 | 0.286 | 0.48 | 0.24 (FR_calf_joint) | 0 |

## Gait during the 1 m/s walk (video run, t = 2-5 s; per foot, averaged over the 4 feet)

| run | feet in the air | max foot lift (cm) | liftoffs per s per foot | stance-foot speed (m/s) | all 4 feet on the ground |
|---|---|---|---|---|---|
| trotdrbfpos_s1 | 0.44 | 6.8 | 3.0 | 0.21 | 0.11 |
| trotdrbfposvel_s1 | 0.45 | 6.6 | 3.0 | 0.21 | 0.07 |
| trotdrvanilla_s1 | 0.46 | 7.9 | 3.0 | 0.15 | 0.08 |

## h_dot sampling surplus (diag_hdot.py: one 20 s episode, 512 envs, nominal physics, training commands)

Per episode: the reward's h_dot part sum_k h'(q_k) q_dot_k dt, the change of h it would equal if the samples represented the motion, and the difference (surplus). Surplus = velocity sampling h'(q_k) (q_dot_k dt − Δq_k) + curvature (h'(q_k) Δq_k − Δh_k, = −A Δq_k² ≤ 0 for h_quad). Last column: the same sum over every physics step (200 Hz; h' at the step's midpoint × the step's end velocity, which is how PhysX advances q), i.e. the part of the surplus that is not the 50 Hz sampling (impacts, limit contacts; for h_exp also its steepness near the limits).

### Scored with h_exp (the barrier trotdrbfpos and trotdrbfposvel trains on)

| run | sum h_dot dt | h_T − h_1 | surplus | velocity sampling / curvature | surplus: hip / thigh / calf | surplus from samples < 0.2 rad from a limit | surplus, 200 Hz sum |
|---|---|---|---|---|---|---|---|
| trotdrvanilla_s1 | 0.16 | 0.00 | 0.16 | 0.57 / -0.42 | 0.00 / 0.00 / 0.16 | 0.03 | 0.02 |
| trotdrbfpos_s1 | 0.02 | 0.00 | 0.02 | 0.24 / -0.22 | -0.00 / 0.00 / 0.02 | -0.02 | 0.02 |
| trotdrbfposvel_s1 | -0.01 | 0.00 | -0.01 | 0.16 / -0.18 | -0.00 / 0.00 / -0.01 | -0.03 | 0.02 |

### Scored with h_quad (no arm trains on it; for comparison)

| run | sum h_dot dt | h_T − h_1 | surplus | velocity sampling / curvature | surplus: hip / thigh / calf | surplus from samples < 0.2 rad from a limit | surplus, 200 Hz sum |
|---|---|---|---|---|---|---|---|
| trotdrvanilla_s1 | 2.50 | 0.16 | 2.33 | 9.52 / -7.19 | -0.04 / 0.60 / 1.76 | 0.06 | 0.65 |
| trotdrbfpos_s1 | 1.27 | 0.32 | 0.95 | 6.82 / -5.86 | 0.02 / 0.15 / 0.79 | 0.02 | 0.75 |
| trotdrbfposvel_s1 | 1.10 | 0.30 | 0.80 | 6.39 / -5.59 | -0.03 / 0.30 / 0.54 | 0.01 | 0.72 |

### Time near the joint limits (same episodes)

| run | control steps with any joint < 0.2 rad from a limit | physics steps within 0.01 rad of a limit: hip / thigh / calf |
|---|---|---|
| trotdrvanilla_s1 | 0.005 | 0.0000 / 0.0000 / 0.0000 |
| trotdrbfpos_s1 | 0.002 | 0.0000 / 0.0000 / 0.0000 |
| trotdrbfposvel_s1 | 0.001 | 0.0000 / 0.0000 / 0.0000 |

## Energy by joint type (diag_power.py: one 20 s episode, 512 envs, nominal physics, training commands)

Energy = sum |tau q_dot| dt at the physics rate (the eq. 13 metric), per episode, summed over the 4 joints of a type; |tau|, |q_dot| and q are time means per joint; 'at limit' = physics steps within 0.01 rad of a limit, where the joint-limit constraint and not the motor carries load.

| run | energy (J): total | hip / thigh / calf | mean abs tau (N m): hip / thigh / calf | mean abs q_dot (rad/s): hip / thigh / calf | mean q: abs hip / thigh / calf (rad) | at limit: calf |
|---|---|---|---|---|---|---|
| trotdrvanilla_s1 | 1788 | 321 / 496 / 971 | 2.7 / 2.2 / 5.7 | 1.6 / 2.9 / 3.5 | 0.09 / 1.01 / -1.84 | 0.000 |
| trotdrbfpos_s1 | 1445 | 193 / 522 / 731 | 1.8 / 2.2 / 5.3 | 1.4 / 3.2 / 2.8 | 0.06 / 1.14 / -1.86 | 0.000 |
| trotdrbfposvel_s1 | 1418 | 211 / 507 / 700 | 2.0 / 2.1 / 5.4 | 1.4 / 3.1 / 2.6 | 0.06 / 1.12 / -1.86 | 0.000 |

## 25 Hz chatter (the Nyquist frequency of the 50 Hz control)

Actions: video run (nominal physics, fixed command script), whole 20 s. Joint motion: diag_hdot.py's 200 Hz trace of env 0 (one 20 s episode, training commands). Values per joint type: hip / thigh / calf.

| run | action variance at 20–25 Hz | consecutive Δa reversing sign | mean abs Δa | q_dot power at 20–30 Hz (200 Hz trace) |
|---|---|---|---|---|
| trotdrvanilla_s1 | 0.06 / 0.03 / 0.01 | 0.55 / 0.50 / 0.33 | 0.40 / 0.52 / 0.87 | 0.04 / 0.03 / 0.04 |
| trotdrbfpos_s1 | 0.03 / 0.02 / 0.01 | 0.53 / 0.43 / 0.31 | 0.30 / 0.49 / 0.72 | 0.03 / 0.01 / 0.04 |
| trotdrbfposvel_s1 | 0.03 / 0.02 / 0.01 | 0.54 / 0.43 / 0.27 | 0.32 / 0.50 / 0.70 | 0.03 / 0.01 / 0.03 |
