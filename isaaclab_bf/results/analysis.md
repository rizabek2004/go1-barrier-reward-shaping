# Batch analysis

Training logs: `logs/rsl_rl/bf_go1`

## Convergence (M env steps until the smoothed training curve reaches the threshold; seeds in order)

Final vanilla return of the vanilla arm (last 50 iterations, mean over seeds): 25.93

| threshold | trotnrvanilla | trotnrbfpos | trotnrbfposvel |
|---|---|---|---|
| 90% of vanilla's final return | 38 / 39 / 38 | 38 / 38 / 38 | 36 / 38 / 37 |
| velocity error² ≤ 0.15 | 9 / 9 / 9 | 9 / 9 / 9 | 9 / 9 / 9 |
| pitch reward ≥ 0.75 | 17 / 16 / 18 | 16 / 16 / 17 | 15 / 16 / 16 |
| yaw-rate error² ≤ 0.15 | 14 / 13 / 14 | 13 / 13 / 13 | 14 / 13 / 13 |

## Posture and joint-limit margins (video run, nominal physics)

| run | walk 1 m/s: mean abs hip / thigh / calf (rad) | walk: base height (m) | crouch cmd 0.22 m: base height (m) | crouch cmd 0.22 m: calf margin to −2.818 (rad) | smallest margin of any joint (rad) | falls |
|---|---|---|---|---|---|---|
| trotnrbfpos_s1 | 0.08 / 1.15 / -1.89 | 0.282 | 0.268 | 0.54 | 0.05 (FR_calf_joint) | 0 |
| trotnrbfpos_s2 | 0.04 / 1.07 / -1.85 | 0.288 | 0.277 | 0.54 | 0.06 (FR_calf_joint) | 0 |
| trotnrbfpos_s3 | 0.09 / 1.21 / -1.87 | 0.277 | 0.270 | 0.53 | 0.10 (FR_calf_joint) | 0 |
| trotnrbfposvel_s1 | 0.12 / 1.23 / -1.88 | 0.271 | 0.263 | 0.49 | 0.09 (FR_calf_joint) | 0 |
| trotnrbfposvel_s2 | 0.10 / 1.14 / -1.85 | 0.284 | 0.272 | 0.62 | 0.06 (FR_calf_joint) | 0 |
| trotnrbfposvel_s3 | 0.11 / 1.20 / -1.89 | 0.276 | 0.267 | 0.50 | -0.00 (FR_calf_joint) | 0 |
| trotnrvanilla5k_s1 | 0.22 / 0.83 / -1.58 | 0.304 | 0.252 | 0.46 | 0.13 (FR_calf_joint) | 0 |
| trotnrvanilla_s1 | 0.24 / 0.88 / -1.66 | 0.280 | 0.278 | 0.60 | 0.14 (FR_calf_joint) | 0 |
| trotnrvanilla_s2 | 0.28 / 0.85 / -1.54 | 0.298 | 0.294 | 0.73 | 0.07 (RL_hip_joint) | 0 |
| trotnrvanilla_s3 | 0.17 / 0.89 / -1.59 | 0.313 | 0.300 | 0.61 | 0.07 (FR_calf_joint) | 0 |

## Gait during the 1 m/s walk (video run, t = 2-5 s; per foot, averaged over the 4 feet)

| run | feet in the air | max foot lift (cm) | liftoffs per s per foot | stance-foot speed (m/s) | all 4 feet on the ground |
|---|---|---|---|---|---|
| trotnrbfpos_s1 | 0.49 | 6.2 | 3.0 | 0.14 | 0.01 |
| trotnrbfpos_s2 | 0.50 | 6.5 | 3.0 | 0.13 | 0.00 |
| trotnrbfpos_s3 | 0.47 | 6.8 | 3.0 | 0.15 | 0.05 |
| trotnrbfposvel_s1 | 0.47 | 6.3 | 3.0 | 0.16 | 0.02 |
| trotnrbfposvel_s2 | 0.48 | 6.2 | 3.0 | 0.17 | 0.01 |
| trotnrbfposvel_s3 | 0.45 | 5.9 | 3.0 | 0.17 | 0.07 |
| trotnrvanilla5k_s1 | 0.47 | 8.1 | 3.0 | 0.10 | 0.01 |
| trotnrvanilla_s1 | 0.42 | 8.2 | 3.0 | 0.15 | 0.07 |
| trotnrvanilla_s2 | 0.47 | 8.1 | 3.0 | 0.12 | 0.02 |
| trotnrvanilla_s3 | 0.44 | 7.8 | 3.0 | 0.12 | 0.03 |

## h_dot sampling surplus (diag_hdot.py: one 20 s episode, 512 envs, nominal physics, training commands)

Per episode: the reward's h_dot part sum_k h'(q_k) q_dot_k dt, the change of h it would equal if the samples represented the motion, and the difference (surplus). Surplus = velocity sampling h'(q_k) (q_dot_k dt − Δq_k) + curvature (h'(q_k) Δq_k − Δh_k, = −A Δq_k² ≤ 0 for h_quad). Last column: the same sum over every physics step (200 Hz; h' at the step's midpoint × the step's end velocity, which is how PhysX advances q), i.e. the part of the surplus that is not the 50 Hz sampling (impacts, limit contacts; for h_exp also its steepness near the limits).

### Scored with h_exp (the barrier trotnrbfpos and trotnrbfposvel trains on)

| run | sum h_dot dt | h_T − h_1 | surplus | velocity sampling / curvature | surplus: hip / thigh / calf | surplus from samples < 0.2 rad from a limit | surplus, 200 Hz sum |
|---|---|---|---|---|---|---|---|
| trotnrvanilla_s1 | -0.36 | 0.01 | -0.36 | 0.65 / -1.01 | -0.11 / -0.00 / -0.26 | -0.01 | 0.14 |
| trotnrvanilla_s2 | -0.91 | -0.01 | -0.90 | 2.38 / -3.28 | -0.21 / -0.00 / -0.69 | 0.24 | 0.22 |
| trotnrvanilla_s3 | -0.65 | 0.00 | -0.66 | 0.61 / -1.27 | -0.04 / -0.00 / -0.62 | -0.15 | 0.16 |
| trotnrbfpos_s1 | -0.10 | 0.01 | -0.11 | 0.24 / -0.35 | -0.00 / -0.00 / -0.10 | -0.04 | 0.06 |
| trotnrbfpos_s2 | -0.07 | 0.01 | -0.07 | 0.24 / -0.31 | -0.00 / -0.00 / -0.07 | -0.02 | 0.05 |
| trotnrbfpos_s3 | -0.10 | 0.01 | -0.11 | 0.20 / -0.31 | -0.01 / -0.00 / -0.10 | -0.02 | 0.04 |
| trotnrbfposvel_s1 | -0.07 | 0.01 | -0.08 | 0.25 / -0.33 | -0.01 / -0.00 / -0.07 | -0.03 | 0.06 |
| trotnrbfposvel_s2 | -0.07 | 0.01 | -0.08 | 0.20 / -0.28 | -0.01 / -0.00 / -0.07 | -0.05 | 0.05 |
| trotnrbfposvel_s3 | -0.07 | 0.01 | -0.08 | 0.22 / -0.30 | -0.01 / -0.00 / -0.06 | -0.02 | 0.04 |

### Scored with h_quad (no arm trains on it; for comparison)

| run | sum h_dot dt | h_T − h_1 | surplus | velocity sampling / curvature | surplus: hip / thigh / calf | surplus from samples < 0.2 rad from a limit | surplus, 200 Hz sum |
|---|---|---|---|---|---|---|---|
| trotnrvanilla_s1 | -1.26 | 0.06 | -1.32 | 8.88 / -10.20 | -0.53 / 1.42 / -2.22 | 0.09 | 1.47 |
| trotnrvanilla_s2 | 0.08 | 0.01 | 0.07 | 8.97 / -8.91 | -0.37 / 1.90 / -1.47 | 0.66 | 1.53 |
| trotnrvanilla_s3 | -1.92 | 0.12 | -2.03 | 7.26 / -9.29 | -0.37 / 1.19 / -2.86 | 0.08 | 1.34 |
| trotnrbfpos_s1 | 0.32 | 0.39 | -0.07 | 5.47 / -5.54 | -0.20 / 1.24 / -1.11 | 0.02 | 0.53 |
| trotnrbfpos_s2 | 0.56 | 0.35 | 0.21 | 5.94 / -5.72 | -0.17 / 1.41 / -1.03 | 0.02 | 0.75 |
| trotnrbfpos_s3 | -0.05 | 0.40 | -0.45 | 5.79 / -6.24 | -0.33 / 0.86 / -0.99 | 0.03 | 0.56 |
| trotnrbfposvel_s1 | 0.45 | 0.47 | -0.02 | 5.56 / -5.58 | -0.27 / 1.18 / -0.93 | 0.03 | 0.64 |
| trotnrbfposvel_s2 | 0.27 | 0.38 | -0.11 | 5.52 / -5.63 | -0.23 / 0.87 / -0.75 | 0.01 | 0.55 |
| trotnrbfposvel_s3 | 0.24 | 0.40 | -0.16 | 5.46 / -5.61 | -0.31 / 0.95 / -0.80 | 0.02 | 0.59 |

### Time near the joint limits (same episodes)

| run | control steps with any joint < 0.2 rad from a limit | physics steps within 0.01 rad of a limit: hip / thigh / calf |
|---|---|---|
| trotnrvanilla_s1 | 0.026 | 0.0000 / 0.0000 / 0.0002 |
| trotnrvanilla_s2 | 0.138 | 0.0001 / 0.0000 / 0.0006 |
| trotnrvanilla_s3 | 0.043 | 0.0000 / 0.0000 / 0.0002 |
| trotnrbfpos_s1 | 0.005 | 0.0000 / 0.0000 / 0.0001 |
| trotnrbfpos_s2 | 0.005 | 0.0000 / 0.0000 / 0.0001 |
| trotnrbfpos_s3 | 0.006 | 0.0000 / 0.0000 / 0.0001 |
| trotnrbfposvel_s1 | 0.005 | 0.0000 / 0.0000 / 0.0001 |
| trotnrbfposvel_s2 | 0.005 | 0.0000 / 0.0000 / 0.0001 |
| trotnrbfposvel_s3 | 0.005 | 0.0000 / 0.0000 / 0.0001 |

## Energy by joint type (diag_power.py: one 20 s episode, 512 envs, nominal physics, training commands)

Energy = sum |tau q_dot| dt at the physics rate (the eq. 13 metric), per episode, summed over the 4 joints of a type; |tau|, |q_dot| and q are time means per joint; 'at limit' = physics steps within 0.01 rad of a limit, where the joint-limit constraint and not the motor carries load.

| run | energy (J): total | hip / thigh / calf | mean abs tau (N m): hip / thigh / calf | mean abs q_dot (rad/s): hip / thigh / calf | mean q: abs hip / thigh / calf (rad) | at limit: calf |
|---|---|---|---|---|---|---|
| trotnrvanilla_s1 | 3826 | 768 / 1132 / 1925 | 5.3 / 3.6 / 6.7 | 1.8 / 3.2 / 4.0 | 0.25 / 0.87 / -1.70 | 0.000 |
| trotnrvanilla_s2 | 4230 | 1303 / 1028 / 1899 | 6.0 / 3.8 / 6.3 | 2.1 / 2.9 / 3.8 | 0.26 / 0.87 / -1.60 | 0.001 |
| trotnrvanilla_s3 | 3698 | 793 / 1163 / 1742 | 5.0 / 3.9 / 6.3 | 1.9 / 3.1 / 3.9 | 0.19 / 0.96 / -1.69 | 0.000 |
| trotnrbfpos_s1 | 2099 | 222 / 705 / 1172 | 2.0 / 3.0 / 6.0 | 1.4 / 3.0 / 2.8 | 0.08 / 1.14 / -1.92 | 0.000 |
| trotnrbfpos_s2 | 2346 | 297 / 859 / 1190 | 2.5 / 3.2 / 6.1 | 1.4 / 3.0 / 2.9 | 0.06 / 1.09 / -1.88 | 0.000 |
| trotnrbfpos_s3 | 2530 | 358 / 1060 / 1112 | 2.4 / 3.9 / 5.8 | 1.5 / 3.3 / 2.7 | 0.11 / 1.17 / -1.86 | 0.000 |
| trotnrbfposvel_s1 | 2105 | 241 / 804 / 1060 | 2.1 / 3.2 / 5.7 | 1.4 / 3.2 / 2.6 | 0.10 / 1.20 / -1.90 | 0.000 |
| trotnrbfposvel_s2 | 2162 | 268 / 891 / 1003 | 2.4 / 3.5 / 5.5 | 1.4 / 3.2 / 2.5 | 0.09 / 1.16 / -1.87 | 0.000 |
| trotnrbfposvel_s3 | 2051 | 225 / 841 / 986 | 1.9 / 3.4 / 5.7 | 1.3 / 3.2 / 2.5 | 0.12 / 1.22 / -1.90 | 0.000 |

## 25 Hz chatter (the Nyquist frequency of the 50 Hz control)

Actions: video run (nominal physics, fixed command script), whole 20 s. Joint motion: diag_hdot.py's 200 Hz trace of env 0 (one 20 s episode, training commands). Values per joint type: hip / thigh / calf.

| run | action variance at 20–25 Hz | consecutive Δa reversing sign | mean abs Δa | q_dot power at 20–30 Hz (200 Hz trace) |
|---|---|---|---|---|
| trotnrvanilla_s1 | 0.07 / 0.12 / 0.09 | 0.62 / 0.56 / 0.47 | 1.01 / 1.19 / 1.73 | 0.10 / 0.07 / 0.15 |
| trotnrvanilla_s2 | 0.28 / 0.19 / 0.09 | 0.70 / 0.60 / 0.54 | 1.72 / 1.16 / 1.63 | 0.21 / 0.10 / 0.18 |
| trotnrvanilla_s3 | 0.26 / 0.20 / 0.07 | 0.68 / 0.57 / 0.47 | 1.18 / 1.28 / 1.52 | 0.31 / 0.16 / 0.14 |
| trotnrbfpos_s1 | 0.11 / 0.09 / 0.04 | 0.57 / 0.53 / 0.37 | 0.39 / 0.87 / 1.24 | 0.03 / 0.03 / 0.06 |
| trotnrbfpos_s2 | 0.20 / 0.15 / 0.04 | 0.60 / 0.59 / 0.39 | 0.58 / 1.05 / 1.24 | 0.14 / 0.05 / 0.06 |
| trotnrbfpos_s3 | 0.31 / 0.18 / 0.06 | 0.66 / 0.57 / 0.45 | 0.66 / 1.26 / 1.26 | 0.26 / 0.05 / 0.10 |
| trotnrbfposvel_s1 | 0.12 / 0.08 / 0.05 | 0.61 / 0.51 / 0.40 | 0.48 / 0.92 / 1.11 | 0.10 / 0.03 / 0.05 |
| trotnrbfposvel_s2 | 0.13 / 0.15 / 0.02 | 0.60 / 0.57 / 0.38 | 0.49 / 1.16 / 1.02 | 0.08 / 0.04 / 0.07 |
| trotnrbfposvel_s3 | 0.13 / 0.11 / 0.05 | 0.60 / 0.52 / 0.35 | 0.46 / 0.97 / 1.11 | 0.07 / 0.02 / 0.05 |
| trotnrvanilla5k_s1 | 0.09 / 0.15 / 0.13 | 0.68 / 0.60 / 0.52 | 1.33 / 1.32 / 2.18 | – |
