# Final-policy evaluation (mean ± std over seeds, or the value for a single seed; 1024 envs, one 20 s episode each)

## Nominal physics (no randomization, no observation noise; the fixed 30 ms lag kept)

| metric | Vanilla Policy | BF-reward Policy (angles) | BF-reward Policy (angles + velocities) | BF-reward Policy (angles) / Vanilla Policy | BF-reward Policy (angles + velocities) / Vanilla Policy |
|---|---|---|---|---|---|
| vanilla_return | 25.29 | 24.93 | 25.21 | 0.986 | 0.997 |
| barrier_return | 0 | 3.63 | 3.966 |  |  |
| barrier_h_return |  | 4.636 | 5.106 |  |  |
| barrier_hdot_return |  | -0.5394 | -0.6245 |  |  |
| hdot_alias |  | -0.5559 | -0.6404 |  |  |
| episode_length_s | 20 | 20 | 20 | 1.000 | 1.000 |
| energy | 1782 | 1444 | 1412 | 0.810 | 0.792 |
| power | 89.12 | 72.22 | 70.61 | 0.810 | 0.792 |
| smoothness | -2.686 | -2.304 | -2.285 | 0.858 | 0.851 |
| max_action | 6.886 | 7.022 | 6.367 | 1.020 | 0.925 |
| vel_err_sq | 0.01389 | 0.01475 | 0.01465 | 1.062 | 1.055 |
| yaw_err_sq | 0.01 | 0.008754 | 0.008363 | 0.875 | 0.836 |
| pitch_reward | 0.9639 | 0.9528 | 0.926 | 0.989 | 0.961 |
| pitch_err_sq | 0.001555 | 0.001799 | 0.002475 | 1.157 | 1.592 |
| height_err_sq | 0.001082 | 0.0011 | 0.001104 | 1.017 | 1.021 |
| near_limit_frac | 0.004863 | 0.001798 | 0.001178 | 0.370 | 0.242 |
| tilt_sq | 0.04089 | 0.03819 | 0.0392 | 0.934 | 0.959 |
| base_height | 0.2886 | 0.2877 | 0.2873 | 0.997 | 0.996 |
| ret_track_lin_vel_xy_exp | 19.43 | 19.39 | 19.38 | 0.998 | 0.998 |
| ret_track_ang_vel_z_exp | 9.74 | 9.785 | 9.797 | 1.005 | 1.006 |
| raw_max_action | 6.889 | 7.033 | 6.367 | 1.021 | 0.924 |
| raw_smoothness | -2.686 | -2.304 | -2.285 | 0.858 | 0.851 |
| stance_foot_speed | 0.09041 | 0.0922 | 0.08452 | 1.020 | 0.935 |
| foot_air_frac | 0.5614 | 0.5594 | 0.5669 | 0.996 | 1.010 |
| step_air_time | 0.2039 | 0.2028 | 0.205 | 0.994 | 1.005 |
| touchdown_rate | 10.32 | 9.977 | 9.454 | 0.967 | 0.916 |

## Training conditions (walk-these-ways domain randomization, 30 ms lag, observation noise)

| metric | Vanilla Policy | BF-reward Policy (angles) | BF-reward Policy (angles + velocities) | BF-reward Policy (angles) / Vanilla Policy | BF-reward Policy (angles + velocities) / Vanilla Policy |
|---|---|---|---|---|---|
| vanilla_return | 23.45 | 23.11 | 23.41 | 0.985 | 0.998 |
| barrier_return | 0 | 3.516 | 3.851 |  |  |
| barrier_h_return |  | 4.631 | 5.102 |  |  |
| barrier_hdot_return |  | -0.5571 | -0.646 |  |  |
| hdot_alias |  | -0.5737 | -0.6621 |  |  |
| episode_length_s | 19.99 | 19.99 | 19.99 | 1.000 | 1.000 |
| energy | 2019 | 1666 | 1601 | 0.825 | 0.793 |
| power | 101 | 83.32 | 80.11 | 0.825 | 0.793 |
| smoothness | -3.172 | -2.772 | -2.688 | 0.874 | 0.848 |
| max_action | 7.623 | 7.511 | 6.687 | 0.985 | 0.877 |
| vel_err_sq | 0.02853 | 0.03046 | 0.03019 | 1.068 | 1.058 |
| yaw_err_sq | 0.02086 | 0.01863 | 0.01845 | 0.893 | 0.885 |
| pitch_reward | 0.9186 | 0.9125 | 0.9002 | 0.993 | 0.980 |
| pitch_err_sq | 0.002799 | 0.002924 | 0.003308 | 1.044 | 1.182 |
| height_err_sq | 0.001245 | 0.001218 | 0.001238 | 0.979 | 0.995 |
| near_limit_frac | 0.008711 | 0.002593 | 0.001779 | 0.298 | 0.204 |
| tilt_sq | 0.04047 | 0.03742 | 0.03804 | 0.924 | 0.940 |
| base_height | 0.2798 | 0.2804 | 0.2795 | 1.002 | 0.999 |
| ret_track_lin_vel_xy_exp | 18.43 | 18.32 | 18.33 | 0.994 | 0.994 |
| ret_track_ang_vel_z_exp | 9.38 | 9.452 | 9.454 | 1.008 | 1.008 |
| raw_max_action | 7.65 | 7.525 | 6.693 | 0.984 | 0.875 |
| raw_smoothness | -3.172 | -2.772 | -2.688 | 0.874 | 0.848 |
| stance_foot_speed | 0.1156 | 0.1154 | 0.1111 | 0.998 | 0.961 |
| foot_air_frac | 0.5407 | 0.5399 | 0.5427 | 0.999 | 1.004 |
| step_air_time | 0.1958 | 0.1957 | 0.1973 | 0.999 | 1.008 |
| touchdown_rate | 9.803 | 9.706 | 9.98 | 0.990 | 1.018 |

## Command sweep, no lag (nominal physics, achieved velocity averaged over t ∈ [2, 6] s, 16 envs × seeds)

| command (vx, vy, wz) | Vanilla Policy achieved | BF-reward Policy (angles) achieved | BF-reward Policy (angles + velocities) achieved |
|---|---|---|---|
| +1.0, +0.0, +0.0 | +1.00, -0.01, +0.03 | +0.99, -0.00, +0.01 | +0.99, -0.03, -0.02 |
| +0.5, +0.0, +0.0 | +0.49, +0.00, +0.02 | +0.51, +0.01, +0.01 | +0.51, -0.01, +0.01 |
| +0.0, +0.0, +0.0 | +0.00, +0.02, +0.00 | +0.03, +0.00, +0.00 | +0.03, -0.00, -0.00 |
| -0.5, +0.0, +0.0 | -0.50, +0.01, -0.03 | -0.46, +0.00, -0.00 | -0.47, +0.00, -0.00 |
| -1.0, +0.0, +0.0 | -0.99, -0.01, -0.02 | -0.96, +0.01, -0.00 | -0.98, -0.01, +0.02 |
| +0.0, +0.5, +0.0 | +0.02, +0.51, -0.02 | +0.03, +0.48, +0.01 | +0.03, +0.47, -0.00 |
| +0.0, -0.5, +0.0 | +0.01, -0.48, -0.00 | +0.02, -0.47, +0.02 | +0.02, -0.49, +0.01 |
| +0.0, +0.0, +1.0 | -0.00, +0.03, +0.98 | +0.02, +0.01, +0.98 | +0.03, +0.01, +0.95 |
| +0.0, +0.0, -1.0 | -0.01, +0.01, -1.00 | +0.03, +0.00, -0.96 | +0.05, -0.02, -0.95 |
