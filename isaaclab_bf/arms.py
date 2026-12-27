"""Arms of the current batch and how the figures draw them. No dependencies, so the isaaclab and the mjrender
environments can both import it.

Batch 10 (BF_BATCH=10, results in results_sim_to_real/): batch 9 + walk-these-ways' domain randomization for
sim-to-real (run names trotdr*, tasks BF-Go1-TrotDR-*).
Batch 9 (default; the final configuration, approved by the user 2026-10-17): batch 8 without the Raibert foot-placement
term (run names trotnr*, tasks BF-Go1-TrotNR-*).
Batch 8: batch 6 + walk-these-ways' gait clock (fixed trot) and gait terms, without its smoothness regularizers.
Batch 7: batch 6 + feet_slide and feet_air_time in every arm, against batch 6's sliding, vibrating gait (the policies hopped).
Batch 6: the paper's three components with walk-these-ways' multiplicative reward rule; vanilla, + barrier on the joint
angles, + barriers on the joint angles and angular velocities (finite-difference h_dot, tuned delta).
Batch 5: the reward of the authors' ANYmal code on Isaac Lab's Go1 flat task (ANYMAL_BF_TO_ISAACLAB_GO1.md), without and
with its barrier. Batch 4: no domain randomization, exp and quad barriers with the analytic h_dot.
BF_BATCH selects the batch (default below); archived batches keep their logs and results in
logs/rsl_rl/bf_go1_batch<N>_* and results_batch<N>_*.

Per arm: task (BF-Go1-<task>-v0), the barrier form its motion is scored with in diag_hdot.py / plot_hdot_alias.py
(a vanilla arm is scored with the form of the batch's barrier arms) and whether it trains with a barrier.
"""

import os

BATCH = int(os.environ.get("BF_BATCH", "9"))
CONDITIONS = {}

if BATCH == 4:
    ARMS = {
        "vanilla": {"label": "Vanilla Policy", "title": "Vanilla reward", "color": "#2a78d6", "ls": "--",
                    "task": "NoDR-Vanilla", "form": "quad", "barrier": False},
        "bfexp": {"label": "BF-reward Policy (exp)", "title": "Vanilla + exp barrier (eq. 8)", "color": "#eb6834", "ls": "-",
                  "task": "NoDR-BfExp", "form": "exp", "barrier": True},
        "bfquad": {"label": "BF-reward Policy (quad)", "title": "Vanilla + quad barrier (eq. 7)", "color": "#2f9e5a",
                   "ls": "-.", "task": "NoDR-BfQuad", "form": "quad", "barrier": True},
    }
    TRACE_ARM = "bfquad"  # plot_hdot_alias.py: the 200 Hz trace panels show this arm
    HDOT_RETURN_PER_SUM = 1.0  # the reward's h_dot return per unit of sum_k h'(q_k) q_dot_k dt (weight 1 x dt)
    FIG8 = [
        ("pitch_reward", "Go1 - Angle Tracking Performance", "Reward"),
        ("vel_err_sq", "Go1 - Velocity Tracking Error", "Error^2"),
        ("height_err_sq", "Go1 - Jump Height Error", "Error^2"),
        ("energy", "Go1 - Energy Consumption", "Energy (J)"),
        ("smoothness", "Go1 - Action Smoothness", "Neg. Change In Action"),
        ("max_action", "Go1 - Maximum Action", "Action Value"),
    ]
    SUPP = [
        ("vanilla_return", "Vanilla-reward return (all arms)", "Return"),
        ("barrier_return", "Barrier-term return", "Return"),
        ("near_limit_frac", "Steps with a joint within 0.2 rad of a limit", "Fraction"),
        ("episode_length_s", "Episode length", "s"),
        ("power", "Mean mechanical power (energy / episode length)", "W"),
        ("yaw_err_sq", "Yaw-rate tracking error", "Error^2"),
        ("barrier_h_return", "Barrier return: gamma*h part", "Return"),
        ("barrier_hdot_return", "Barrier return: h_dot part (analytic)", "Return"),
        ("hdot_alias", "sum h_dot dt - (h_T - h_1)  (0 = exact derivative)", "Return"),
    ]
    CONDITIONS = {"off": "Nominal physics (the training conditions of batch 4)", "on": "Training domain randomization",
                  "on_lag4": "Training DR + random 0-20 ms actuation lag (not seen in training)"}
elif BATCH in (6, 7, 8, 9, 10):
    pre, task = {6: ("wtw", "Wtw"), 7: ("gait", "Gait"), 8: ("trot", "Trot"), 9: ("trotnr", "TrotNR"), 10: ("trotdr", "TrotDR")}[BATCH]
    ARMS = {
        f"{pre}vanilla": {"label": "Vanilla Policy", "title": "Vanilla reward (multiplicative)", "color": "#2a78d6",
                          "ls": "--", "task": f"{task}-Vanilla", "form": "exp", "barrier": False},
        f"{pre}bfpos": {"label": "BF-reward Policy (angles)", "title": "+ barrier on joint angles", "color": "#eb6834",
                        "ls": "-", "task": f"{task}-BfPos", "form": "exp", "barrier": True},
        f"{pre}bfposvel": {"label": "BF-reward Policy (angles + velocities)", "title": "+ barriers on joint angles and velocities",
                           "color": "#2f9e5a", "ls": "-.", "task": f"{task}-BfPosVel", "form": "exp", "barrier": True},
    }
    TRACE_ARM = f"{pre}bfpos"
    HDOT_RETURN_PER_SUM = 1.0
    FIG8 = [
        ("pitch_reward", "Go1 - Angle Tracking Performance", "Reward"),
        ("vel_err_sq", "Go1 - Velocity Tracking Error", "Error^2"),
        ("height_err_sq", "Go1 - Jump Height Error", "Error^2"),
        ("energy", "Go1 - Energy Consumption", "Energy (J)"),
        ("smoothness", "Go1 - Action Smoothness", "Neg. Change In Action"),
        ("max_action", "Go1 - Maximum Action", "Action Value"),
    ]
    SUPP = [
        ("vanilla_return", "Vanilla-reward return (all arms)", "Return"),
        ("barrier_return", "Barrier effect on the return (total - vanilla)", "Return"),
        ("barrier_neg_frac", "Steps with a barrier term in r_neg", "Fraction"),
        ("neg_factor", "Mean exp(r_neg / sigma)", "-"),
        ("barrier_pos_h_return", "Angle barrier: h part", "Return"),
        ("barrier_pos_hdot_return", "Angle barrier: h_dot part (finite difference)", "Return"),
        ("barrier_vel_h_return", "Velocity barrier: h part", "Return"),
        ("barrier_vel_hdot_return", "Velocity barrier: h_dot part (finite difference)", "Return"),
        ("near_limit_frac", "Steps with a joint within 0.2 rad of a limit", "Fraction"),
        ("yaw_err_sq", "Yaw-rate tracking error", "Error^2"),
        ("power", "Mean mechanical power (energy / episode length)", "W"),
        ("episode_length_s", "Episode length", "s"),
    ]
    if BATCH >= 7:
        SUPP += [
            ("stance_foot_speed", "Speed of the feet in contact (sliding)", "m/s"),
            ("step_air_time", "Air time per step", "s"),
            ("foot_air_frac", "Fraction of feet in the air", "Fraction"),
        ]
    if BATCH >= 8:
        SUPP += [("gait_match", "Feet whose contact matches the trot clock", "Fraction")]
    CONDITIONS = {"off": f"Nominal physics (the training conditions of batch {BATCH}: no domain randomization)"}
    if BATCH == 10:
        CONDITIONS = {"off": "Nominal physics (no randomization, no observation noise; the fixed 30 ms lag kept)",
                      "on": "Training conditions (walk-these-ways domain randomization, 30 ms lag, observation noise)"}
else:
    ARMS = {
        "anymalvanilla": {"label": "Vanilla Policy", "title": "ANYmal-code reward, no barrier", "color": "#2a78d6",
                          "ls": "--", "task": "AnymalVanilla", "form": "exp", "barrier": False},
        "anymalbf": {"label": "BF-reward Policy", "title": "ANYmal-code reward + its barrier", "color": "#eb6834",
                     "ls": "-", "task": "AnymalBf", "form": "exp", "barrier": True},
    }
    TRACE_ARM = "anymalbf"
    # the reward pays 0.05 h'(q) q_dot per step (weight 50 x dt 0.02 x velocity scale 0.05) = 2.5 x h'(q) q_dot dt
    HDOT_RETURN_PER_SUM = 2.5
    FIG8 = [
        ("vanilla_return", "Go1 - Vanilla-Reward Return", "Return"),
        ("vel_err_sq", "Go1 - Velocity Tracking Error", "Error^2"),
        ("yaw_err_sq", "Go1 - Yaw-Rate Tracking Error", "Error^2"),
        ("energy", "Go1 - Energy Consumption", "Energy (J)"),
        ("smoothness", "Go1 - Action Smoothness", "Neg. Change In Action"),
        ("max_action", "Go1 - Maximum Action", "Action Value"),
    ]
    SUPP = [
        ("barrier_return", "Barrier-term return", "Return"),
        ("barrier_h_return", "Barrier return: h part", "Return"),
        ("barrier_hdot_return", "Barrier return: 0.05 h' q_dot part", "Return"),
        ("hdot_alias", "h_dot part minus what an exact h_dot adds up to (0 = exact)", "Return"),
        ("near_limit_frac", "Steps with a joint within 0.2 rad of a limit", "Fraction"),
        ("episode_length_s", "Episode length", "s"),
        ("power", "Mean mechanical power (energy / episode length)", "W"),
        ("ret_dof_torques_l2", "Torque-penalty return", "Return"),
        ("tilt_sq", "Body tilt ||g_xy||^2 (0 = level)", "-"),
        ("base_height", "Base height", "m"),
        ("ret_track_lin_vel_xy_exp", "Velocity-tracking return", "Return"),
        ("ret_track_ang_vel_z_exp", "Yaw-rate-tracking return", "Return"),
    ]
    CONDITIONS = {"off": "Nominal physics (no added trunk mass; Isaac Lab's fixed friction 0.8 / 0.6; training observation noise)",
                  "on": "Training randomization (trunk mass +U(-1, 3) kg, observation noise)"}

REF = next(iter(ARMS))  # the vanilla arm: ratios and thresholds are relative to it
EVAL_TAG = "dr-off"  # make_video.py / plot_fig10.py pick the seed with the best vanilla return in this evaluation
RUN_RE = r"(" + "|".join(ARMS) + r")_s(\d+)"
