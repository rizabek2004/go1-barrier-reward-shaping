"""Go1 flat-ground task with velocity + body-pitch + base-height commands and walk-these-ways domain randomization.

Two arms that differ only in the reward:
- vanilla: the paper's three components (sec. VI-B): velocity tracking, angle (pitch) tracking, height ("jump") tracking
- barrier: the same + r_BF_exp on all 12 joint angles (paper eqs. 5, 6, 8; A, B from the authors' code)

The "-Reg" configs (batch 2, archived) also keep the six regularizers of Isaac Lab's Go1 velocity reward.
The "NoDR" configs (batch 4) have no domain randomization at all and three arms: vanilla, + r_BF_exp (eq. 8) and
+ r_BF_quad (eq. 7), both with the analytic h_dot = h'(q) q_dot of eq. 9 instead of a finite difference.
The "Anymal" configs (batch 5) are ANYMAL_BF_TO_ISAACLAB_GO1.md step 4: the reward of the authors' ANYmal code
(velocity tracking + torque penalty, + its barrier) on Isaac Lab's Go1 flat task as it ships.
The "Wtw" configs (batch 6) combine the paper's three components with walk-these-ways' definitions, scales and
multiplicative rule (bf_go1/mult_env.py), on batch 4's task; the barrier arms add r_BF on the joint angles, and on the
joint angles and the joint angular velocities, with the paper's finite-difference h_dot.
The "Gait" configs (batch 7) are the Wtw ones plus two terms against sliding and vibrating feet in every arm.
"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go1.flat_env_cfg import UnitreeGo1FlatEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import RewardsCfg

from isaaclab_assets.robots.unitree import GO1_ACTUATOR_CFG, UNITREE_GO1_CFG  # isort: skip

from . import mdp as bf_mdp

# authors' values (barrier_shaping/cfg/env/Anymal.yaml): exp_A, exp_B
BARRIER_A = 0.1269
BARRIER_B = 11.0
# eq. 7 has a single parameter delta_a. The authors' code has no quadratic barrier and the paper gives no Go1 values,
# so it uses the same delta_a as the exponential barrier.
QUAD_A = BARRIER_A
# walk-these-ways base_height_target; the height command is an offset around it
NOMINAL_HEIGHT = 0.30
HISTORY = 5


@configclass
class PolicyObsCfg(ObsGroup):
    """Only quantities the real Go1 measures (IMU + joint encoders) plus commands and the last action."""

    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    pitch_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "body_pitch"})
    height_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "body_height"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True
        # no linear-velocity sensor on hardware: give the actor a short history instead
        self.history_length = HISTORY


@configclass
class CriticObsCfg(ObsGroup):
    """Privileged critic: noise-free state plus base linear velocity and height."""

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_height = ObsTerm(func=mdp.base_pos_z)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    pitch_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "body_pitch"})
    height_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "body_height"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class BfGo1VanillaRegEnvCfg(UnitreeGo1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # robot: Go1 actuator net with per-joint motor-strength scaling
        self.scene.robot = UNITREE_GO1_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            actuators={"base_legs": GO1_ACTUATOR_CFG.replace(class_type=bf_mdp.StrengthActuatorNetMLP)},
        )

        # actions: joint targets with a calibration offset. No actuation lag in training: with these rewards any lag
        # (wtw's fixed 30 ms, and also a random 0-20 ms) kept PPO from learning to step forward (README, "lag
        # ablation"). Latency robustness is tested at evaluation time instead (rollout.py --lag_max).
        self.actions.joint_pos = bf_mdp.RandomizedJointPositionActionCfg(
            asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True,
            lag_physics_steps_range=(0, 0), motor_offset_range=(-0.02, 0.02),
        )

        # commands: wtw ranges for velocity (lin_vel_y narrowed to +-0.6) and pitch; height around 0.30 m
        self.commands.base_velocity.ranges.lin_vel_y = (-0.6, 0.6)
        self.commands.body_pitch = bf_mdp.UniformScalarCommandCfg(
            resampling_time_range=(10.0, 10.0), range=(-0.4, 0.4), default=0.0,
        )
        self.commands.body_height = bf_mdp.UniformScalarCommandCfg(
            resampling_time_range=(10.0, 10.0), range=(NOMINAL_HEIGHT - 0.08, NOMINAL_HEIGHT + 0.04),
            default=NOMINAL_HEIGHT,
        )

        # observations: actor sees hardware-measurable signals only; critic is privileged
        self.observations.policy = PolicyObsCfg()
        self.observations.critic = CriticObsCfg()

        # rewards: the flat-orientation penalty contradicts pitch commands, replaced by pitch tracking
        self.rewards.flat_orientation_l2 = None
        self.rewards.track_pitch_exp = RewTerm(
            func=bf_mdp.track_pitch_exp, weight=0.75, params={"std": 0.15, "command_name": "body_pitch"}
        )
        self.rewards.track_height_exp = RewTerm(
            func=bf_mdp.track_height_exp, weight=0.75, params={"std": 0.05, "command_name": "body_height"}
        )

        # domain randomization (walk-these-ways scripts/train.py values)
        self.events.physics_material.params.update(
            {
                "static_friction_range": (0.1, 3.0),
                "dynamic_friction_range": (0.1, 3.0),
                "restitution_range": (0.0, 0.4),
                "make_consistent": True,
            }
        )
        # add_base_mass is already (-1, 3) kg on "trunk" from the Go1 config; COM and pushes stay off as in wtw
        self.events.base_com = None
        self.events.push_robot = None
        # this event would zero the trunk wrench at reset, which carries the gravity offset
        self.events.base_external_force_torque = None
        self.events.motor_strength = EventTerm(
            func=bf_mdp.randomize_motor_strength,
            mode="reset",
            params={"strength_range": (0.9, 1.1), "asset_cfg": SceneEntityCfg("robot"), "actuator_name": "base_legs"},
        )
        self.events.gravity_reset = EventTerm(
            func=bf_mdp.randomize_gravity_offset,
            mode="reset",
            params={"offset_range": (-1.0, 1.0), "asset_cfg": SceneEntityCfg("robot")},
        )
        self.events.gravity_interval = EventTerm(
            func=bf_mdp.randomize_gravity_offset,
            mode="interval",
            interval_range_s=(8.0, 8.0),
            params={"offset_range": (-1.0, 1.0), "asset_cfg": SceneEntityCfg("robot")},
        )


def _add_barrier(cfg):
    cfg.rewards.barrier_exp = RewTerm(
        func=bf_mdp.barrier_exp, weight=1.0,
        params={"A": BARRIER_A, "B": BARRIER_B, "asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class BfGo1VanillaEnvCfg(BfGo1VanillaRegEnvCfg):
    """Paper sec. VI-B: the vanilla reward is only velocity tracking, angle tracking and height jump."""

    def __post_init__(self):
        super().__post_init__()
        for name in ("lin_vel_z_l2", "ang_vel_xy_l2", "dof_torques_l2", "dof_acc_l2", "action_rate_l2",
                     "feet_air_time", "dof_pos_limits", "undesired_contacts", "flat_orientation_l2"):
            setattr(self.rewards, name, None)


@configclass
class BfGo1BarrierEnvCfg(BfGo1VanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_barrier(self)


@configclass
class BfGo1BarrierRegEnvCfg(BfGo1VanillaRegEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_barrier(self)


def _play(cfg):
    """Small scene, no sensor noise; DR on the physics side is left on unless the caller turns it off."""
    cfg.scene.num_envs = 16
    cfg.scene.env_spacing = 2.5
    cfg.observations.policy.enable_corruption = False
    cfg.commands.base_velocity.debug_vis = False


@configclass
class BfGo1VanillaEnvCfg_PLAY(BfGo1VanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1BarrierEnvCfg_PLAY(BfGo1BarrierEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1VanillaRegEnvCfg_PLAY(BfGo1VanillaRegEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1BarrierRegEnvCfg_PLAY(BfGo1BarrierRegEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1VanillaNoDREnvCfg(BfGo1VanillaRegEnvCfg):
    """Diagnostic: the vanilla task with every walk-these-ways randomization and the actuation lag removed."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.lag_physics_steps_range = (0, 0)
        self.actions.joint_pos.motor_offset_range = (0.0, 0.0)
        self.events.physics_material.params.update(
            {"static_friction_range": (0.8, 0.8), "dynamic_friction_range": (0.6, 0.6), "restitution_range": (0.0, 0.0)}
        )
        self.events.add_base_mass = None
        self.events.motor_strength = None
        self.events.gravity_reset = None
        self.events.gravity_interval = None


@configclass
class BfGo1NoDRVanillaEnvCfg(BfGo1VanillaEnvCfg):
    """Batch 4: the three-component vanilla reward with every domain randomization removed.

    Off: friction / restitution / added-mass sampling (fixed at the nominal values rollout.py evaluates with), motor
    strength, joint calibration offset, gravity perturbation and observation noise. Pushes, COM shift, external
    wrenches and actuation lag were already off. Kept: the initial-state distribution (x, y, yaw at reset) and the
    command sampling, which define the task rather than the domain.
    """

    def __post_init__(self):
        super().__post_init__()
        self.events.physics_material.params.update(
            {"static_friction_range": (1.0, 1.0), "dynamic_friction_range": (1.0, 1.0), "restitution_range": (0.0, 0.0)}
        )
        self.events.add_base_mass = None
        self.events.motor_strength = None
        self.events.gravity_reset = None
        self.events.gravity_interval = None
        self.actions.joint_pos.motor_offset_range = (0.0, 0.0)
        self.actions.joint_pos.lag_physics_steps_range = (0, 0)
        self.observations.policy.enable_corruption = False


@configclass
class BfGo1NoDRBfExpEnvCfg(BfGo1NoDRVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.barrier_exp = RewTerm(
            func=bf_mdp.barrier_exp_qdot, weight=1.0,
            params={"A": BARRIER_A, "B": BARRIER_B, "asset_cfg": SceneEntityCfg("robot")},
        )


@configclass
class BfGo1NoDRBfQuadEnvCfg(BfGo1NoDRVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.barrier_quad = RewTerm(
            func=bf_mdp.barrier_quad_qdot, weight=1.0, params={"A": QUAD_A, "asset_cfg": SceneEntityCfg("robot")},
        )


@configclass
class BfGo1NoDRVanillaEnvCfg_PLAY(BfGo1NoDRVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1NoDRBfExpEnvCfg_PLAY(BfGo1NoDRBfExpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1NoDRBfQuadEnvCfg_PLAY(BfGo1NoDRBfQuadEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# --- batch 5: ANYMAL_BF_TO_ISAACLAB_GO1.md step 4 ---------------------------------------------------------------------
@configclass
class AnymalBfRewardsCfg(RewardsCfg):
    barrier = RewTerm(
        func=bf_mdp.barrier_exp_anymal,
        weight=50.0,  # = 1 / step_dt, undoes the manager's dt so r_bf is unscaled as in anymal.py
        params={"A": 0.1269, "B": 11.0, "vel_scale": 0.05, "asset_cfg": SceneEntityCfg("robot"), "bounds": None},
    )


@configclass
class Go1AnymalBfEnvCfg(UnitreeGo1FlatEnvCfg):
    """Isaac Lab's Go1 flat task with the ANYmal code's reward: r = dt [1.0 exp(-|dv_xy|^2/0.25) + 0.5 exp(-dw_z^2/0.25)
    - 2.5e-5 sum tau^2] + sum_j [h(q_j) + 0.05 h'(q_j) q_dot_j], episodes also end on thigh contact.

    Everything else is the shipped Go1 flat task (48-D observation with noise, symmetric critic, commands, trunk mass
    +U(-1, 3) kg). One change the policy cannot see: the action term is the joint-position action with the physics-rate
    energy integrator of the earlier batches (RandomizedJointPositionAction with no lag and no offset is
    JointPositionAction plus that integrator), so the energy metric is the same.
    """

    rewards: AnymalBfRewardsCfg = AnymalBfRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.track_lin_vel_xy_exp.weight = 1.0
        r.track_ang_vel_z_exp.weight = 0.5
        r.dof_torques_l2.weight = -2.5e-5
        for name in ("lin_vel_z_l2", "ang_vel_xy_l2", "dof_acc_l2", "action_rate_l2", "feet_air_time",
                     "undesired_contacts", "flat_orientation_l2", "dof_pos_limits"):
            setattr(r, name, None)
        r.barrier.weight = 1.0 / (self.decimation * self.sim.dt)
        # ANYmal also terminates on knee contact (its "THIGH" bodies)
        self.terminations.thigh_contact = DoneTerm(
            func=mdp.illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_thigh"), "threshold": 1.0},
        )
        self.actions.joint_pos = bf_mdp.RandomizedJointPositionActionCfg(
            asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True,
            lag_physics_steps_range=(0, 0), motor_offset_range=(0.0, 0.0),
        )


@configclass
class Go1AnymalVanillaEnvCfg(Go1AnymalBfEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.barrier = None  # the baseline that ANYmal's dead use_bf flag was meant to give


@configclass
class Go1AnymalBfEnvCfg_PLAY(Go1AnymalBfEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class Go1AnymalVanillaEnvCfg_PLAY(Go1AnymalVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)



# --- batch 6: walk-these-ways' multiplicative reward over the paper's three components ---------------------------------
SIGMA_REW_NEG = 0.02  # walk-these-ways scripts/train.py (Go1): Cfg.rewards.sigma_rew_neg
# exponential-barrier parameters delta = (delta_a, delta_b) of the barrier arms; set from the tuning (README, batch 6)
WTW_POS_A, WTW_POS_B = 0.13, 2.0  # joint angles (angle-barrier arm)
WTW_PV_POS_A, WTW_PV_POS_B = 0.1, 2.0  # joint angles (angle + velocity arm)
WTW_VEL_A, WTW_VEL_B = 0.005, 0.1  # joint angular velocities (angle + velocity arm)


@configclass
class BfGo1WtwVanillaEnvCfg(BfGo1NoDRVanillaEnvCfg):
    """Batch 6 vanilla: the paper's three components with walk-these-ways' definitions and Go1 scales, combined by its
    multiplicative rule r = r_pos * exp(r_neg / 0.02) (bf_go1/mult_env.py), every term x dt:
      r_pos: tracking_lin_vel 1.0 exp(-|v_cmd_xy - v_xy|^2 / 0.25) + tracking_ang_vel 0.5 exp(-(w_cmd - w_z)^2 / 0.25)
      r_neg: orientation_control -5 |g_xy - g_des_xy|^2 (angle tracking) + jump 10 (-(z - z_cmd)^2) (height jump)
    Everything else as batch 4 (no domain randomization, hardware-measurable actor observation, privileged critic).
    """

    sigma_rew_neg: float = SIGMA_REW_NEG

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.track_lin_vel_xy_exp.weight = 1.0
        r.track_ang_vel_z_exp.weight = 0.5
        r.track_pitch_exp = None
        r.track_height_exp = None
        r.orientation_control = RewTerm(func=bf_mdp.orientation_control, weight=-5.0, params={"command_name": "body_pitch"})
        r.jump = RewTerm(func=bf_mdp.jump, weight=10.0, params={"command_name": "body_height"})


@configclass
class BfGo1WtwBfPosEnvCfg(BfGo1WtwVanillaEnvCfg):
    """+ r_BF with h_exp on the 12 joint angles (physical limits), finite-difference h_dot, gamma = 1."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.barrier_pos = RewTerm(
            func=bf_mdp.barrier_exp_fd, weight=1.0,
            params={"A": WTW_POS_A, "B": WTW_POS_B, "quantity": "pos", "gamma": 1.0, "asset_cfg": SceneEntityCfg("robot")},
        )


@configclass
class BfGo1WtwBfPosVelEnvCfg(BfGo1WtwBfPosEnvCfg):
    """+ a second r_BF with h_exp on the 12 joint angular velocities (+- the articulation's velocity limits)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.barrier_pos.params.update({"A": WTW_PV_POS_A, "B": WTW_PV_POS_B})
        self.rewards.barrier_vel = RewTerm(
            func=bf_mdp.barrier_exp_fd, weight=1.0,
            params={"A": WTW_VEL_A, "B": WTW_VEL_B, "quantity": "vel", "gamma": 1.0, "asset_cfg": SceneEntityCfg("robot")},
        )


@configclass
class BfGo1WtwVanillaEnvCfg_PLAY(BfGo1WtwVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1WtwBfPosEnvCfg_PLAY(BfGo1WtwBfPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1WtwBfPosVelEnvCfg_PLAY(BfGo1WtwBfPosVelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# --- batch 7: + terms against the sliding, vibrating gait of batch 6 -----------------------------------------------------
# Batch 6's barrier policies never lifted a foot (max lift about 1 cm, stance feet moving at the body's 1 m/s): they slid
# forward on vibrating legs. Two of Isaac Lab's locomotion terms target exactly that, in every arm:
#   feet_slide     -0.25 sum_feet |v_foot,xy| over the feet in contact (sliding a stance foot)
#   feet_air_time  +1.0 sum_feet (t_air - 0.25 s) at each touchdown, while a velocity is commanded: micro-steps of a
#                  vibrating foot are negative (so they go to r_neg), real steps of a Go1 trot (0.25-0.35 s) about zero
#                  or positive. Isaac Lab's Go1 task uses 0.5 s, which would make every normal Go1 step negative.
FEET = ".*_foot"
# delta of batch 7's barrier arms (start: batch 6's tuned values; select_final.py --prefix GAIT writes the batch-7 choice)
GAIT_POS_A, GAIT_POS_B = 0.13, 2.0  # joint angles (angle-barrier arm)
GAIT_PV_POS_A, GAIT_PV_POS_B = 0.1, 2.0  # joint angles (angle + velocity arm)
GAIT_VEL_A, GAIT_VEL_B = 0.005, 0.1  # joint angular velocities (angle + velocity arm)


def _add_gait(cfg):
    cfg.rewards.feet_slide = RewTerm(
        func=mdp.feet_slide, weight=-0.25,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET)},
    )
    cfg.rewards.feet_air_time = RewTerm(
        func=mdp.feet_air_time, weight=1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET), "command_name": "base_velocity",
                "threshold": 0.25},
    )


@configclass
class BfGo1GaitVanillaEnvCfg(BfGo1WtwVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_gait(self)


@configclass
class BfGo1GaitBfPosEnvCfg(BfGo1WtwBfPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_gait(self)
        self.rewards.barrier_pos.params.update({"A": GAIT_POS_A, "B": GAIT_POS_B})


@configclass
class BfGo1GaitBfPosVelEnvCfg(BfGo1WtwBfPosVelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_gait(self)
        self.rewards.barrier_pos.params.update({"A": GAIT_PV_POS_A, "B": GAIT_PV_POS_B})
        self.rewards.barrier_vel.params.update({"A": GAIT_VEL_A, "B": GAIT_VEL_B})


@configclass
class BfGo1GaitVanillaEnvCfg_PLAY(BfGo1GaitVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1GaitBfPosEnvCfg_PLAY(BfGo1GaitBfPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1GaitBfPosVelEnvCfg_PLAY(BfGo1GaitBfPosVelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# --- batch 8: walk-these-ways' gait terms (gait clock, fixed trot), without its smoothness regularizers -------------------
# Batch 7's feet_slide / feet_air_time stopped the sliding but the policies hopped. walk-these-ways gets its trot from a
# gait clock and terms that track it. Its Go1 reward (scripts/train.py over legged_robot_config defaults) is the four task
# terms of batch 6 plus, all x dt and in the multiplicative rule:
#   gait:      tracking_contacts_shaped_force 4, tracking_contacts_shaped_vel 4 (sigma 100 / 10), feet_clearance_cmd_linear
#              -30, raibert_heuristic -10, feet_slip -0.04
#   body:      lin_vel_z -0.02, ang_vel_xy -0.001, collision -5 (thighs, calves)
#   left out:  action_rate -0.01, action_smoothness_1 / _2 -0.1, dof_vel -1e-4, dof_acc -2.5e-7, torques -1e-5 (the
#              regularizers that smooth the actions, which is what the barrier is being tested for)
# Gait (walk-these-ways' play script): trot (phase 0.5, offset 0, bound 0), 3 Hz, duration 0.5, swing height 0.08 m,
# stance width 0.25 m; stance length 0.40 m (the middle of its training range). The policy and critic see the 4 clock
# inputs.
TROT_SWING_HEIGHT, TROT_STANCE_WIDTH, TROT_STANCE_LENGTH = 0.08, 0.25, 0.40
# delta of batch 8's barrier arms: batch 8b's, chosen from 500-iteration screens by select_trot.py (README, batch 8 ->
# delta tuning); batch 8a (archived) used (0.13, 1) for the angle arm and (0.1, 2) + (0.005, 0.1) for the angle + velocity arm
TROT_POS_A, TROT_POS_B = 0.05, 1.0  # joint angles (angle-barrier arm)
TROT_PV_POS_A, TROT_PV_POS_B = 0.05, 1.0  # joint angles (angle + velocity arm)
TROT_VEL_A, TROT_VEL_B = 0.002, 0.2  # joint angular velocities (angle + velocity arm)


def _add_trot(cfg):
    feet_r = SceneEntityCfg("robot", body_names=bf_mdp.GAIT_FEET, preserve_order=True)
    feet_s = SceneEntityCfg("contact_forces", body_names=bf_mdp.GAIT_FEET, preserve_order=True)
    r = cfg.rewards
    r.tracking_contacts_shaped_force = RewTerm(func=bf_mdp.tracking_contacts_shaped_force, weight=4.0,
                                               params={"sigma": 100.0, "sensor_cfg": feet_s})
    r.tracking_contacts_shaped_vel = RewTerm(func=bf_mdp.tracking_contacts_shaped_vel, weight=4.0,
                                             params={"sigma": 10.0, "asset_cfg": feet_r})
    r.feet_clearance_cmd_linear = RewTerm(func=bf_mdp.feet_clearance_cmd_linear, weight=-30.0,
                                          params={"swing_height": TROT_SWING_HEIGHT, "asset_cfg": feet_r})
    r.raibert_heuristic = RewTerm(func=bf_mdp.raibert_heuristic, weight=-10.0,
                                  params={"stance_width": TROT_STANCE_WIDTH, "stance_length": TROT_STANCE_LENGTH,
                                          "command_name": "base_velocity", "asset_cfg": feet_r})
    r.feet_slip = RewTerm(func=bf_mdp.feet_slip, weight=-0.04, params={"sensor_cfg": feet_s, "asset_cfg": feet_r})
    r.collision = RewTerm(func=bf_mdp.collision, weight=-5.0,
                          params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"])})
    r.lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.02)
    r.ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.001)
    cfg.observations.policy.clock = ObsTerm(func=bf_mdp.clock_inputs)
    cfg.observations.critic.clock = ObsTerm(func=bf_mdp.clock_inputs)


@configclass
class BfGo1TrotVanillaEnvCfg(BfGo1WtwVanillaEnvCfg):
    gait_frequency: float = 3.0
    gait_phase: float = 0.5
    gait_offset: float = 0.0
    gait_bound: float = 0.0
    gait_duration: float = 0.5
    gait_kappa: float = 0.07

    def __post_init__(self):
        super().__post_init__()
        _add_trot(self)


@configclass
class BfGo1TrotBfPosEnvCfg(BfGo1TrotVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.barrier_pos = RewTerm(
            func=bf_mdp.barrier_exp_fd, weight=1.0,
            params={"A": TROT_POS_A, "B": TROT_POS_B, "quantity": "pos", "gamma": 1.0, "asset_cfg": SceneEntityCfg("robot")},
        )


@configclass
class BfGo1TrotBfPosVelEnvCfg(BfGo1TrotVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.barrier_pos = RewTerm(
            func=bf_mdp.barrier_exp_fd, weight=1.0,
            params={"A": TROT_PV_POS_A, "B": TROT_PV_POS_B, "quantity": "pos", "gamma": 1.0,
                    "asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.barrier_vel = RewTerm(
            func=bf_mdp.barrier_exp_fd, weight=1.0,
            params={"A": TROT_VEL_A, "B": TROT_VEL_B, "quantity": "vel", "gamma": 1.0, "asset_cfg": SceneEntityCfg("robot")},
        )


@configclass
class BfGo1TrotVanillaEnvCfg_PLAY(BfGo1TrotVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1TrotBfPosEnvCfg_PLAY(BfGo1TrotBfPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1TrotBfPosVelEnvCfg_PLAY(BfGo1TrotBfPosVelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)



# --- batch 9: batch 8 without the Raibert heuristic ----------------------------------------------------------------------
# Batch 8's raibert_heuristic gives every foot a smooth xy reference at every instant (nominal stance + an offset
# proportional to the commanded velocity and the gait phase) and feet_clearance_cmd_linear a z reference in swing, so the
# vanilla trot is calm and the barrier has little to smooth (README, batch 8). Batch 9 drops the Raibert term in every
# arm and keeps everything else of batch 8 (the clock, the contact schedule, the swing height, and batch 8b's delta).
def _drop_raibert(cfg):
    cfg.rewards.raibert_heuristic = None


@configclass
class BfGo1TrotNRVanillaEnvCfg(BfGo1TrotVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _drop_raibert(self)


@configclass
class BfGo1TrotNRBfPosEnvCfg(BfGo1TrotBfPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _drop_raibert(self)


@configclass
class BfGo1TrotNRBfPosVelEnvCfg(BfGo1TrotBfPosVelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _drop_raibert(self)


@configclass
class BfGo1TrotNRVanillaEnvCfg_PLAY(BfGo1TrotNRVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1TrotNRBfPosEnvCfg_PLAY(BfGo1TrotNRBfPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1TrotNRBfPosVelEnvCfg_PLAY(BfGo1TrotNRBfPosVelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# --- batch 10: batch 9 + walk-these-ways' domain randomization, for sim-to-real -------------------------------------------
# The batch-9 reward, commands and observations unchanged; the randomization of wtw scripts/train.py turned on:
#   friction U(0.1, 3.0), restitution U(0, 0.4) (per env, at startup), trunk mass +U(-1, 3) kg (startup),
#   motor strength x U(0.9, 1.1) and joint calibration offset U(-0.02, 0.02) rad per joint (at reset and every 4 s,
#   wtw rand_interval_s), gravity offset U(-1, 1)^3 m/s^2 (at reset and every 8 s; per env here, global in wtw),
#   a fixed 6-physics-step (30 ms) lag on the joint targets, and the actor's observation noise (wtw noise_level 1).
#   Off as in wtw: pushes, COM shift, Kp/Kd randomization.
def _add_wtw_dr(cfg):
    ev = cfg.events
    ev.physics_material.params.update(
        {"static_friction_range": (0.1, 3.0), "dynamic_friction_range": (0.1, 3.0), "restitution_range": (0.0, 0.4),
         "make_consistent": True}
    )
    ev.add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="trunk"), "mass_distribution_params": (-1.0, 3.0),
                "operation": "add"},
    )
    strength = {"strength_range": (0.9, 1.1), "asset_cfg": SceneEntityCfg("robot"), "actuator_name": "base_legs"}
    ev.motor_strength = EventTerm(func=bf_mdp.randomize_motor_strength, mode="reset", params=strength)
    ev.motor_strength_interval = EventTerm(func=bf_mdp.randomize_motor_strength, mode="interval",
                                           interval_range_s=(4.0, 4.0), params=dict(strength))
    ev.motor_offset_interval = EventTerm(func=bf_mdp.randomize_motor_offset, mode="interval", interval_range_s=(4.0, 4.0),
                                         params={"offset_range": (-0.02, 0.02)})
    gravity = {"offset_range": (-1.0, 1.0), "asset_cfg": SceneEntityCfg("robot")}
    ev.gravity_reset = EventTerm(func=bf_mdp.randomize_gravity_offset, mode="reset", params=gravity)
    ev.gravity_interval = EventTerm(func=bf_mdp.randomize_gravity_offset, mode="interval", interval_range_s=(8.0, 8.0),
                                    params=dict(gravity))
    cfg.actions.joint_pos.motor_offset_range = (-0.02, 0.02)
    cfg.actions.joint_pos.lag_physics_steps_range = (6, 6)
    cfg.observations.policy.enable_corruption = True


@configclass
class BfGo1TrotDRVanillaEnvCfg(BfGo1TrotNRVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_wtw_dr(self)


@configclass
class BfGo1TrotDRBfPosEnvCfg(BfGo1TrotNRBfPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_wtw_dr(self)


@configclass
class BfGo1TrotDRBfPosVelEnvCfg(BfGo1TrotNRBfPosVelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_wtw_dr(self)


@configclass
class BfGo1TrotDRVanillaEnvCfg_PLAY(BfGo1TrotDRVanillaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1TrotDRBfPosEnvCfg_PLAY(BfGo1TrotDRBfPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BfGo1TrotDRBfPosVelEnvCfg_PLAY(BfGo1TrotDRBfPosVelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
