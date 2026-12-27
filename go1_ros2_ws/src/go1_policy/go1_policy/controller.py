"""The policy runner's state machine, independent of ROS (time and robot state are passed in), so it can be tested.

  DAMP  --R2-->  STAND_UP (3 s from the current pose to the training default pose)  -->  STAND
  STAND --R2-->  POLICY (observation history, last action and gait clock reset, as at an episode start)
  POLICY --R2--> RETURN (1 s back to the default pose)  -->  STAND
  STAND --A-->   SIT (2 s to a crouch)  -->  DAMP
  any   --L2 or B, bridge e-stop, stale state, tilt, non-finite action, joint speed-->  DAMP

DAMP sends kp = 0, kd = damp_kd: the bridge arms on it (and only on it) after an e-stop. R2 from DAMP needs the bridge
to be armed (or read-only, for dry runs) and the base roughly level. Every command is in SDK motor order."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np

from .deploy import PolicySpec
from .gait import GaitClock
from .mlp import NumpyMLP
from .observation import ObservationBuilder, RawFrame
from .remote import BUTTONS, ButtonEdges, CommandConfig, CommandMapper, RemoteInput, mask

# go1_msgs/LowState bridge modes
BRIDGE_WAITING, BRIDGE_ACTIVE, BRIDGE_ESTOP, BRIDGE_READ_ONLY = 0, 1, 2, 3


class State(enum.Enum):
    DAMP = "DAMP"
    STAND_UP = "STAND_UP"
    STAND = "STAND"
    POLICY = "POLICY"
    RETURN = "RETURN"
    SIT = "SIT"


@dataclass
class RobotState:
    stamp: float                  # receive time (controller clock, s)
    q_sdk: np.ndarray
    dq_sdk: np.ndarray
    quat_wxyz: np.ndarray
    gyro: np.ndarray
    rpy: np.ndarray
    remote: RemoteInput = field(default_factory=RemoteInput)
    bridge_mode: int = BRIDGE_ACTIVE
    estop_reason: str = ""


@dataclass
class ControllerConfig:
    stand_kp: float | None = None    # None: the policy's kp / kd (20 / 0.5, the gains the actuator net was fitted with)
    stand_kd: float | None = None
    damp_kd: float = 2.0
    stand_up_time: float = 3.0
    return_time: float = 1.0
    sit_time: float = 2.0
    stand_hold: float = 0.5          # s at the default pose before STAND accepts R2
    state_timeout: float = 0.05      # s since the last robot state
    tilt_limit: float = 0.8          # rad, while stiff
    start_tilt_limit: float = 0.5    # rad, to accept R2 in DAMP
    max_joint_speed: float = 40.0    # rad/s in POLICY
    sit_offset_thigh: float = 0.4    # SIT pose = default + (0, thigh, calf) per leg
    sit_offset_calf: float = -0.9
    estop_buttons: tuple[str, ...] = ("L2", "B")
    start_button: str = "R2"
    sit_button: str = "A"


@dataclass
class Command:
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class Controller:
    def __init__(self, spec: PolicySpec, mlp: NumpyMLP, cfg: ControllerConfig | None = None,
                 cmd_cfg: CommandConfig | None = None):
        self.spec, self.mlp = spec, mlp
        self.cfg = cfg or ControllerConfig()
        self.kp = self.cfg.stand_kp if self.cfg.stand_kp is not None else spec.kp
        self.kd = self.cfg.stand_kd if self.cfg.stand_kd is not None else spec.kd
        self.commands = CommandMapper(cmd_cfg or CommandConfig(), spec.command_ranges)
        self.obs_builder = ObservationBuilder(spec)
        self.clock = GaitClock(spec.gait_frequency, spec.gait_duration, spec.gait_offsets)
        self.edges = ButtonEdges()
        self.estop_mask = mask(*self.cfg.estop_buttons)
        self.default_q_sdk = spec.default_q_sdk
        sit = spec.default_q.copy()
        for i, n in enumerate(spec.joint_names):
            sit[i] += self.cfg.sit_offset_thigh if "thigh" in n else self.cfg.sit_offset_calf if "calf" in n else 0.0
        self.sit_q_sdk = spec.to_sdk(sit)
        self.state = State.DAMP
        self.reason = "start"
        self.last_action = np.zeros(spec.output_dim)
        self._interp = None   # (t0, duration, q_start, q_goal, next_state)
        self._t_state = 0.0
        self.last_obs = None
        self.last_raw_action = None
        self.events: list[str] = []  # human-readable transitions since the last call (for logging)

    # ------------------------------------------------------------------------------------------------ transitions
    def _go(self, s: State, now: float, reason: str) -> None:
        if s != self.state:
            self.events.append(f"{self.state.value} -> {s.value}: {reason}")
        self.state, self.reason, self._t_state = s, reason, now

    def _interp_to(self, now: float, q_start: np.ndarray, q_goal: np.ndarray, duration: float, nxt: State,
                   s: State, reason: str) -> None:
        self._interp = (now, duration, np.asarray(q_start, dtype=np.float64).copy(), q_goal.copy(), nxt)
        self._go(s, now, reason)

    def damp(self, now: float, reason: str) -> None:
        self._interp = None
        self._go(State.DAMP, now, reason)

    def _start_policy(self, now: float) -> None:
        self.obs_builder.reset()
        self.clock.reset()
        self.last_action = np.zeros(self.spec.output_dim)
        self._go(State.POLICY, now, "start button")

    # ------------------------------------------------------------------------------------------------ outputs
    def _damping(self) -> Command:
        z = np.zeros(12)
        return Command(q=z.copy(), dq=z.copy(), kp=z.copy(), kd=np.full(12, self.cfg.damp_kd), tau=z.copy())

    def _pd(self, q_sdk: np.ndarray) -> Command:
        z = np.zeros(12)
        return Command(q=np.asarray(q_sdk, dtype=np.float64), dq=z.copy(), kp=np.full(12, self.kp),
                       kd=np.full(12, self.kd), tau=z.copy())

    # ------------------------------------------------------------------------------------------------ main step
    def step(self, now: float, rs: RobotState | None) -> Command:
        """One control tick (call at the policy's control rate). Returns the motor command (SDK order)."""
        self.events = []
        dt = self.spec.dt
        if rs is None or now - rs.stamp > self.cfg.state_timeout:
            if self.state != State.DAMP:
                self.damp(now, "no fresh robot state")
            self.commands.reset()
            return self._damping()
        rising = self.edges.update(rs.remote.buttons)
        cmd = self.commands.step(rs.remote, dt)

        # faults, in every state
        if rs.remote.buttons & self.estop_mask:
            if self.state != State.DAMP:
                self.damp(now, "remote e-stop button")
            return self._damping()
        if rs.bridge_mode == BRIDGE_ESTOP:
            if self.state != State.DAMP:
                self.damp(now, f"bridge e-stop: {rs.estop_reason}")
            return self._damping()
        tilted = max(abs(float(rs.rpy[0])), abs(float(rs.rpy[1])))
        if self.state != State.DAMP and tilted > self.cfg.tilt_limit:
            self.damp(now, f"tilt {tilted:.2f} rad")
            return self._damping()

        start = bool(rising & BUTTONS[self.cfg.start_button])
        sit = bool(rising & BUTTONS[self.cfg.sit_button])

        if self.state == State.DAMP:
            if start:
                if rs.bridge_mode not in (BRIDGE_ACTIVE, BRIDGE_READ_ONLY):
                    self.events.append(f"start ignored: bridge not armed (mode {rs.bridge_mode})")
                elif tilted > self.cfg.start_tilt_limit:
                    self.events.append(f"start ignored: base tilted {tilted:.2f} rad")
                else:
                    self._interp_to(now, rs.q_sdk, self.default_q_sdk, self.cfg.stand_up_time, State.STAND,
                                    State.STAND_UP, "start button")
            if self.state == State.DAMP:
                return self._damping()

        if self.state in (State.STAND_UP, State.RETURN, State.SIT):
            t0, dur, q0, q1, nxt = self._interp
            a = _smooth((now - t0) / dur)
            q = q0 + a * (q1 - q0)
            if now - t0 >= dur:
                if nxt == State.DAMP:
                    self.damp(now, "sat down")
                    return self._damping()
                self._interp = None
                self._go(nxt, now, "pose reached")
            return self._pd(q)

        if self.state == State.STAND:
            if start and now - self._t_state >= self.cfg.stand_hold:
                self._start_policy(now)
                start = False  # consumed: this press must not also end the policy below
            elif sit:
                self._interp_to(now, rs.q_sdk, self.sit_q_sdk, self.cfg.sit_time, State.DAMP, State.SIT, "sit button")
                return self._pd(rs.q_sdk)
            else:
                return self._pd(self.default_q_sdk)

        # POLICY
        if start:
            self._interp_to(now, rs.q_sdk, self.default_q_sdk, self.cfg.return_time, State.STAND, State.RETURN,
                            "start button")
            return self._pd(rs.q_sdk)
        if np.abs(rs.dq_sdk).max() > self.cfg.max_joint_speed:
            self.damp(now, f"joint speed {np.abs(rs.dq_sdk).max():.1f} rad/s")
            return self._damping()
        frame = RawFrame(q_sdk=rs.q_sdk, dq_sdk=rs.dq_sdk, quat_wxyz=rs.quat_wxyz, gyro=rs.gyro, commands=cmd,
                         last_action=self.last_action, clock=self.clock.clock())
        obs = self.obs_builder.push(frame)
        action = self.mlp(obs)
        if not np.all(np.isfinite(action)):
            self.damp(now, "non-finite action")
            return self._damping()
        self.last_obs, self.last_raw_action = obs, action
        self.last_action = np.clip(action.astype(np.float64), -self.spec.action_clip, self.spec.action_clip)
        self.clock.step(dt)  # training: the clock advances before the next observation
        return self._pd(self.spec.to_sdk(self.spec.joint_targets(action)))
