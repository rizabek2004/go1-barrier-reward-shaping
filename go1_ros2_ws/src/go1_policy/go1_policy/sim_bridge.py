"""MuJoCo stand-in for go1_bridge + the real robot: the same topics (/go1/low_state, /go1/low_cmd), the same message
semantics (SDK motor order, IMU quaternion w x y z, base-frame gyro, remote fields) and the same safety supervisor
(WAITING / ACTIVE / ESTOP / READ_ONLY with arming on a zero-stiffness command, command watchdog, e-stop buttons, tilt,
clamps), so policy_node runs unchanged against it.

The motors are ideal PD torque sources (tau = kp (q* - q) + kd (dq* - dq) + tau_ff, clipped to Go1's 23.7 / 35.55 N m),
evaluated every physics step (1 kHz); the policies were trained with walk-these-ways' learned actuator net instead, so
this is a sim-to-sim check of the whole pipeline, not of the actuator model. MuJoCo Go1 model: mujoco_menagerie
unitree_go1 (sim/unitree_go1), whose actuators are already in SDK order.

The remote comes from /go1/sim/remote (go1_msgs/Remote; keyboard_remote or sim_scenario publish it). Also publishes
/go1/sim/base_pose (geometry_msgs/PoseStamped, world) and /go1/sim/base_twist (TwistStamped, world linear velocity,
base angular velocity) for evaluation.

Needs a Python 3.10 with mujoco and numpy < 2 next to ROS 2 Humble (conda env go1sim; see the README):
  ~/miniconda3/envs/go1sim/bin/python -m go1_policy.sim_bridge --ros-args -p viewer:=true
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from go1_msgs.msg import LowCmd, LowState, Remote

Q_MIN = np.tile([-1.047, -0.663, -2.721], 4)   # unitree_legged_sdk go1_const.h (SDK order)
Q_MAX = np.tile([1.047, 2.966, -0.837], 4)
TAU_MAX = np.tile([23.7, 23.7, 35.55], 4)
WAITING, ACTIVE, ESTOP, READ_ONLY = 0, 1, 2, 3
BTN_L2, BTN_B = 32, 512


def model_dir() -> str:
    try:
        from ament_index_python.packages import get_package_share_directory

        return os.path.join(get_package_share_directory("go1_policy"), "sim", "unitree_go1")
    except Exception:  # running from the source tree
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sim", "unitree_go1")


class Supervisor:
    """Python twin of go1_bridge/safety_supervisor.hpp (same rules)."""

    def __init__(self, allow_motion=True, cmd_timeout=0.1, damping_kd=2.0, max_kp=40.0, max_kd=5.0, max_tau=0.0,
                 max_tilt=1.0, estop_buttons=BTN_L2 | BTN_B):
        self.allow_motion, self.cmd_timeout, self.damping_kd = allow_motion, cmd_timeout, damping_kd
        self.max_kp, self.max_kd, self.max_tau, self.max_tilt = max_kp, max_kd, max_tau, max_tilt
        self.estop_buttons = estop_buttons
        self.mode = WAITING if allow_motion else READ_ONLY
        self.reason = ""
        self.cmd = None
        self.t_cmd = -1.0

    def on_command(self, c: dict, now: float) -> None:
        self.cmd, self.t_cmd = c, now

    def estop(self, reason: str) -> None:
        if self.mode != READ_ONLY:
            self.mode, self.reason = ESTOP, reason

    def step(self, now: float, roll: float, pitch: float, buttons: int) -> dict:
        zero = {k: np.zeros(12) for k in ("q", "dq", "kp", "kd", "tau")}
        if self.mode == READ_ONLY:
            return zero
        pressed = bool(buttons & self.estop_buttons)
        fresh = self.cmd is not None and now - self.t_cmd <= self.cmd_timeout
        c = self.cmd
        finite = c is not None and all(np.all(np.isfinite(v)) for v in c.values())
        stiff = c is not None and bool(np.any(c["kp"] > 0))
        if pressed and self.mode != ESTOP:
            self.estop("remote e-stop button")
        if self.mode == ACTIVE:
            if not fresh:
                self.estop("command timeout")
            elif not finite:
                self.estop("non-finite command")
            elif stiff and max(abs(roll), abs(pitch)) > self.max_tilt:
                self.estop("tilt limit")
        elif self.mode in (WAITING, ESTOP) and fresh and not pressed and finite and not stiff:
            self.mode, self.reason = ACTIVE, ""
        if self.mode == ACTIVE:
            return {"q": np.clip(c["q"], Q_MIN, Q_MAX), "dq": c["dq"], "kp": np.clip(c["kp"], 0, self.max_kp),
                    "kd": np.clip(c["kd"], 0, self.max_kd), "tau": np.clip(c["tau"], -self.max_tau, self.max_tau)}
        if self.mode == ESTOP:
            zero["kd"] = np.full(12, self.damping_kd)
        return zero


def quat_to_rpy(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class SimBridge(Node):
    def __init__(self):
        super().__init__("go1_sim_bridge")
        p = self.declare_parameter
        self.rate = p("loop_rate_hz", 500.0).value
        self.physics_dt = p("physics_dt", 0.001).value
        self.viewer_on = p("viewer", False).value
        self.realtime = p("realtime", True).value
        joint_damping = p("joint_damping", 0.1).value      # menagerie: 2 / 1 (tuned for its kp 100 position servos)
        joint_friction = p("joint_friction", 0.1).value    # menagerie: 0.2
        start = p("start_pose", "lying").value              # lying | standing
        self.delay_ticks = int(round(p("action_delay_ms", 0.0).value * 1e-3 * self.rate))  # in state ticks
        self.sup = Supervisor(allow_motion=p("allow_motion", True).value, cmd_timeout=p("cmd_timeout", 0.1).value,
                              damping_kd=p("damping_kd", 2.0).value, max_tilt=p("max_tilt", 1.0).value)

        m = mujoco.MjModel.from_xml_path(os.path.join(model_dir(), "scene.xml"))
        m.opt.timestep = self.physics_dt
        # position servos -> torque motors (ctrl = torque), limited by each actuator's forcerange
        m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        m.actuator_gainprm[:, :] = 0.0
        m.actuator_gainprm[:, 0] = 1.0
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        m.actuator_biasprm[:, :] = 0.0
        m.actuator_ctrllimited[:] = 0
        m.dof_damping[6:] = joint_damping
        m.dof_frictionloss[6:] = joint_friction
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[i, 0]) for i in range(m.nu)]
        expect = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
        assert names == expect, names
        self.qadr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.vadr = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.m, self.d = m, mujoco.MjData(m)
        self._reset(start)

        self.remote = Remote()
        self._lock = threading.Lock()
        self._pending = deque(maxlen=self.delay_ticks + 1)  # the oldest is applied
        self.state_pub = self.create_publisher(LowState, "/go1/low_state", qos_profile_sensor_data)
        self.pose_pub = self.create_publisher(PoseStamped, "/go1/sim/base_pose", 10)
        self.twist_pub = self.create_publisher(TwistStamped, "/go1/sim/base_twist", 10)
        self.create_subscription(LowCmd, "/go1/low_cmd", self._on_cmd, qos_profile_sensor_data)
        self.create_subscription(Remote, "/go1/sim/remote", self._on_remote, 10)
        self.get_logger().info(f"MuJoCo Go1 stand-in: {self.rate:.0f} Hz state, physics {1 / self.physics_dt:.0f} Hz, "
                               f"start {start}, joint damping {joint_damping}, friction {joint_friction}, "
                               f"action delay {self.delay_ticks / self.rate * 1e3:.0f} ms")
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _reset(self, start: str) -> None:
        d, m = self.d, self.m
        mujoco.mj_resetData(m, d)
        if start == "standing":
            d.qpos[:] = m.key_qpos[0]
        else:  # folded on the ground, like a powered-down Go1
            d.qpos[2] = 0.12
            d.qpos[3:7] = [1, 0, 0, 0]
            d.qpos[self.qadr] = np.tile([0.0, 1.2, -2.72], 4)
        mujoco.mj_forward(m, d)
        for _ in range(500):  # settle
            mujoco.mj_step(m, d)

    def _on_cmd(self, msg: LowCmd) -> None:
        c = {k: np.asarray(getattr(msg, k), dtype=np.float64) for k in ("q", "dq", "kp", "kd", "tau")}
        with self._lock:
            self.sup.on_command(c, time.monotonic())

    def _on_remote(self, msg: Remote) -> None:
        with self._lock:
            self.remote = msg

    def _loop(self) -> None:
        period = 1.0 / self.rate
        substeps = max(1, int(round(period / self.physics_dt)))
        viewer = None
        if self.viewer_on:
            from mujoco import viewer as mj_viewer  # (a plain "import mujoco.viewer" here would shadow the module)

            viewer = mj_viewer.launch_passive(self.m, self.d)
        nxt = time.monotonic()
        tick, last_mode = 0, None
        sim_t0, wall_t0 = self.d.time, time.monotonic()
        while self._running and rclpy.ok():
            nxt += period
            d = self.d
            w, x, y, z = d.qpos[3:7]
            roll, pitch, yaw = quat_to_rpy(w, x, y, z)
            now = time.monotonic()
            with self._lock:
                remote = self.remote
                cmd = self.sup.step(now, roll, pitch, int(remote.buttons))
                mode, reason = self.sup.mode, self.sup.reason
                cmd_age = now - self.sup.t_cmd if self.sup.cmd is not None else -1.0
            if mode != last_mode:
                if mode == ESTOP:
                    self.get_logger().error(f"bridge mode {mode} (ESTOP): {reason}")
                else:
                    self.get_logger().info(f"bridge mode {mode}")
                last_mode = mode
            self._pending.append(cmd)
            applied = self._pending[0]
            for _ in range(substeps):
                q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
                tau = applied["kp"] * (applied["q"] - q) + applied["kd"] * (applied["dq"] - dq) + applied["tau"]
                d.ctrl[:] = np.clip(tau, -TAU_MAX, TAU_MAX)
                mujoco.mj_step(self.m, d)
            try:
                self._publish(roll, pitch, yaw, remote, mode, reason, cmd_age, tick)
            except Exception:
                if not rclpy.ok():
                    break  # shutting down
                raise
            tick += 1
            if viewer is not None and tick % 10 == 0:
                viewer.sync()
            if self.realtime:
                sleep = nxt - time.monotonic()
                if sleep > 0:
                    time.sleep(sleep)
                elif sleep < -0.1:
                    nxt = time.monotonic()
        if viewer is not None:
            viewer.close()
        print(f"[go1_sim_bridge] sim time {self.d.time - sim_t0:.1f} s in {time.monotonic() - wall_t0:.1f} s wall")

    def _publish(self, roll, pitch, yaw, remote, mode, reason, cmd_age, tick) -> None:
        d = self.d
        s = LowState()
        s.header.stamp = self.get_clock().now().to_msg()
        s.header.frame_id = "trunk"
        s.tick = int(d.time * 1e6) & 0xFFFFFFFF
        s.q = d.qpos[self.qadr].astype(np.float32).tolist()
        s.dq = d.qvel[self.vadr].astype(np.float32).tolist()
        s.tau_est = d.ctrl.astype(np.float32).tolist()
        s.imu_quaternion = d.qpos[3:7].astype(np.float32).tolist()
        s.imu_gyroscope = d.qvel[3:6].astype(np.float32).tolist()  # free joint: angular velocity in the body frame
        s.imu_rpy = [float(roll), float(pitch), float(yaw)]
        s.remote_buttons = int(remote.buttons)
        s.remote_lx, s.remote_ly, s.remote_rx, s.remote_ry = (float(v) for v in (remote.lx, remote.ly, remote.rx,
                                                                                    remote.ry))
        s.battery_soc = 100
        s.bridge_mode = mode
        s.estop_reason = reason
        s.cmd_age = float(cmd_age)
        s.state_age = 0.0
        s.udp_recv_count = tick
        self.state_pub.publish(s)
        if tick % 10 == 0:
            ps = PoseStamped()
            ps.header = s.header
            ps.header.frame_id = "world"
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in d.qpos[:3])
            ps.pose.orientation.w, ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z = (
                float(v) for v in d.qpos[3:7])
            self.pose_pub.publish(ps)
            tw = TwistStamped()
            tw.header = ps.header
            tw.twist.linear.x, tw.twist.linear.y, tw.twist.linear.z = (float(v) for v in d.qvel[:3])
            tw.twist.angular.x, tw.twist.angular.y, tw.twist.angular.z = (float(v) for v in d.qvel[3:6])
            self.twist_pub.publish(tw)

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = SimBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
