"""ROS 2 node that runs a trained policy on the Go1 through go1_bridge.

Subscribes /go1/low_state (go1_msgs/LowState), publishes /go1/low_cmd (go1_msgs/LowCmd) at the policy's control rate
(50 Hz) from a dedicated thread, whatever the state (DAMP also streams, so the bridge's watchdog only fires when this
node dies or stalls). Remote: R2 stand up / start / stop the policy, A sit down (from STAND), L2 or B damping (e-stop),
sticks walk, hold L1 for pitch / height. Each POLICY session is saved to <log_dir>/<time>_<policy>.npz.

  ros2 run go1_policy policy_node --ros-args -p policy:=trotdrbfposvel_s1 -p max_vx:=0.5
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32MultiArray, String

from go1_msgs.msg import LowCmd, LowState

from .controller import Controller, ControllerConfig, RobotState, State
from .deploy import load_policy
from .remote import CommandConfig, RemoteInput

HELP = """
Go1 policy runner ({policy}, {hz:.0f} Hz). Remote:
  R2  DAMP -> stand up (3 s) -> STAND;  STAND -> POLICY;  POLICY -> back to STAND
  A   STAND -> sit down -> DAMP
  L2 or B  damping (e-stop) from anywhere
  left stick: vx (max {vx} m/s) / vy (max {vy} m/s); right stick left/right: yaw rate (max {wz} rad/s)
  hold L1: right stick up/down = pitch (max {pitch} rad), left stick up/down = height (+-{span} m)
"""


class PolicyNode(Node):
    def __init__(self):
        super().__init__("go1_policy")
        p = self.declare_parameter
        policy = p("policy", "trotdrbfposvel_s1").value
        policy_dir = p("policy_dir", "").value or os.path.join(get_package_share_directory("go1_policy"), "policies")
        cmd_cfg = CommandConfig(
            max_vx=p("max_vx", 0.5).value, max_vy=p("max_vy", 0.3).value, max_wz=p("max_wz", 0.8).value,
            max_pitch=p("max_pitch", 0.3).value, nominal_height=p("nominal_height", 0.30).value,
            height_span=p("height_span", 0.04).value, deadband=p("deadband", 0.08).value,
            vx_sign=p("vx_sign", 1.0).value, vy_sign=p("vy_sign", -1.0).value, wz_sign=p("wz_sign", -1.0).value,
            pitch_sign=p("pitch_sign", 1.0).value, height_sign=p("height_sign", 1.0).value)
        kp, kd = p("stand_kp", -1.0).value, p("stand_kd", -1.0).value
        ctrl_cfg = ControllerConfig(
            stand_kp=None if kp < 0 else kp, stand_kd=None if kd < 0 else kd, damp_kd=p("damp_kd", 2.0).value,
            stand_up_time=p("stand_up_time", 3.0).value, return_time=p("return_time", 1.0).value,
            sit_time=p("sit_time", 2.0).value, state_timeout=p("state_timeout", 0.05).value,
            tilt_limit=p("tilt_limit", 0.8).value, max_joint_speed=p("max_joint_speed", 40.0).value)
        self.log_dir = os.path.expanduser(p("log_dir", "~/go1_logs").value)
        self.debug_topics = p("debug_topics", True).value

        spec, mlp = load_policy(os.path.join(policy_dir, policy))
        self.spec = spec
        self.ctrl = Controller(spec, mlp, ctrl_cfg, cmd_cfg)
        self.policy_name = policy
        self.get_logger().info(f"loaded {policy}: {spec.input_dim} -> {spec.output_dim}, {spec.control_hz:.0f} Hz, "
                               f"kp {self.ctrl.kp} kd {self.ctrl.kd}; {spec.latency}")
        self.get_logger().info(HELP.format(policy=policy, hz=spec.control_hz, vx=cmd_cfg.max_vx, vy=cmd_cfg.max_vy,
                                           wz=cmd_cfg.max_wz, pitch=cmd_cfg.max_pitch, span=cmd_cfg.height_span))

        self._lock = threading.Lock()
        self._state: RobotState | None = None
        self._bridge_mode = -1
        self.sub = self.create_subscription(LowState, "/go1/low_state", self._on_state, qos_profile_sensor_data)
        self.pub = self.create_publisher(LowCmd, "/go1/low_cmd", qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, "/go1/policy/status", 10)
        self.obs_pub = self.create_publisher(Float32MultiArray, "/go1/policy/observation", qos_profile_sensor_data)
        self.act_pub = self.create_publisher(Float32MultiArray, "/go1/policy/action", qos_profile_sensor_data)
        self._session: dict[str, list] | None = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------------------------------------ input
    def _on_state(self, m: LowState) -> None:
        rs = RobotState(
            stamp=time.monotonic(), q_sdk=np.asarray(m.q, dtype=np.float64), dq_sdk=np.asarray(m.dq, dtype=np.float64),
            quat_wxyz=np.asarray(m.imu_quaternion, dtype=np.float64), gyro=np.asarray(m.imu_gyroscope, dtype=np.float64),
            rpy=np.asarray(m.imu_rpy, dtype=np.float64),
            remote=RemoteInput(buttons=int(m.remote_buttons), lx=m.remote_lx, ly=m.remote_ly, rx=m.remote_rx,
                               ry=m.remote_ry),
            bridge_mode=int(m.bridge_mode), estop_reason=m.estop_reason)
        if m.state_age < 0 or m.state_age > self.ctrl.cfg.state_timeout:
            rs.stamp = -1e9  # the bridge itself has no fresh robot packet: treat as no state
        with self._lock:
            self._state = rs
        if rs.bridge_mode != self._bridge_mode:
            names = {0: "WAITING", 1: "ACTIVE", 2: f"ESTOP ({m.estop_reason})", 3: "READ_ONLY (allow_motion false)"}
            self.get_logger().info(f"bridge mode: {names.get(rs.bridge_mode, rs.bridge_mode)}")
            self._bridge_mode = rs.bridge_mode

    # ------------------------------------------------------------------------------------------------ loop
    def _loop(self) -> None:
        try:
            self._control_loop()
        except Exception as e:
            if not self._running or not rclpy.ok():
                return  # shutting down (ROS context gone mid-publish); the bridge's watchdog damps the robot
            # never leave the robot on a stale stiff command: stream damping, then stop
            self.get_logger().fatal(f"control loop failed, damping and stopping: {e!r}")
            damp = self.ctrl._damping()
            try:
                for _ in range(int(self.spec.control_hz)):
                    self._publish(damp)
                    time.sleep(self.spec.dt)
            finally:
                raise

    def _control_loop(self) -> None:
        dt = self.spec.dt
        nxt = time.monotonic()
        n = 0
        late = 0
        while self._running and rclpy.ok():
            nxt += dt
            now = time.monotonic()
            with self._lock:
                rs = self._state
            was = self.ctrl.state
            cmd = self.ctrl.step(now, rs)
            self._publish(cmd)
            for e in self.ctrl.events:  # (rclpy forbids changing the severity of one call site: two call sites)
                if "DAMP" in e.split("->")[-1] or "ignored" in e:
                    self.get_logger().warn(e)
                else:
                    self.get_logger().info(e)
            self._record(now, rs, cmd, was)
            n += 1
            if n % int(self.spec.control_hz / 5) == 0:
                c = self.ctrl.commands.cmd
                self.status_pub.publish(String(data=(
                    f"state={self.ctrl.state.value} reason={self.ctrl.reason} bridge={self._bridge_mode} "
                    f"cmd=[vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f} pitch {c[3]:+.2f} h {c[4]:.2f}] late={late}")))
            sleep = nxt - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                late += 1
                if sleep < -5 * dt:
                    nxt = time.monotonic()

    def _publish(self, cmd) -> None:
        m = LowCmd()
        m.header.stamp = self.get_clock().now().to_msg()
        m.q = cmd.q.astype(np.float32).tolist()
        m.dq = cmd.dq.astype(np.float32).tolist()
        m.kp = cmd.kp.astype(np.float32).tolist()
        m.kd = cmd.kd.astype(np.float32).tolist()
        m.tau = cmd.tau.astype(np.float32).tolist()
        self.pub.publish(m)
        if self.debug_topics and self.ctrl.state == State.POLICY and self.ctrl.last_obs is not None:
            self.obs_pub.publish(Float32MultiArray(data=self.ctrl.last_obs.tolist()))
            self.act_pub.publish(Float32MultiArray(data=self.ctrl.last_raw_action.astype(np.float32).tolist()))

    # ------------------------------------------------------------------------------------------------ logging
    def _record(self, now, rs, cmd, was) -> None:
        if self.ctrl.state == State.POLICY and rs is not None:
            if self._session is None:
                self._session = {k: [] for k in ("t", "q", "dq", "quat", "gyro", "rpy", "commands", "obs", "action",
                                                 "q_target")}
                self._session_start = time.strftime("%Y%m%d_%H%M%S")
            s = self._session
            s["t"].append(now)
            s["q"].append(rs.q_sdk)
            s["dq"].append(rs.dq_sdk)
            s["quat"].append(rs.quat_wxyz)
            s["gyro"].append(rs.gyro)
            s["rpy"].append(rs.rpy)
            s["commands"].append(self.ctrl.commands.cmd.copy())
            s["obs"].append(self.ctrl.last_obs)
            s["action"].append(self.ctrl.last_raw_action)
            s["q_target"].append(cmd.q)
        elif was == State.POLICY and self._session is not None:
            self._save_session(f"ended: {self.ctrl.reason}")

    def _save_session(self, note: str, wait: bool = False) -> None:
        """Write the session on a background thread: compressing minutes of observations takes longer than the
        bridge's command watchdog, so it must never run in the control loop."""
        s, self._session = self._session, None
        if not s or not s["t"]:
            return
        path = os.path.join(self.log_dir, f"{self._session_start}_{self.policy_name}.npz")

        def write():
            os.makedirs(self.log_dir, exist_ok=True)
            np.savez_compressed(path, **{k: np.asarray(v) for k, v in s.items()}, note=np.array(note),
                                policy=np.array(self.policy_name), sdk_order=np.array(self.spec.sdk_order))
            self.get_logger().info(f"policy session saved: {path} ({len(s['t'])} steps, {note})")

        t = threading.Thread(target=write, daemon=not wait)
        t.start()
        if wait:
            t.join()

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        if self._session is not None:
            self._save_session("node shut down", wait=True)


def main(args=None):
    rclpy.init(args=args)
    node = PolicyNode()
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
