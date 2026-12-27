"""Scripted end-to-end check against the MuJoCo stand-in (sim_bridge): drives the remote through a full session and
measures what the robot did. Exit code 0 if every check passes.

  stand up (R2) -> start the policy (R2) -> trot in place -> forward -> turn right -> backward -> sideways
  -> stop the policy (R2) -> sit down (A) -> stand up again (R2) -> e-stop (L2) -> re-arm (stand up, R2)

  ros2 launch go1_policy sim.launch.py scenario:=true viewer:=false
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

from go1_msgs.msg import LowState, Remote

R2, L2, A = 16, 32, 256

# (start s, end s, buttons, lx, ly, rx, ry, label); buttons are held for the whole segment
SCRIPT = [
    (1.0, 1.2, R2, 0, 0, 0, 0, "stand up"),
    (5.0, 5.2, R2, 0, 0, 0, 0, "start policy"),
    (5.2, 8.0, 0, 0, 0, 0, 0, "trot in place"),
    (8.0, 14.0, 0, 0, 1.0, 0, 0, "forward"),
    (14.0, 16.0, 0, 0, 0, 0, 0, "stop"),
    (16.0, 21.0, 0, 0, 0, 1.0, 0, "turn right"),
    (21.0, 23.0, 0, 0, 0, 0, 0, "stop"),
    (23.0, 28.0, 0, 0, -1.0, 0, 0, "backward"),
    (28.0, 30.0, 0, 0, 0, 0, 0, "stop"),
    (30.0, 34.0, 0, 1.0, 0, 0, 0, "sideways right"),
    (34.0, 36.0, 0, 0, 0, 0, 0, "stop"),
    (36.0, 36.2, R2, 0, 0, 0, 0, "stop policy"),
    (38.0, 38.2, A, 0, 0, 0, 0, "sit down"),
    (41.0, 41.2, R2, 0, 0, 0, 0, "stand up again"),
    (45.0, 45.2, L2, 0, 0, 0, 0, "e-stop"),
    (47.0, 47.2, R2, 0, 0, 0, 0, "stand up after e-stop"),
]
END = 51.0


class Scenario(Node):
    def __init__(self):
        super().__init__("go1_sim_scenario")
        self.max_vx = self.declare_parameter("max_vx", 0.5).value
        self.max_vy = self.declare_parameter("max_vy", 0.3).value
        self.max_wz = self.declare_parameter("max_wz", 0.8).value
        self.pub = self.create_publisher(Remote, "/go1/sim/remote", 10)
        self.create_subscription(PoseStamped, "/go1/sim/base_pose", self._pose, 10)
        self.create_subscription(TwistStamped, "/go1/sim/base_twist", self._twist, 10)
        self.create_subscription(String, "/go1/policy/status", self._status, 10)
        self.create_subscription(LowState, "/go1/low_state", self._state, qos_profile_sensor_data)
        self.log = []          # (t, x, y, z, yaw, vx_b, vy_b, wz, state, bridge_mode)
        self.pose = self.twist = None
        self.policy_state = "?"
        self.bridge_mode = -1
        self.states_seen = []
        self.estops = []       # bridge e-stop reasons, in order
        self.late = 0
        self.t0 = None

    def _pose(self, m):
        self.pose = m.pose

    def _twist(self, m):
        self.twist = m.twist

    def _status(self, m):
        fields = dict(f.split("=", 1) for f in m.data.split() if "=" in f)
        self.late = int(fields.get("late", 0))
        s = m.data.split()[0].split("=")[1]
        if not self.states_seen or self.states_seen[-1] != s:
            self.states_seen.append(s)
        self.policy_state = s

    def _state(self, m):
        if m.bridge_mode == 2 and self.bridge_mode != 2:
            self.estops.append(m.estop_reason)
        self.bridge_mode = m.bridge_mode

    def run(self) -> int:
        # wait for the stand-in and the policy node
        t_wait = time.monotonic()
        while rclpy.ok() and (self.pose is None or self.policy_state == "?"):
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.monotonic() - t_wait > 60:
                self.get_logger().error("no /go1/sim/base_pose or /go1/policy/status after 60 s")
                return 2
        self.t0 = time.monotonic()
        last_label = None
        while rclpy.ok():
            t = time.monotonic() - self.t0
            if t > END:
                break
            seg = next((s for s in SCRIPT if s[0] <= t < s[1]), None)
            m = Remote()
            m.header.stamp = self.get_clock().now().to_msg()
            if seg is not None:
                m.buttons, m.lx, m.ly, m.rx, m.ry = int(seg[2]), float(seg[3]), float(seg[4]), float(seg[5]), float(seg[6])
                if seg[7] != last_label:
                    self.get_logger().info(f"t={t:5.1f} s  {seg[7]}")
                    last_label = seg[7]
            self.pub.publish(m)
            rclpy.spin_once(self, timeout_sec=0.0)
            if self.pose is not None and self.twist is not None:
                p, o, v, w = self.pose.position, self.pose.orientation, self.twist.linear, self.twist.angular
                yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
                c, s = math.cos(yaw), math.sin(yaw)
                self.log.append((t, p.x, p.y, p.z, yaw, c * v.x + s * v.y, -s * v.x + c * v.y, w.z, self.policy_state,
                                 self.bridge_mode))
            time.sleep(0.02)
        return self.report()

    def window(self, a, b):
        return [r for r in self.log if a <= r[0] < b]

    def report(self) -> int:
        checks = []

        def check(name, ok, detail):
            checks.append(ok)
            self.get_logger().info(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

        def mean(rows, i):
            return float(np.mean([r[i] for r in rows])) if rows else float("nan")

        stand = self.window(4.0, 5.0)
        check("stood up", bool(stand) and mean(stand, 3) > 0.24, f"base height {mean(stand, 3):.3f} m before the policy")
        pol = self.window(5.2, 36.0)
        zmin = min((r[3] for r in pol), default=float("nan"))
        check("no fall while walking", bool(pol) and zmin > 0.18 and all(r[8] == "POLICY" for r in pol),
              f"min base height {zmin:.3f} m, states {sorted({r[8] for r in pol})}")
        place = self.window(6.0, 8.0)
        drift = math.hypot(place[-1][1] - place[0][1], place[-1][2] - place[0][2]) / 2.0 if place else float("nan")
        check("trot in place", drift < 0.15, f"drift {drift:.3f} m/s at zero command")
        fwd = self.window(10.0, 14.0)
        check("forward", mean(fwd, 5) > 0.5 * self.max_vx, f"vx {mean(fwd, 5):+.3f} m/s for command {self.max_vx:+.2f}")
        turn = self.window(18.0, 21.0)
        check("turn right", mean(turn, 7) < -0.5 * self.max_wz,
              f"yaw rate {mean(turn, 7):+.3f} rad/s for command {-self.max_wz:+.2f}")
        back = self.window(25.0, 28.0)
        check("backward", mean(back, 5) < -0.5 * self.max_vx, f"vx {mean(back, 5):+.3f} m/s for command {-self.max_vx:+.2f}")
        side = self.window(31.0, 34.0)
        check("sideways right", mean(side, 6) < -0.5 * self.max_vy,
              f"vy {mean(side, 6):+.3f} m/s for command {-self.max_vy:+.2f}")
        sat = self.window(40.5, 41.0)
        check("sat down -> damping", bool(sat) and sat[-1][8] == "DAMP" and mean(sat, 3) < 0.2,
              f"state {sat[-1][8] if sat else '?'}, base height {mean(sat, 3):.3f} m")
        es = self.window(45.5, 46.5)
        check("e-stop", bool(es) and es[-1][8] == "DAMP", f"state {es[-1][8] if es else '?'} after L2")
        rearm = self.window(50.0, 51.0)
        check("re-arm after e-stop", bool(rearm) and rearm[-1][8] == "STAND" and rearm[-1][9] == 1,
              f"state {rearm[-1][8] if rearm else '?'}, bridge mode {rearm[-1][9] if rearm else '?'}")
        expected = ["DAMP", "STAND_UP", "STAND", "POLICY", "RETURN", "STAND", "SIT", "DAMP", "STAND_UP", "STAND", "DAMP",
                    "STAND_UP", "STAND"]
        check("state sequence", self.states_seen == expected, " -> ".join(self.states_seen))
        check("only the commanded e-stop", self.estops == ["remote e-stop button"], f"bridge e-stops: {self.estops}")
        check("control loop on time", self.late <= 5, f"{self.late} late 50 Hz ticks")
        ok = all(checks)
        self.get_logger().info(f"SCENARIO {'PASSED' if ok else 'FAILED'} ({sum(checks)}/{len(checks)})")
        return 0 if ok else 1


def main(args=None):
    rclpy.init(args=args)
    node = Scenario()
    try:
        code = node.run()
    except KeyboardInterrupt:
        code = 130
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
