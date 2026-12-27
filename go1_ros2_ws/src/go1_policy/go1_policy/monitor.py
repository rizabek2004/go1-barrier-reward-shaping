"""Connection check and live view of /go1/low_state (run it with the bridge in read-only mode first).

Prints the state rate, packet count, bridge mode, battery, IMU, joint angles against the SDK limits, foot forces and
the remote, twice a second. With --check it listens for a few seconds and reports PASS / FAIL on what a healthy
low-level link looks like (rate, fresh packets, a unit quaternion, joints inside their limits, gravity in the IMU).

  ros2 run go1_policy monitor            # live view
  ros2 run go1_policy monitor --check    # 5 s test, exit code 0 on success
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from go1_msgs.msg import LowState

from .remote import pressed

NAMES = [f"{leg}_{j}" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
Q_MIN = np.tile([-1.047, -0.663, -2.721], 4)
Q_MAX = np.tile([1.047, 2.966, -0.837], 4)
# Lying down, the folded calves rest on their stop past the SDK limit (measured -2.77 to -2.83 rad on the real robot).
Q_SLACK_MIN = np.tile([0.05, 0.05, 0.15], 4)
MODES = {0: "WAITING", 1: "ACTIVE", 2: "ESTOP", 3: "READ_ONLY"}


class Monitor(Node):
    def __init__(self):
        super().__init__("go1_monitor")
        self.msgs: list[tuple[float, LowState]] = []
        self.last: LowState | None = None
        self.create_subscription(LowState, "/go1/low_state", self._cb, qos_profile_sensor_data)

    def _cb(self, m: LowState) -> None:
        self.last = m
        self.msgs.append((time.monotonic(), m))
        if len(self.msgs) > 5000:
            del self.msgs[:1000]

    def rate(self, window=1.0) -> float:
        now = time.monotonic()
        return sum(1 for t, _ in self.msgs if now - t <= window) / window

    def show(self) -> None:
        m = self.last
        if m is None:
            print("waiting for /go1/low_state ... (is go1_bridge running?)")
            return
        q = np.asarray(m.q)
        lines = [
            f"--- /go1/low_state {self.rate():6.1f} Hz | robot packets {m.udp_recv_count} "
            f"(last {'never' if m.state_age < 0 else f'{m.state_age * 1e3:.1f} ms ago'}) "
            f"| bridge {MODES.get(m.bridge_mode, m.bridge_mode)} {m.estop_reason} | cmd age "
            f"{'-' if m.cmd_age < 0 else f'{m.cmd_age * 1e3:.0f} ms'} | battery {m.battery_soc}%",
            f"IMU rpy {np.degrees(m.imu_rpy).round(1)} deg  gyro {np.round(m.imu_gyroscope, 3)} rad/s  "
            f"acc {np.round(m.imu_accelerometer, 2)} m/s^2  quat {np.round(m.imu_quaternion, 3)}",
            "joints (rad): " + "  ".join(f"{n} {v:+.2f}{'!' if v < lo or v > hi else ''}"
                                          for n, v, lo, hi in zip(NAMES, q, Q_MIN, Q_MAX)),
            f"motor temp {list(m.motor_temperature)} C  foot force FR/FL/RR/RL {list(m.foot_force)}",
            f"remote: buttons {pressed(m.remote_buttons) or '-'}  lx {m.remote_lx:+.2f} ly {m.remote_ly:+.2f} "
            f"rx {m.remote_rx:+.2f} ry {m.remote_ry:+.2f}",
        ]
        print("\n".join(lines), flush=True)

    def check(self, seconds: float) -> int:
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
        ok = []

        def res(name, cond, detail):
            ok.append(bool(cond))
            print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")

        n = len(self.msgs)
        res("state messages", n > 0, f"{n} in {seconds:.0f} s")
        if n == 0:
            print("No /go1/low_state: start the bridge (ros2 launch go1_bridge bridge.launch.py).")
            return 1
        rate = n / seconds
        res("state rate", 400 <= rate <= 600, f"{rate:.0f} Hz (expect ~500)")
        m = self.last
        counts = [x.udp_recv_count for _, x in self.msgs]
        res("robot packets arriving", counts[-1] > counts[0] and 0 <= m.state_age < 0.05,
            f"{counts[-1] - counts[0]} new packets, last {'never' if m.state_age < 0 else f'{m.state_age * 1e3:.1f} ms ago'} "
            "(0 packets: wrong IP / robot not in low-level mode / cable)")
        quat = np.asarray(m.imu_quaternion)
        res("IMU quaternion", abs(np.linalg.norm(quat) - 1) < 0.01, f"|q| = {np.linalg.norm(quat):.4f}")
        acc = np.linalg.norm(m.imu_accelerometer)
        res("IMU accelerometer", 8.0 < acc < 11.5, f"|a| = {acc:.2f} m/s^2 (gravity at rest)")
        q = np.asarray(m.q)
        inside = (q >= Q_MIN - Q_SLACK_MIN) & (q <= Q_MAX + 0.05)
        res("joint angles inside the SDK limits", inside.all(),
            "all inside" if inside.all() else "outside: " + ", ".join(n for n, i in zip(NAMES, inside) if not i))
        res("bridge mode", m.bridge_mode in (0, 1, 3), f"{MODES.get(m.bridge_mode, m.bridge_mode)} {m.estop_reason}")
        self.show()
        good = all(ok)
        print("LINK CHECK " + ("PASSED" if good else "FAILED"))
        return 0 if good else 1


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seconds", type=float, default=5.0)
    a, ros_args = ap.parse_known_args(sys.argv[1:] if args is None else args)
    rclpy.init(args=ros_args)
    node = Monitor()
    code = 0
    try:
        if a.check:
            code = node.check(a.seconds)
        else:
            last = 0.0
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
                if time.monotonic() - last > 0.5:
                    node.show()
                    last = time.monotonic()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
