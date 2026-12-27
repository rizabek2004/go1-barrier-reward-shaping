"""Keyboard stand-in for the Go1 remote, for the MuJoCo stand-in only (publishes go1_msgs/Remote on /go1/sim/remote).
The real robot reads its own wireless remote; this node has no effect on it.

  w / s   left stick up / down (vx)        a / d   left stick left / right (vy)
  j / l   right stick left / right (yaw)   i / k   right stick up / down (pitch in posture mode)
  space   centre all sticks                p       toggle holding L1 (posture mode)
  r       tap R2 (stand up / start / stop)  z      tap A (sit down)
  x       tap L2 (e-stop)                   q      quit

  ros2 run go1_policy keyboard_remote
"""

from __future__ import annotations

import select
import sys
import termios
import time
import tty

import rclpy
from rclpy.node import Node

from go1_msgs.msg import Remote

R1, L1, R2, L2, A = 1, 2, 16, 32, 256
STEP = 0.25
TAP_S = 0.15


class KeyboardRemote(Node):
    def __init__(self):
        super().__init__("go1_keyboard_remote")
        self.pub = self.create_publisher(Remote, "/go1/sim/remote", 10)
        self.lx = self.ly = self.rx = self.ry = 0.0
        self.l1 = False
        self.tap, self.tap_until = 0, 0.0

    def key(self, c: str) -> bool:
        clamp = lambda v: max(-1.0, min(1.0, v))  # noqa: E731
        if c == "w":
            self.ly = clamp(self.ly + STEP)
        elif c == "s":
            self.ly = clamp(self.ly - STEP)
        elif c == "a":
            self.lx = clamp(self.lx - STEP)
        elif c == "d":
            self.lx = clamp(self.lx + STEP)
        elif c == "j":
            self.rx = clamp(self.rx - STEP)
        elif c == "l":
            self.rx = clamp(self.rx + STEP)
        elif c == "i":
            self.ry = clamp(self.ry + STEP)
        elif c == "k":
            self.ry = clamp(self.ry - STEP)
        elif c == " ":
            self.lx = self.ly = self.rx = self.ry = 0.0
        elif c == "p":
            self.l1 = not self.l1
        elif c in "rzx":
            self.tap, self.tap_until = {"r": R2, "z": A, "x": L2}[c], time.monotonic() + TAP_S
        elif c == "q":
            return False
        return True

    def publish(self):
        m = Remote()
        m.header.stamp = self.get_clock().now().to_msg()
        b = L1 if self.l1 else 0
        if time.monotonic() < self.tap_until:
            b |= self.tap
        m.buttons, m.lx, m.ly, m.rx, m.ry = b, self.lx, self.ly, self.rx, self.ry
        self.pub.publish(m)
        sys.stdout.write(f"\r lx {self.lx:+.2f} ly {self.ly:+.2f} rx {self.rx:+.2f} ry {self.ry:+.2f} "
                         f"L1 {'held' if self.l1 else 'off '} buttons {b:5d}   ")
        sys.stdout.flush()


def main(args=None):
    rclpy.init(args=args)
    node = KeyboardRemote()
    print(__doc__)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        running = True
        while running and rclpy.ok():
            if select.select([sys.stdin], [], [], 0.02)[0]:
                running = node.key(sys.stdin.read(1))
            node.publish()
            rclpy.spin_once(node, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
