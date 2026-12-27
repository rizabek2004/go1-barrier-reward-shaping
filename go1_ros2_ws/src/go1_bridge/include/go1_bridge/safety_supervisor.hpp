// Safety supervisor of the Go1 low-level bridge: decides, every control tick, which motor command goes to the robot.
// Pure logic (no SDK, no ROS) so that it can be unit-tested; go1_bridge_node.cpp feeds it the robot state and the
// latest /go1/low_cmd and sends what step() returns.
//
// Modes (values match go1_msgs/LowState MODE_*):
//   WAITING    no command accepted yet: zero torque (the robot is limp).
//   ACTIVE     the latest command, clamped (kp, kd, tau, joint limits).
//   ESTOP      latched damping: kp = 0, kd = damping_kd. Entered on a remote e-stop button, a command timeout, a stale
//              robot state, a tilt beyond max_tilt while stiff, a non-finite command or an external trigger (the SDK's
//              power protection).
//   READ_ONLY  allow_motion is false: zero torque whatever is commanded (for connection tests).
// WAITING and ESTOP are left for ACTIVE only by "arming": a fresh command with kp == 0 on every motor (the policy node
// sends one in its damping state), with the e-stop buttons released and the robot state fresh. So after an e-stop the
// robot cannot be stiffened again until the controller upstream has itself gone back to damping.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>

namespace go1_bridge
{

constexpr int kNumMotors = 12;

// unitree_legged_sdk go1_const.h, per joint type (hip, thigh, calf); SDK motor order FR, FL, RR, RL x (hip, thigh, calf)
constexpr double kQMin[3] = {-1.047, -0.663, -2.721};
constexpr double kQMax[3] = {1.047, 2.966, -0.837};

// joystick.h xKeySwitchUnion bits
constexpr uint16_t kBtnR1 = 1u << 0, kBtnL1 = 1u << 1, kBtnStart = 1u << 2, kBtnSelect = 1u << 3, kBtnR2 = 1u << 4,
                   kBtnL2 = 1u << 5, kBtnA = 1u << 8, kBtnB = 1u << 9;

enum class Mode : uint8_t { WAITING = 0, ACTIVE = 1, ESTOP = 2, READ_ONLY = 3 };

struct JointCommand
{
  std::array<float, kNumMotors> q{}, dq{}, kp{}, kd{}, tau{};
};

struct SupervisorParams
{
  bool allow_motion = false;     // false: never apply any stiffness or torque (READ_ONLY)
  double cmd_timeout = 0.1;      // s without /go1/low_cmd before ESTOP (the policy node publishes at 50 Hz)
  double state_timeout = 0.05;   // s without a robot packet before ESTOP
  double damping_kd = 2.0;       // N m s / rad in ESTOP
  double max_kp = 40.0;          // clamps on the forwarded command
  double max_kd = 5.0;
  double max_tau = 0.0;          // feed-forward torque limit (N m); the policies use none
  double max_tilt = 1.0;         // rad, |roll| or |pitch| while any kp > 0
  uint16_t estop_buttons = kBtnL2 | kBtnB;
};

class SafetySupervisor
{
public:
  explicit SafetySupervisor(const SupervisorParams & p) : p_(p), mode_(p.allow_motion ? Mode::WAITING : Mode::READ_ONLY) {}

  // Store the latest command (call from the subscription; the node serializes access).
  void on_command(const JointCommand & c, double now)
  {
    cmd_ = c;
    last_cmd_time_ = now;
    have_cmd_ = true;
  }

  // Latch ESTOP from outside (e.g. the SDK's PowerProtect).
  void trigger_estop(const std::string & reason)
  {
    if (mode_ == Mode::READ_ONLY) {
      return;
    }
    mode_ = Mode::ESTOP;
    reason_ = reason;
  }

  // One control tick: the robot's roll / pitch, the remote's button bits and whether the robot state is fresh.
  // Returns the command to send.
  JointCommand step(double now, double roll, double pitch, uint16_t buttons, bool state_fresh)
  {
    if (mode_ == Mode::READ_ONLY) {
      return JointCommand{};
    }
    const bool estop_pressed = (buttons & p_.estop_buttons) != 0;
    const bool cmd_fresh = have_cmd_ && (now - last_cmd_time_) <= p_.cmd_timeout;

    if (estop_pressed && mode_ != Mode::ESTOP) {
      trigger_estop("remote e-stop button");
    }
    if (mode_ == Mode::ACTIVE) {
      if (!cmd_fresh) {
        trigger_estop("command timeout");
      } else if (!state_fresh) {
        trigger_estop("robot state stale");
      } else if (!finite(cmd_)) {
        trigger_estop("non-finite command");
      } else if (stiff(cmd_) && (std::fabs(roll) > p_.max_tilt || std::fabs(pitch) > p_.max_tilt)) {
        trigger_estop("tilt limit");
      }
    } else if (mode_ == Mode::WAITING || mode_ == Mode::ESTOP) {
      // arming: a fresh zero-stiffness command, buttons released, robot state fresh
      if (cmd_fresh && !estop_pressed && state_fresh && finite(cmd_) && !stiff(cmd_)) {
        mode_ = Mode::ACTIVE;
        reason_.clear();
      }
    }

    switch (mode_) {
      case Mode::ACTIVE:
        return clamp(cmd_);
      case Mode::ESTOP:
        return damping();
      default:
        return JointCommand{};
    }
  }

  Mode mode() const {return mode_;}
  const std::string & reason() const {return reason_;}
  double cmd_age(double now) const {return have_cmd_ ? now - last_cmd_time_ : -1.0;}

  JointCommand clamp(const JointCommand & c) const
  {
    JointCommand o = c;
    for (int i = 0; i < kNumMotors; ++i) {
      const int t = i % 3;
      o.q[i] = static_cast<float>(std::clamp<double>(c.q[i], kQMin[t], kQMax[t]));
      o.kp[i] = static_cast<float>(std::clamp<double>(c.kp[i], 0.0, p_.max_kp));
      o.kd[i] = static_cast<float>(std::clamp<double>(c.kd[i], 0.0, p_.max_kd));
      o.tau[i] = static_cast<float>(std::clamp<double>(c.tau[i], -p_.max_tau, p_.max_tau));
    }
    return o;
  }

  JointCommand damping() const
  {
    JointCommand o{};
    o.kd.fill(static_cast<float>(p_.damping_kd));
    return o;
  }

private:
  static bool finite(const JointCommand & c)
  {
    for (int i = 0; i < kNumMotors; ++i) {
      if (!std::isfinite(c.q[i]) || !std::isfinite(c.dq[i]) || !std::isfinite(c.kp[i]) || !std::isfinite(c.kd[i]) ||
        !std::isfinite(c.tau[i]))
      {
        return false;
      }
    }
    return true;
  }

  static bool stiff(const JointCommand & c)
  {
    return std::any_of(c.kp.begin(), c.kp.end(), [](float k) {return k > 0.0f;});
  }

  SupervisorParams p_;
  Mode mode_;
  std::string reason_;
  JointCommand cmd_{};
  double last_cmd_time_ = 0.0;
  bool have_cmd_ = false;
};

}  // namespace go1_bridge
