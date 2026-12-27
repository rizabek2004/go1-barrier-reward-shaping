// ROS 2 <-> Unitree Go1 low-level bridge (unitree_legged_sdk v3.8, LOWLEVEL UDP to the motion controller).
//
// One real-time thread at loop_rate_hz (500 Hz) does: receive the robot state, run the SafetySupervisor on the latest
// /go1/low_cmd, apply the SDK's PositionLimit and PowerProtect, send. It publishes go1_msgs/LowState on /go1/low_state
// every publish_every_n ticks. ROS callbacks only store the latest command.
//
// The robot must be in low-level mode before this node starts (remote: L2+A, L2+A, L2+B, then L1+L2+START) and
// should hang in a harness for the first tests. allow_motion defaults to false: the node then only listens.

#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include "go1_bridge/safety_supervisor.hpp"
#include "go1_msgs/msg/low_cmd.hpp"
#include "go1_msgs/msg/low_state.hpp"
#include "rclcpp/rclcpp.hpp"
#include "unitree_legged_sdk/joystick.h"
#include "unitree_legged_sdk/unitree_legged_sdk.h"

namespace go1_bridge
{

namespace sdk = UNITREE_LEGGED_SDK;

static double now_s()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class Go1BridgeNode : public rclcpp::Node
{
public:
  Go1BridgeNode()
  : Node("go1_bridge"),
    robot_ip_(declare_parameter<std::string>("robot_ip", "192.168.123.10")),
    robot_port_(declare_parameter<int>("robot_port", 8007)),
    local_port_(declare_parameter<int>("local_port", 8090)),
    rate_hz_(declare_parameter<double>("loop_rate_hz", 500.0)),
    publish_every_n_(declare_parameter<int>("publish_every_n", 1)),
    power_level_(declare_parameter<int>("power_protect_level", 9)),
    use_rt_(declare_parameter<bool>("realtime_priority", true)),
    supervisor_(read_supervisor_params()),
    safe_(sdk::LeggedType::Go1),
    udp_(sdk::LOWLEVEL, static_cast<uint16_t>(local_port_), robot_ip_.c_str(), static_cast<uint16_t>(robot_port_))
  {
    udp_.InitCmdData(cmd_);
    state_pub_ = create_publisher<go1_msgs::msg::LowState>("/go1/low_state", rclcpp::SensorDataQoS());
    cmd_sub_ = create_subscription<go1_msgs::msg::LowCmd>(
      "/go1/low_cmd", rclcpp::SensorDataQoS(), [this](go1_msgs::msg::LowCmd::ConstSharedPtr m) {on_cmd(*m);});
    RCLCPP_INFO(
      get_logger(), "Go1 low-level bridge: %s:%d (local port %d), %.0f Hz, allow_motion=%s, power level %d",
      robot_ip_.c_str(), robot_port_, local_port_, rate_hz_, params_.allow_motion ? "TRUE" : "false", power_level_);
    if (params_.allow_motion) {
      RCLCPP_WARN(get_logger(), "allow_motion is TRUE: commands with stiffness will move the robot. E-stop: L2 or B.");
    }
    running_ = true;
    loop_thread_ = std::thread([this] {loop();});
  }

  ~Go1BridgeNode() override
  {
    running_ = false;
    if (loop_thread_.joinable()) {
      loop_thread_.join();
    }
  }

private:
  SupervisorParams read_supervisor_params()
  {
    SupervisorParams p;
    p.allow_motion = declare_parameter<bool>("allow_motion", false);
    p.cmd_timeout = declare_parameter<double>("cmd_timeout", 0.1);
    p.state_timeout = declare_parameter<double>("state_timeout", 0.05);
    p.damping_kd = declare_parameter<double>("damping_kd", 2.0);
    p.max_kp = declare_parameter<double>("max_kp", 40.0);
    p.max_kd = declare_parameter<double>("max_kd", 5.0);
    p.max_tau = declare_parameter<double>("max_tau", 0.0);
    p.max_tilt = declare_parameter<double>("max_tilt", 1.0);
    p.estop_buttons = static_cast<uint16_t>(declare_parameter<int>("estop_buttons", kBtnL2 | kBtnB));
    params_ = p;
    return p;
  }

  void on_cmd(const go1_msgs::msg::LowCmd & m)
  {
    JointCommand c;
    for (int i = 0; i < kNumMotors; ++i) {
      c.q[i] = m.q[i];
      c.dq[i] = m.dq[i];
      c.kp[i] = m.kp[i];
      c.kd[i] = m.kd[i];
      c.tau[i] = m.tau[i];
    }
    std::lock_guard<std::mutex> lk(mtx_);
    supervisor_.on_command(c, now_s());
  }

  void set_realtime()
  {
    if (!use_rt_) {
      return;
    }
    sched_param sp{};
    sp.sched_priority = 80;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0) {
      RCLCPP_WARN(
        get_logger(), "No real-time priority for the control thread (run with CAP_SYS_NICE or as root for less "
        "jitter); continuing at normal priority.");
    }
  }

  void loop()
  {
    set_realtime();
    const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(1.0 / rate_hz_));
    auto next = std::chrono::steady_clock::now();
    uint32_t last_tick = 0;
    double last_rx = -1.0;
    uint64_t rx_count = 0, n = 0;
    Mode last_mode = supervisor_.mode();
    while (running_ && rclcpp::ok()) {
      next += period;
      udp_.Recv();
      udp_.GetRecv(state_);
      const double t = now_s();
      if (state_.tick != last_tick) {  // a new packet (the controller's clock advances with every state it sends)
        last_tick = state_.tick;
        last_rx = t;
        ++rx_count;
      }
      const bool fresh = last_rx >= 0.0 && (t - last_rx) <= params_.state_timeout;
      xRockerBtnDataStruct remote{};
      std::memcpy(&remote, state_.wirelessRemote.data(), sizeof(remote));

      JointCommand out;
      {
        std::lock_guard<std::mutex> lk(mtx_);
        out = supervisor_.step(t, state_.imu.rpy[0], state_.imu.rpy[1], remote.btn.value, fresh);
        write_cmd(out);
        if (supervisor_.mode() == Mode::ACTIVE) {
          safe_.PositionLimit(cmd_);
          if (safe_.PowerProtect(cmd_, state_, power_level_) < 0) {
            supervisor_.trigger_estop("SDK power protection");
            write_cmd(supervisor_.damping());
          }
        }
      }
      udp_.SetSend(cmd_);
      udp_.Send();

      const Mode mode = supervisor_.mode();
      if (mode != last_mode) {
        if (mode == Mode::ESTOP) {
          RCLCPP_ERROR(get_logger(), "E-STOP (damping): %s", supervisor_.reason().c_str());
        } else {
          RCLCPP_INFO(get_logger(), "bridge mode %d -> %d", static_cast<int>(last_mode), static_cast<int>(mode));
        }
        last_mode = mode;
      }
      if (++n % static_cast<uint64_t>(std::max(1, publish_every_n_)) == 0) {
        publish(remote, t, last_rx, rx_count);
      }
      std::this_thread::sleep_until(next);
      if (std::chrono::steady_clock::now() > next + 5 * period) {  // fell far behind (suspend, debugger): resync
        next = std::chrono::steady_clock::now();
      }
    }
    // leaving: the motors keep their last command, so end in damping (or zero torque in read-only mode)
    {
      std::lock_guard<std::mutex> lk(mtx_);
      write_cmd(params_.allow_motion ? supervisor_.damping() : JointCommand{});
    }
    for (int i = 0; i < 100; ++i) {
      udp_.SetSend(cmd_);
      udp_.Send();
      std::this_thread::sleep_for(period);
    }
  }

  void write_cmd(const JointCommand & c)
  {
    for (int i = 0; i < kNumMotors; ++i) {
      cmd_.motorCmd[i].q = c.q[i];
      cmd_.motorCmd[i].dq = c.dq[i];
      cmd_.motorCmd[i].Kp = c.kp[i];
      cmd_.motorCmd[i].Kd = c.kd[i];
      cmd_.motorCmd[i].tau = c.tau[i];
    }
  }

  void publish(const xRockerBtnDataStruct & remote, double t, double last_rx, uint64_t rx_count)
  {
    go1_msgs::msg::LowState m;
    m.header.stamp = now();
    m.header.frame_id = "trunk";
    m.tick = state_.tick;
    for (int i = 0; i < kNumMotors; ++i) {
      m.q[i] = state_.motorState[i].q;
      m.dq[i] = state_.motorState[i].dq;
      m.tau_est[i] = state_.motorState[i].tauEst;
      m.motor_temperature[i] = state_.motorState[i].temperature;
    }
    for (int i = 0; i < 4; ++i) {
      m.imu_quaternion[i] = state_.imu.quaternion[i];
      m.foot_force[i] = state_.footForce[i];
    }
    for (int i = 0; i < 3; ++i) {
      m.imu_gyroscope[i] = state_.imu.gyroscope[i];
      m.imu_accelerometer[i] = state_.imu.accelerometer[i];
      m.imu_rpy[i] = state_.imu.rpy[i];
    }
    m.remote_buttons = remote.btn.value;
    m.remote_lx = remote.lx;
    m.remote_ly = remote.ly;
    m.remote_rx = remote.rx;
    m.remote_ry = remote.ry;
    m.battery_soc = state_.bms.SOC;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      m.bridge_mode = static_cast<uint8_t>(supervisor_.mode());
      m.estop_reason = supervisor_.reason();
      m.cmd_age = static_cast<float>(supervisor_.cmd_age(t));
    }
    m.state_age = last_rx >= 0.0 ? static_cast<float>(t - last_rx) : -1.0f;
    m.udp_recv_count = rx_count;
    state_pub_->publish(m);
  }

  const std::string robot_ip_;
  const int robot_port_, local_port_;
  const double rate_hz_;
  const int publish_every_n_, power_level_;
  const bool use_rt_;
  SupervisorParams params_;
  SafetySupervisor supervisor_;
  sdk::Safety safe_;
  sdk::UDP udp_;
  sdk::LowCmd cmd_ = {};
  sdk::LowState state_ = {};
  std::mutex mtx_;
  std::atomic<bool> running_{false};
  std::thread loop_thread_;
  rclcpp::Publisher<go1_msgs::msg::LowState>::SharedPtr state_pub_;
  rclcpp::Subscription<go1_msgs::msg::LowCmd>::SharedPtr cmd_sub_;
};

}  // namespace go1_bridge

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<go1_bridge::Go1BridgeNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
