# Go1 low-level state as received from the robot (unitree_legged_sdk v3.8 LowState), published by go1_bridge.
# Every 12-element array is in the SDK's motor order:
#   FR_hip, FR_thigh, FR_calf, FL_hip, FL_thigh, FL_calf, RR_hip, RR_thigh, RR_calf, RL_hip, RL_thigh, RL_calf

uint8 MODE_WAITING = 0   # no command received yet: zero torque (limp)
uint8 MODE_ACTIVE = 1    # forwarding /go1/low_cmd (clamped)
uint8 MODE_ESTOP = 2     # latched damping (Kp = 0, Kd = damping_kd); see estop_reason
uint8 MODE_READ_ONLY = 3 # allow_motion is false: zero torque whatever is commanded

# remote_buttons bits (xKeySwitchUnion in unitree_legged_sdk/joystick.h)
uint16 BTN_R1 = 1
uint16 BTN_L1 = 2
uint16 BTN_START = 4
uint16 BTN_SELECT = 8
uint16 BTN_R2 = 16
uint16 BTN_L2 = 32
uint16 BTN_F1 = 64
uint16 BTN_F2 = 128
uint16 BTN_A = 256
uint16 BTN_B = 512
uint16 BTN_X = 1024
uint16 BTN_Y = 2048
uint16 BTN_UP = 4096
uint16 BTN_RIGHT = 8192
uint16 BTN_DOWN = 16384
uint16 BTN_LEFT = 32768

std_msgs/Header header
uint32 tick                  # motion-controller clock (us)
float32[12] q                # rad
float32[12] dq               # rad/s
float32[12] tau_est          # N m
int8[12] motor_temperature   # deg C
float32[4] imu_quaternion    # w, x, y, z (base orientation)
float32[3] imu_gyroscope     # rad/s, base frame
float32[3] imu_accelerometer # m/s^2, base frame
float32[3] imu_rpy           # rad
int16[4] foot_force          # FR, FL, RR, RL (raw sensor units)
uint16 remote_buttons
float32 remote_lx            # sticks in [-1, 1]
float32 remote_ly
float32 remote_rx
float32 remote_ry
uint8 battery_soc            # %

uint8 bridge_mode            # MODE_* above
string estop_reason          # why MODE_ESTOP latched ("" otherwise)
float32 cmd_age              # s since the last /go1/low_cmd (-1: none yet)
float32 state_age            # s since the last packet from the robot (-1: none yet)
uint64 udp_recv_count        # packets received from the robot so far
