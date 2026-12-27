# Per-motor PD command for go1_bridge, SDK motor order (see LowState.msg). The robot's motor drivers apply
#   tau = kp (q - q_measured) + kd (dq - dq_measured) + tau
# go1_bridge clamps q to the SDK's joint limits, kp / kd / tau to its parameters, and applies power protection.
std_msgs/Header header
float32[12] q
float32[12] dq
float32[12] kp
float32[12] kd
float32[12] tau
