#!/usr/bin/env bash
# End-to-end check in the MuJoCo stand-in: sim_bridge + policy_node + the scripted remote session (sim_scenario).
# ros2 launch does not return the scenario's exit code, so this script judges the run by its report.
# Usage: tools/run_sim_test.sh [policy] [extra launch args...]   e.g. tools/run_sim_test.sh trotdrvanilla_s1 action_delay_ms:=20
set -u
WS="$(cd "$(dirname "$0")/.." && pwd)"
POLICY=${1:-trotdrbfposvel_s1}; shift || true
LOG_DIR=${LOG_DIR:-$HOME/go1_logs/sim}; mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/sim_test_${POLICY}_$(date +%Y%m%d_%H%M%S).log"
set +u; source /opt/ros/humble/setup.bash; source "$WS/install/setup.bash"; set -u
timeout 240 ros2 launch go1_policy sim.launch.py scenario:=true viewer:=false policy:=$POLICY "$@" > "$LOG" 2>&1
grep -E "\[(PASS|FAIL)\]|SCENARIO|states seen|Traceback|Error" "$LOG" | sed -E 's/^\[[^]]*\] \[[A-Z]+\] \[[0-9.]+\] \[[a-z0-9_]+\]: //'
echo "log: $LOG"
grep -q "SCENARIO PASSED" "$LOG"
