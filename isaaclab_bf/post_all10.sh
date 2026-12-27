#!/usr/bin/env bash
# Batch 10 (sim-to-real: batch 9 + walk-these-ways' domain randomization, arms trotdr*), results in results_sim_to_real/.
# For every final checkpoint: evaluate at nominal physics and under the training randomization, sweep fixed commands,
# record the video trajectory, the 200 Hz joint trace (diag_hdot.py), the energy by joint type (diag_power.py), the
# 4096-episode fall check (diag_falls.py) and the deployment export (policy.pt / policy.onnx / deploy_config.yaml);
# then the figures, the metrics and analysis tables, the fall table and the video. The diagnostics run at nominal
# physics (bf_go1.set_nominal) with the trained 30 ms lag kept.
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/isaaclab/bin/python
MJPY=~/miniconda3/envs/mjrender/bin/python
export OMNI_KIT_ACCEPT_EULA=YES BF_BATCH=10 BF_RESULTS=$PWD/results_sim_to_real
R=$BF_RESULTS
ITERS=${1:-2500}; LAST=$((ITERS - 1)); mkdir -p logs/post10 $R
step() {  # step <output file> <label> <command...>
  local out=$1 label=$2; shift 2
  [ -e "$out" ] && return
  "$@" > logs/post10/${label}.log 2>&1
  [ -e "$out" ] && echo "[$(date '+%T')] $label OK" || echo "[$(date '+%T')] $label FAILED"
}
for d in logs/rsl_rl/bf_go1/*_{trotdrvanilla,trotdrbfpos,trotdrbfposvel}_s[0-9]; do
  ck=$d/model_${LAST}.pt; [ -f "$ck" ] || { echo "[skip] $d (no model_${LAST}.pt)"; continue; }
  name=${d##*/}; name=${name#*_*_}; arm=${name%%_*}
  case $arm in trotdrvanilla) T=TrotDR-Vanilla ;; trotdrbfpos) T=TrotDR-BfPos ;; trotdrbfposvel) T=TrotDR-BfPosVel ;; esac
  step $R/eval/${name}_dr-off.json ${name}_eval_off $PY -u rollout.py --task BF-Go1-$T-v0 --checkpoint $ck --mode eval --dr off --headless
  step $R/eval/${name}_dr-on.json ${name}_eval_on $PY -u rollout.py --task BF-Go1-$T-v0 --checkpoint $ck --mode eval --dr on --headless
  step $R/sweep/${name}.json ${name}_sweep $PY -u rollout.py --task BF-Go1-$T-v0 --checkpoint $ck --mode sweep --headless
  step $R/video/${name}_traj.npz ${name}_record $PY -u rollout.py --task BF-Go1-$T-Play-v0 --checkpoint $ck --mode record --headless
  step $R/hdot_diag/${name}.json ${name}_diag $PY -u diag_hdot.py --task BF-Go1-$T-v0 --checkpoint $ck --headless
  step $R/power_diag/${name}.json ${name}_power $PY -u diag_power.py --task BF-Go1-$T-v0 --checkpoint $ck --headless
  step $R/fall_diag/${name}.json ${name}_falls $PY -u diag_falls.py --task BF-Go1-$T-v0 --checkpoint $ck --num_envs 4096 --headless
  step $R/deploy/${name}/deploy_config.yaml ${name}_export $PY -u rollout.py --task BF-Go1-$T-v0 --checkpoint $ck --mode export --dr off --headless
done
$PY plot_fig8.py
$PY summarize.py
$PY analyze.py
python3 fall_summary.py --pre trotdr > $R/fall_summary.md
MUJOCO_GL=egl $MJPY make_video.py 2>&1 | grep -v "EGLError\|Exception ignored\|^Traceback\|^  File\|^    "
$MJPY plot_fig10.py
echo "POST10 DONE"
