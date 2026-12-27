#!/usr/bin/env bash
# Batch 9 (the final configuration, arms trotnr*): for every final checkpoint evaluate at nominal
# physics (the training conditions), sweep fixed commands, record the video trajectory, record one episode at the
# physics rate (diag_hdot.py: the 200 Hz joint trace for the chatter table) and one for the energy by joint type
# (diag_power.py); then make the figures, the metrics and analysis tables and the video. No deploy export: trained
# without randomization.
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/isaaclab/bin/python
MJPY=~/miniconda3/envs/mjrender/bin/python
export OMNI_KIT_ACCEPT_EULA=YES BF_BATCH=9
ITERS=${1:-2500}; LAST=$((ITERS - 1)); mkdir -p logs/post
for d in logs/rsl_rl/bf_go1/*_{trotnrvanilla,trotnrbfpos,trotnrbfposvel}_s[0-9]; do
  ck=$d/model_${LAST}.pt; [ -f "$ck" ] || { echo "[skip] $d (no model_${LAST}.pt)"; continue; }
  name=${d##*/}; name=${name#*_*_}; arm=${name%%_*}
  case $arm in trotnrvanilla) T=TrotNR-Vanilla ;; trotnrbfpos) T=TrotNR-BfPos ;; trotnrbfposvel) T=TrotNR-BfPosVel ;; esac
  if [ ! -f results/eval/${name}_dr-off.json ]; then
    $PY -u rollout.py --task BF-Go1-${T}-v0 --checkpoint $ck --mode eval --dr off --headless > logs/post/${name}_eval_off.log 2>&1
    [ -f results/eval/${name}_dr-off.json ] && echo "eval $name OK" || echo "eval $name FAILED"
  fi
  if [ ! -f results/sweep/${name}.json ]; then
    $PY -u rollout.py --task BF-Go1-${T}-v0 --checkpoint $ck --mode sweep --headless > logs/post/${name}_sweep.log 2>&1
    [ -f results/sweep/${name}.json ] && echo "sweep $name OK" || echo "sweep $name FAILED"
  fi
  if [ ! -f results/video/${name}_traj.npz ]; then
    $PY -u rollout.py --task BF-Go1-${T}-Play-v0 --checkpoint $ck --mode record --headless > logs/post/${name}_record.log 2>&1
    [ -f results/video/${name}_traj.npz ] && echo "record $name OK" || echo "record $name FAILED"
  fi
  if [ ! -f results/hdot_diag/${name}.json ]; then
    $PY -u diag_hdot.py --task BF-Go1-${T}-v0 --checkpoint $ck --headless > logs/post/${name}_diag.log 2>&1
    [ -f results/hdot_diag/${name}.json ] && echo "diag $name OK" || echo "diag $name FAILED"
  fi
  if [ ! -f results/power_diag/${name}.json ]; then
    $PY -u diag_power.py --task BF-Go1-${T}-v0 --checkpoint $ck --headless > logs/post/${name}_power.log 2>&1
    [ -f results/power_diag/${name}.json ] && echo "power $name OK" || echo "power $name FAILED"
  fi
done
$PY plot_fig8.py
$PY summarize.py
$PY analyze.py
MUJOCO_GL=egl $MJPY make_video.py 2>&1 | grep -v "EGLError\|Exception ignored\|^Traceback\|^  File\|^    "
$MJPY plot_fig10.py
echo "POST DONE"
