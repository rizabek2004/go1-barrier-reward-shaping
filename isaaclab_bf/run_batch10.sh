#!/usr/bin/env bash
# Batch 10 (sim-to-real): the three batch-9 arms (vanilla, + joint-angle barrier, + joint-angle and joint-velocity
# barriers) retrained with walk-these-ways' domain randomization (tasks BF-Go1-TrotDR-{Vanilla,BfPos,BfPosVel}-v0,
# bf_go1/env_cfg.py batch 10), seed 1, 2500 iterations each, two at a time; vanilla is then continued to 5000 iterations
# (as batch 9's results/vanilla5k). Then post_all10.sh and the 5k-vanilla comparison, all in results_sim_to_real/.
# Usage: ./run_batch10.sh
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/isaaclab/bin/python
MJPY=~/miniconda3/envs/mjrender/bin/python
export OMNI_KIT_ACCEPT_EULA=YES BF_BATCH=10 BF_RESULTS=$PWD/results_sim_to_real
R=$BF_RESULTS
mkdir -p logs/stdout logs/post10 $R
run() {
  local arm=$1 seed=$2 name
  name=trotdr$(echo $arm | tr A-Z a-z)_s$seed
  if ls logs/rsl_rl/bf_go1/*_${name}/model_2499.pt >/dev/null 2>&1; then echo "[skip] $name"; return; fi
  echo "[$(date '+%F %T')] start $name"
  $PY -u train.py --task BF-Go1-TrotDR-${arm}-v0 --headless --seed $seed --max_iterations 2500 > logs/stdout/${name}.log 2>&1
  if ls logs/rsl_rl/bf_go1/*_${name}/model_2499.pt >/dev/null 2>&1; then echo "[$(date '+%F %T')] end $name OK"
  else echo "[$(date '+%F %T')] end $name FAILED"; fi
}
V5=trotdrvanilla5k_s1
run5k() {
  if ls logs/rsl_rl/bf_go1/*_${V5}/model_4999.pt >/dev/null 2>&1; then echo "[skip] $V5"; return; fi
  local src; src=$(ls -d logs/rsl_rl/bf_go1/*_trotdrvanilla_s1 2>/dev/null | tail -1)
  [ -f "$src/model_2499.pt" ] || { echo "[$(date '+%F %T')] $V5: no vanilla checkpoint"; return; }
  echo "[$(date '+%F %T')] start $V5 (resume ${src##*/}/model_2499.pt)"
  $PY -u train.py --task BF-Go1-TrotDR-Vanilla-v0 --headless --seed 1 --max_iterations 2501 --resume --load_run ${src##*/} \
    --checkpoint model_2499.pt --run_name $V5 > logs/stdout/$V5.log 2>&1
  ls logs/rsl_rl/bf_go1/*_${V5}/model_4999.pt >/dev/null 2>&1 && echo "[$(date '+%F %T')] end $V5 OK" || echo "[$(date '+%F %T')] end $V5 FAILED"
}
# the three 2500-iteration policies first (two share the GPU at ~3.2 s/it, ~2.2 h; one alone ~1.45 s/it, ~1 h), then
# the 5k vanilla trains while post_all10.sh evaluates them (a training and an evaluation fit in the 11 GB together)
run Vanilla 1 &
sleep 90  # stagger the Isaac Sim start-ups
run BfPos 1 &
wait
run BfPosVel 1
run5k &
sleep 90
./post_all10.sh 2500 > logs/post_all10.log 2>&1
wait

# the 5000-iteration vanilla against the two 2500-iteration barrier policies (as results/vanilla5k)
CK=$(ls logs/rsl_rl/bf_go1/*_${V5}/model_4999.pt 2>/dev/null | tail -1)
if [ -n "$CK" ]; then
  O=$R/vanilla5k; mkdir -p $O
  for m in off on; do
    [ -f $R/eval/${V5}_dr-$m.json ] || $PY -u rollout.py --task BF-Go1-TrotDR-Vanilla-v0 --checkpoint $CK --mode eval --dr $m --headless > logs/post10/${V5}_eval_$m.log 2>&1
  done
  [ -f $R/sweep/$V5.json ] || $PY -u rollout.py --task BF-Go1-TrotDR-Vanilla-v0 --checkpoint $CK --mode sweep --headless > logs/post10/${V5}_sweep.log 2>&1
  [ -f $R/video/${V5}_traj.npz ] || $PY -u rollout.py --task BF-Go1-TrotDR-Vanilla-Play-v0 --checkpoint $CK --mode record --headless > logs/post10/${V5}_record.log 2>&1
  [ -f $R/fall_diag/$V5.json ] || $PY -u diag_falls.py --task BF-Go1-TrotDR-Vanilla-v0 --checkpoint $CK --num_envs 4096 --headless > logs/post10/${V5}_falls.log 2>&1
  MUJOCO_GL=egl $MJPY make_video.py --trotdrvanilla $V5 --trotdrbfpos trotdrbfpos_s1 --trotdrbfposvel trotdrbfposvel_s1 --out_dir $O \
    > logs/post10/${V5}_video.log 2>&1
  # plot_fig10.py writes $R/fig10_*: move its output to vanilla5k/, then redraw the batch's own figure
  $MJPY plot_fig10.py --trotdrvanilla $V5 --trotdrbfpos trotdrbfpos_s1 --trotdrbfposvel trotdrbfposvel_s1 > logs/post10/${V5}_fig10.log 2>&1
  for f in fig10_actions.png fig10_actions.pdf fig10_action_stats.md; do [ -f $R/$f ] && mv $R/$f $O/$f; done
  $MJPY plot_fig10.py >> logs/post10/${V5}_fig10.log 2>&1
fi
echo "[$(date '+%F %T')] BATCH10 DONE"
