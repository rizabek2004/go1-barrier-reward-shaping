#!/usr/bin/env bash
# Batch 9 (the final configuration): the three arms (vanilla, + joint-angle barrier, + joint-angle and joint-velocity
# barriers; tasks BF-Go1-TrotNR-{Vanilla,BfPos,BfPosVel}-v0) x seeds 1-3, 2500 iterations each, two runs at a time (three
# do not fit in the RTX 2080 Ti's 11 GB), then post_all9.sh (evaluations, figures, tables, video) and the 4096-episode
# fall check (diag_falls.py) of every policy. Skips runs whose model_2499.pt exists. Two runs sharing the GPU take
# about 2.2 h; all nine about 10 h.
# Usage: ./run_batch9.sh [iterations]   (default 2500)
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/isaaclab/bin/python
export OMNI_KIT_ACCEPT_EULA=YES BF_BATCH=9
ITERS=${1:-2500}; LAST=$((ITERS - 1))
mkdir -p logs/stdout
run() {
  local arm=$1 seed=$2 name
  name=trotnr$(echo $arm | tr A-Z a-z)_s$seed
  if ls logs/rsl_rl/bf_go1/*_${name}/model_${LAST}.pt >/dev/null 2>&1; then echo "[skip] $name"; return; fi
  echo "[$(date '+%F %T')] start $name"
  $PY -u train.py --task BF-Go1-TrotNR-${arm}-v0 --headless --seed $seed --max_iterations $ITERS > logs/stdout/${name}.log 2>&1
  if ls logs/rsl_rl/bf_go1/*_${name}/model_${LAST}.pt >/dev/null 2>&1; then echo "[$(date '+%F %T')] end $name OK"
  else echo "[$(date '+%F %T')] end $name FAILED"; fi
}
( run Vanilla 1; run BfPosVel 1; run BfPos 2; run Vanilla 3; run BfPosVel 3 ) &
sleep 90  # stagger the Isaac Sim start-ups
( run BfPos 1; run Vanilla 2; run BfPosVel 2; run BfPos 3 ) &
wait
./post_all9.sh $ITERS > logs/post_all9.log 2>&1
for seed in 1 2 3; do
  for pair in trotnrvanilla:TrotNR-Vanilla trotnrbfpos:TrotNR-BfPos trotnrbfposvel:TrotNR-BfPosVel; do
    r=${pair%%:*}_s$seed; T=${pair##*:}
    ck=$(ls logs/rsl_rl/bf_go1/*_$r/model_${LAST}.pt 2>/dev/null | tail -1); [ -n "$ck" ] || continue
    [ -f results/fall_diag/$r.json ] && continue
    $PY -u diag_falls.py --task BF-Go1-$T-v0 --checkpoint $ck --num_envs 4096 --headless > logs/fall_diag_$r.log 2>&1
  done
done
python3 fall_summary.py --pre trotnr
echo "[$(date '+%F %T')] BATCH9 DONE"
