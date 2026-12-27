#!/usr/bin/env bash
# Batch 9: continue vanilla seed 1 from its 2500-iteration checkpoint to 5000 iterations (the paper's Fig. 9 compares a
# vanilla policy trained for 5k iterations with the barrier policy trained for 2.5k), then evaluate it (1024 envs,
# sweep, 4096-episode fall check), record the video run and make the side-by-side video and Fig. 10 against the two
# barrier policies of batch 9's video (angles seed 2, angles + velocities seed 3, 2500 iterations) in results/vanilla5k/.
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/isaaclab/bin/python
MJPY=~/miniconda3/envs/mjrender/bin/python
export OMNI_KIT_ACCEPT_EULA=YES BF_BATCH=9
SRC=2026-10-17_00-37-21_trotnrvanilla_s1
R=trotnrvanilla5k_s1
POS=trotnrbfpos_s2; PV=trotnrbfposvel_s3
mkdir -p logs/stdout logs/post results/vanilla5k
echo "[$(date '+%F %T')] train $R: resume $SRC/model_2499.pt for 2501 iterations (to model_4999)"
$PY -u train.py --task BF-Go1-TrotNR-Vanilla-v0 --headless --seed 1 --max_iterations 2501 --resume --load_run $SRC \
  --checkpoint model_2499.pt --run_name $R > logs/stdout/$R.log 2>&1
D=$(ls -d logs/rsl_rl/bf_go1/*_$R 2>/dev/null | tail -1); CK=$D/model_4999.pt
[ -f "$CK" ] || { echo "[$(date '+%F %T')] no $CK"; exit 1; }
echo "[$(date '+%F %T')] trained: $CK"
$PY -u rollout.py --task BF-Go1-TrotNR-Vanilla-v0 --checkpoint $CK --mode eval --dr off --headless > logs/post/${R}_eval_off.log 2>&1
$PY -u rollout.py --task BF-Go1-TrotNR-Vanilla-v0 --checkpoint $CK --mode sweep --headless > logs/post/${R}_sweep.log 2>&1
$PY -u rollout.py --task BF-Go1-TrotNR-Vanilla-Play-v0 --checkpoint $CK --mode record --headless > logs/post/${R}_record.log 2>&1
$PY -u diag_falls.py --task BF-Go1-TrotNR-Vanilla-v0 --checkpoint $CK --num_envs 4096 --headless > logs/fall_diag_$R.log 2>&1
echo "[$(date '+%F %T')] evaluated: $(ls results/eval/${R}_dr-off.json results/video/${R}_traj.npz results/fall_diag/$R.json 2>/dev/null | tr '\n' ' ')"
MUJOCO_GL=egl $MJPY make_video.py --trotnrvanilla $R --trotnrbfpos $POS --trotnrbfposvel $PV --out_dir results/vanilla5k \
  > logs/post/${R}_video.log 2>&1
# plot_fig10.py writes results/fig10_*: move its output to results/vanilla5k, then redraw batch 9's own figure
$MJPY plot_fig10.py --trotnrvanilla $R --trotnrbfpos $POS --trotnrbfposvel $PV > logs/post/${R}_fig10.log 2>&1
for f in fig10_actions.png fig10_actions.pdf fig10_action_stats.md; do
  [ -f results/$f ] && mv results/$f results/vanilla5k/$f
done
$MJPY plot_fig10.py >> logs/post/${R}_fig10.log 2>&1
echo "[$(date '+%F %T')] VANILLA5K DONE: $(ls results/vanilla5k | tr '\n' ' ')"
