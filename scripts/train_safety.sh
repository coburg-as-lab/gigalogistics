#!/bin/bash
# Safety fine-tunes of the final checkpoints (16:05 snapshot, tools/s{1,2,3}_{2d,25d}.sh): shield dropout
# to 3% with the static guard kept (--keep_static 1), adaptive collision/shield cost multiplier
# (--lag_target 0.5 collisions per robot-hour) and, from stage 2 on, the fault split of robot-robot
# collision costs. Each call trains one 110-minute chunk; calling it again continues the run from its
# model.pt (via --init, as the snapshot scripts did: step count and curricula restart, the multiplier
# "lagm" is carried over).
#
#   stage 1: from runs/v5_<mode>_final.pt                          entropy 0.003
#   stage 2: from runs/s1_<mode>/model.pt, --fault_split 1         entropy 0.003
#   stage 3: --fault_split 1, entropy 0.0005; 2.5d from runs/s1_25d/model.pt, 2d from runs/v5_2d_final.pt
#
# usage: scripts/train_safety.sh STAGE MODE [extra gigalog.train flags]
#   STAGE  1, 2 or 3
#   MODE   2d or 2.5d (fleets: 2d 7 AMRs + 6 forklifts, 2.5d 5 + 8, 4 people)
# Run folder runs/s<STAGE>_<2d|25d>, log appended to runs/s<STAGE>_<2d|25d>.log. Runs in the foreground;
# use `nohup scripts/train_safety.sh 1 2d &` to detach. Paths are relative to the repository root.
# Note: the snapshot's s3_2d.sh also set GIGALOG_LIB=build/gigalog_r3.so, which gigalog.train ignores (a
# run always loads its own snapshot of the current build), so it is not repeated here.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ $# -lt 2 ] || [ "$1" = -h ] || [ "$1" = --help ]; then sed -n '2,21p' "$0"; exit 0; fi
STAGE=$1; MODE=$2; shift 2
case "$MODE" in
  2d|0) M=0; TAG=2d; FLEET="--amr 7 --fork 6" ;;
  2.5d|25d|1) M=1; TAG=25d; FLEET="--amr 5 --fork 8" ;;
  *) echo "unknown mode: $MODE (2d or 2.5d)" >&2; exit 2 ;;
esac
case "$STAGE" in
  1) INIT=runs/v5_${TAG}_final.pt; ENT=0.003; FAULT="" ;;
  2) INIT=runs/s1_${TAG}/model.pt; ENT=0.003; FAULT="--fault_split 1" ;;
  3) if [ $TAG = 2d ]; then INIT=runs/v5_2d_final.pt; else INIT=runs/s1_25d/model.pt; fi; ENT=0.0005; FAULT="--fault_split 1" ;;
  *) echo "unknown stage: $STAGE (1, 2 or 3)" >&2; exit 2 ;;
esac
cd "$ROOT"
R=runs/s${STAGE}_${TAG}
if [ -f "$R/model.pt" ]; then INIT=$R/model.pt; fi
[ -f "$INIT" ] || { echo "missing: $INIT" >&2; exit 1; }
export OMP_WAIT_POLICY=PASSIVE
unset GIGALOG_LIB
${PYTHON:-python} -m gigalog.train --run "$R" --mode $M --envs 96 --horizon 64 --steps 400000000.0 --minutes 110.0 \
  --lr 0.0001 --gamma 0.99 --lam 0.95 --epochs 3 --minibatch 8192 --ent $ENT --clip 0.2 \
  --coll0 16.0 --wprog 0.2 --wped 0.3 --coll1 16.0 --ramp 0.6 --assist_lift 1 \
  --shield 1 --wshield 0.15 --shield_p0 0.03 --shield_p1 0.03 \
  --dock_r0 0.0 --dock_r1 0.0 --dock_h0 3.2 --dock_h1 3.2 --dock_shape 0.0 --dock_auto 0.0 --dock_auto_step 0.02 \
  --dock_u0 0.0 --dock_pre 0 --dock_spawn 0.0 --dock_disc 1.0 --dock_disc_r 2.5 --keep_static 1 --aux 0.0 \
  --mixed 0.15 --widle 0.01 --vwarm 5 --anchor 0.0 --threads 2 --seed 7 $FLEET --save_every 15 \
  --wpv 0.0 --wpv_ramp 0.0 --ped_obs 0 --ped_gov 0 --ped_gov_p0 1.0 --ped_gov_p1 1.0 --pv_stop 0.0 --ped 4 \
  $FAULT --lag_target 0.5 --lag_eta 0.15 --lag_max 6.0 --init "$INIT" "$@" >> "$R.log" 2>&1
