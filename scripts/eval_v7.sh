#!/bin/bash
# Results set v7: the v7 checkpoints and the older ones on identical seeded samples, plus the baselines, all on the
# 16 held-out maps per family with the assist on. Rows run J at a time, one thread each (about 40 min on 4 CPUs).
#
#   <ckpt>_on   shield on          <ckpt>_off   shield off (static guard only)     <ckpt>_gov   off + people governor 2
#   baselines_<mode>_{default,tuned}   scripted controllers with their own safety stack
#
# The new rows and the baselines use guard v2 (--guard-twist). The v5/r3 rows run as they were released (without it).
#
# usage: scripts/eval_v7.sh [OUTDIR]     env: E episodes (4), J parallel rows (4), SEED (0), ROWS regex filter
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export R=${1:-results/v7} E=${E:-4} SEED=${SEED:-0} PY=${PYTHON:-python} OMP_WAIT_POLICY=PASSIVE
unset GIGALOG_LIB
mkdir -p "$R"

row() { # NAME flags...
  local name=$1
  shift
  $PY -m gigalog.eval --assist --shield --maps 16 --episodes "$E" --seed "$SEED" --threads 1 \
    --out "$R/$name.json" "$@" > "$R/$name.out" 2>&1 || { echo "FAILED $name, see $R/$name.out"; return 1; }
  echo "done $name"
}
export -f row

TW=--guard-twist OFF=--static-only GOV="--static-only --ped-gov 2" TUNED="--baseline-params results/tuned_params.json"
rows() {
  local m c
  for m in 2d 25d; do
    c="--mode ${m/25d/2.5d} --ctrls policy --ckpt runs"
    echo "v7_${m}_on $c/v7_${m}_shield.pt $TW"
    echo "v7_${m}_off $c/v7_${m}_safe.pt $TW $OFF"
    echo "v7_${m}_gov $c/v7_${m}_safe.pt $TW $GOV"
    echo "v5_${m}_on $c/v5_${m}_final.pt"
  done
  echo "r3_2d_off --mode 2d --ctrls policy --ckpt runs/r3b_2d_safe.pt $OFF"
  echo "r3_25d_off --mode 2.5d --ctrls policy --ckpt runs/r3_25d_safe.pt $OFF"
  for m in 2d 25d; do
    c="--mode ${m/25d/2.5d} --ctrls safety,dwb,fleet,fleet2 $TW"
    echo "baselines_${m}_default $c"
    echo "baselines_${m}_tuned $c $TUNED"
  done
}
rows | grep -E "${ROWS:-.}" | xargs -P "${J:-4}" -L 1 bash -c 'row "$@"' _
