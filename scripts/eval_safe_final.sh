#!/bin/bash
# Round-3 (safety without the shield) final eval, as the snapshot's tools/eval_r3_final.sh:
# for each mode, the policy with the shield off (static guard only, s<n>), shield off + people speed governor 2
# (g<n>), and shield on (p<n>); 16 held-out maps x E episodes (default 3), assist on. n = 3 for 2.5D, 1 for 2D.
#
# usage: scripts/eval_safe_final.sh [CKPT_25D] [CKPT_2D] [OUTDIR]
#   defaults: runs/r3_25d_safe.pt runs/r3_2d_safe.pt results/r3b ; env E (episodes), OBS2=1 (obs v2 checkpoints)
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
C25=${1:-runs/r3_25d_safe.pt}; C2=${2:-runs/r3_2d_safe.pt}; R=${3:-results/r3b}; E=${E:-3}; PY=${PYTHON:-python}
export OMP_WAIT_POLICY=PASSIVE GIGALOG_ASSIST=1 GIGALOG_SHIELD=1 GIGALOG_OBS2=${OBS2:-0}
mkdir -p "$R"
for m in 1 0; do
  C=$C25; n=3; if [ $m = 0 ]; then C=$C2; n=1; fi
  GIGALOG_STATIC_ONLY=1 $PY -m gigalog.eval --mode $m --ckpt "$C" --ctrls policy --maps 16 --episodes $E --threads 2 --out "$R/s$n.json" > "$R/s$n.out" 2>&1 &
  GIGALOG_STATIC_ONLY=1 GIGALOG_PED_GOV=2 $PY -m gigalog.eval --mode $m --ckpt "$C" --ctrls policy --maps 16 --episodes $E --threads 2 --out "$R/g$n.json" > "$R/g$n.out" 2>&1
  wait
  $PY -m gigalog.eval --mode $m --ckpt "$C" --ctrls policy --maps 16 --episodes $E --threads 4 --out "$R/p$n.json" > "$R/p$n.out" 2>&1
done
for f in s3 g3 p3 s1 g1 p1; do grep orders "$R/$f.out" | awk -v f=$f '{print f,$1,$4,$6,$10,$16,$18}'; done
