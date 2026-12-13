#!/bin/bash
# Shield-off evaluation of one checkpoint: no people/vehicle shield, rack/obstacle guard only (static-only,
# with its exact one-step check), load-handling assist on; the policy only. From the 16:05 snapshot's
# tools/eval_safe.sh (GIGALOG_ASSIST=1 GIGALOG_SHIELD=1 GIGALOG_STATIC_ONLY=1), with the equivalent flags.
#
# usage: scripts/eval_safe.sh CKPT MODE OUT [EPISODES [MAPS [extra gigalog.eval flags]]]
#   CKPT      checkpoint (.pt)
#   MODE      0 / 2d or 1 / 2.5d
#   OUT       output prefix: writes OUT.json and the printed table to OUT.out
#   EPISODES  episodes per map (default 2); MAPS held-out maps per family (default 16)
#   extra     e.g. --temperature 0.7 --caution 0.3 --fault-split
# Relative paths are resolved from the repository root. One thread.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ $# -lt 3 ] || [ "$1" = -h ] || [ "$1" = --help ]; then sed -n '2,12p' "$0"; exit 0; fi
CKPT=$1; MODE=$2; OUT=$3; EPS=${4:-2}; MAPS=${5:-16}
shift $(( $# < 5 ? $# : 5 ))
cd "$ROOT"
mkdir -p "$(dirname "$OUT")"
export OMP_WAIT_POLICY=PASSIVE
${PYTHON:-python} -m gigalog.eval --mode "$MODE" --ckpt "$CKPT" --ctrls policy --maps "$MAPS" --episodes "$EPS" \
  --threads 1 --assist --shield --static-only --out "$OUT.json" "$@" > "$OUT.out" 2>&1
