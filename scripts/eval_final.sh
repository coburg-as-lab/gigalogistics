#!/bin/bash
# Final evaluation set (the published numbers, results/v6): policy shield on 16 maps x 4 episodes,
# policy shield off (rack guard only) and shield off + people speed governor 16 x 2, baselines with
# default parameters 16 x 1 and with tuned parameters 16 x 2.
# Generalised from the snapshot's tools/eval_v5b_all.sh; the eval commands and flags are unchanged.
#
# usage: scripts/eval_final.sh [options]
#   -o, --out DIR          results directory            (default results/v6; env RESULTS)
#   --ckpt-2d PATH         2D checkpoint (mode 0)       (default runs/v5_2d_final.pt; env CKPT_2D)
#   --ckpt-25d PATH        2.5D checkpoint (mode 1)     (default runs/v5_25d_final.pt; env CKPT_25D)
#   --blparams PATH        tuned baseline parameters    (default results/tuned_params.json; env BLPARAMS)
#   -t, --threads N        threads per eval             (default 4; env T)
#   --no-gov               skip the people-governor runs (env GOV=0)
#   --copy-to DIR          copy the *.json/*.out files there afterwards (env COPY_TO)
#   --smoke                quick check: 2 maps x 1 episode everywhere (env SMOKE=1); numbers NOT comparable
# Relative paths are resolved from the repository root (the script cd's there; paths are passed to
# gigalog.eval as given, so the "ckpt" field in the JSONs matches the published files).
# A full run takes about an hour on 4 threads.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
R=${RESULTS:-results/v6}; C2D=${CKPT_2D:-runs/v5_2d_final.pt}; C25D=${CKPT_25D:-runs/v5_25d_final.pt}
BLP=${BLPARAMS:-results/tuned_params.json}; T=${T:-4}; GOV=${GOV:-1}; COPY_TO=${COPY_TO:-}; SMOKE=${SMOKE:-0}
PY=${PYTHON:-python}
while [ $# -gt 0 ]; do
  case "$1" in
    -o|--out) R=$2; shift 2 ;;
    --ckpt-2d) C2D=$2; shift 2 ;;
    --ckpt-25d) C25D=$2; shift 2 ;;
    --blparams) BLP=$2; shift 2 ;;
    -t|--threads) T=$2; shift 2 ;;
    --no-gov) GOV=0; shift ;;
    --copy-to) COPY_TO=$2; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
cd "$ROOT"
for f in "$C2D" "$C25D" "$BLP"; do [ -f "$f" ] || { echo "missing: $f" >&2; exit 1; }; done
mkdir -p "$R"
export OMP_WAIT_POLICY=PASSIVE GIGALOG_ASSIST=1 GIGALOG_SHIELD=1
unset GIGALOG_LIB GIGALOG_BLPARAMS GIGALOG_STATIC_ONLY GIGALOG_PED_GOV
# maps/episodes per run type: policy, shield off (static/governor), default baselines, tuned baselines
if [ "$SMOKE" = 1 ]; then M="--maps 2"; EP=1; ES=1; EB="--maps 2"; ET=1; else M="--maps 16"; EP=4; ES=2; EB=""; ET=2; fi
set -x
$PY -m gigalog.eval --mode 1 --ckpt "$C25D" --ctrls policy $M --episodes $EP --threads $T --out "$R/phase3_policy.json" > "$R/p3.out" 2>&1
$PY -m gigalog.eval --mode 0 --ckpt "$C2D" --ctrls policy $M --episodes $EP --threads $T --out "$R/phase1_policy.json" > "$R/p1.out" 2>&1
GIGALOG_STATIC_ONLY=1 $PY -m gigalog.eval --mode 1 --ckpt "$C25D" --ctrls policy $M --episodes $ES --threads $T --out "$R/p3_static.json" > "$R/s3.out" 2>&1
GIGALOG_STATIC_ONLY=1 $PY -m gigalog.eval --mode 0 --ckpt "$C2D" --ctrls policy $M --episodes $ES --threads $T --out "$R/p1_static.json" > "$R/s1.out" 2>&1
if [ "$GOV" = 1 ]; then
  # People speed governor with the shield off (same commands as the snapshot's tools/eval_v6_all.sh).
  GIGALOG_STATIC_ONLY=1 GIGALOG_PED_GOV=2 $PY -m gigalog.eval --mode 1 --ckpt "$C25D" --ctrls policy $M --episodes $ES --threads $T --out "$R/p3_gov.json" > "$R/g3.out" 2>&1
  GIGALOG_STATIC_ONLY=1 GIGALOG_PED_GOV=2 $PY -m gigalog.eval --mode 0 --ckpt "$C2D" --ctrls policy $M --episodes $ES --threads $T --out "$R/p1_gov.json" > "$R/g1.out" 2>&1
fi
$PY -m gigalog.eval --mode 0 --ctrls safety,dwb,fleet $EB --threads $T --out "$R/phase1_baselines.json" > "$R/bl1.out" 2>&1
$PY -m gigalog.eval --mode 1 --ctrls safety,dwb,fleet $EB --threads $T --out "$R/phase3_baselines.json" > "$R/bl3.out" 2>&1
export GIGALOG_BLPARAMS="$BLP"
$PY -m gigalog.eval --mode 0 --ctrls safety,dwb,fleet,fleet2 $M --episodes $ET --threads $T --out "$R/phase1_baselines_tuned.json" > "$R/blt1.out" 2>&1
$PY -m gigalog.eval --mode 1 --ctrls safety,dwb,fleet,fleet2 $M --episodes $ET --threads $T --out "$R/phase3_baselines_tuned.json" > "$R/blt3.out" 2>&1
{ set +x; } 2>/dev/null
if [ -n "$COPY_TO" ]; then mkdir -p "$COPY_TO"; cp "$R"/*.json "$R"/*.out "$COPY_TO"/; fi
for f in p3 p1 s3 s1 blt3 blt1; do grep orders "$R/$f.out" | awk -v f=$f '{print f,$1,$2,$4,$6,$10,$16}'; done
