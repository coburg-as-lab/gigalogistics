# Results

Outputs of `gigalog eval` / `python -m gigalog.eval`. `*.json`: `{"mode", "ckpt", "maps", "episodes",
"results": {"<family>/<controller>": {"stats", "metrics"}}}`; `*.out`: the printed per-family lines.
All sets use the held-out maps (seed 900000 + 1000 * episode + map) and 240 s episodes. The checkpoints are in `runs/`.

| Set | What | Produced by |
|---|---|---|
| `v7/` | **Current main results**, torch seed 0, 16x4: `v7_<mode>_{on,off,gov}` (shield on / off / off + people governor 2), the older checkpoints `v5_*_on` and `r3_*_off`, and `baselines_<mode>_{default,tuned}`. `seed1/`, `seed2/`: further seeds, used to choose the v7 checkpoints; the r3 rows there ran with `--guard-twist` as well | `scripts/eval_v7.sh` |
| `v6/` | Previous main results on the wide-hall maps: v5 policies (`runs/v5_{2d,25d}_final.pt`) with the shield 16x4, shield off (`p*_static`) and shield off + people governor (`p*_gov`) 16x2; baselines with default parameters 16x1 and tuned parameters (`*_baselines_tuned.json`, incl. fleet2) 16x2 | `scripts/eval_final.sh` |
| `r3b/` | Shield-off safety checkpoints `runs/r3_{25d,2d}_safe.pt`: `s<n>` shield off (static guard), `g<n>` + people governor 2, `p<n>` shield on; 16x3; n = 3 for 2.5D, 1 for 2D | `scripts/eval_safe_final.sh` |
| `r3_seeded/` | Seeded (torch seed 0) shield-off comparison of the safety checkpoints, incl. the final 2D `runs/r3b_2d_safe.pt` | see its README |
| `tuned_params.json` | Tuned baseline parameters (`--baseline-params`, `GIGALOG_BLPARAMS`) | `gigalog tune` |

Policy evaluation samples actions, so unseeded reruns of policy rows give statistically equivalent, not identical,
numbers (use `--seed` for repeatable runs). Baseline rows are deterministic for the same code, CPU and compiler
(the C library is built with `-march=native`). The `v6` policy rows were produced before the no-progress
watchdog was added, so the current code gives slightly different policy numbers; `r3b` is on the current code.
