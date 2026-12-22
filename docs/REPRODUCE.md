# Reproducing the final numbers

The current main tables are in `results/v7/` (v7 policies, seeded) and come from `scripts/eval_v7.sh` (about 40 minutes on 4 CPUs; on the same CPU and compiler the numbers match exactly). The rest of this page is about the previous set.

Those numbers are in `results/v6/`: the v5 policies (`runs/v5_2d_final.pt`, `runs/v5_25d_final.pt`) on the final wide-hall maps. `scripts/eval_final.sh` produces them; it is the generalised `tools/eval_v6_all.sh` of the snapshot. All result sets are listed in [results/README.md](../results/README.md).

**Core version.** `results/v6/` was made with the C core before the 16:05 snapshot port. That port added the
no-progress watchdog for policy robots, which is on by default, so on the current tree the **policy** rows
(and `tests/golden/check_final.py` for the policy) no longer match `results/v6`; the baseline rows still do.
To reproduce the published policy numbers, check out the commit before the port (`git log -- csrc/core/step.h`).

## 1. Install and build

```bash
pip install -e '.[dev]'           # numpy, torch (from PyPI), matplotlib; pytest
make build                      # or: python3 -c "from gigalog.env import build; build()"
```

Building needs `gcc` with OpenMP. It compiles with `-march=native`, so a library built on one CPU may not load on another. Rebuild after moving machines ([FAQ](FAQ.md#build-and-install)).

## 2. Get the checkpoints

The final policies are in git, in `runs/`:

| File | Mode | Size |
|---|---|---|
| `runs/v5_2d_final.pt` | 2D (mode 0) | 0.9 MB |
| `runs/v5_25d_final.pt` | 2.5D (mode 1) | 0.9 MB |

The shield-off safety checkpoints `runs/r3_25d_safe.pt` and `runs/r3b_2d_safe.pt` are there too. Each is a `torch.save` dict: `{"model": state_dict, "step", "args", "dock_u"}`. `args` holds the training flags of the last fine-tune stage (see [TRAINING.md](TRAINING.md)).

The tuned baseline parameters are in git: `results/tuned_params.json`. They come from the baselines stream's cross-entropy search (`gigalog/tune.py`).

## 3. Run

```bash
make eval-final THREADS=4                    # = scripts/eval_final.sh -t 4
scripts/eval_final.sh --smoke -o /tmp/smoke  # 2 maps x 1 episode everywhere, a quick check of the pipeline only
scripts/eval_final.sh -h                     # options: --out, --ckpt-2d, --ckpt-25d, --blparams, --threads, --no-gov
```

The full set takes about an hour on 4 threads. It runs:

| Output | What | Maps x episodes | Flags (legacy env vars as in the script) |
|---|---|---|---|
| `phase3_policy.json` / `p3.out`, `phase1_policy.json` / `p1.out` | policy, shield on | 16 x 4 | `GIGALOG_SHIELD=1 GIGALOG_ASSIST=1` |
| `p3_static.json` / `s3.out`, `p1_static.json` / `s1.out` | policy, shield off (rack guard only) | 16 x 2 | + `GIGALOG_STATIC_ONLY=1` |
| `p3_gov.json` / `g3.out`, `p1_gov.json` / `g1.out` | policy, shield off + people governor | 16 x 2 | + `GIGALOG_STATIC_ONLY=1 GIGALOG_PED_GOV=2` |
| `phase{1,3}_baselines.json` / `bl{1,3}.out` | safety, dwb, fleet, default parameters | 16 x 1 | shield flag on |
| `phase{1,3}_baselines_tuned.json` / `blt{1,3}.out` | safety, dwb, fleet, fleet2, tuned | 16 x 2 | + `GIGALOG_BLPARAMS=results/tuned_params.json` |

A note about these files:

- The final snapshot's own script (`tools/eval_v6_all.sh`) ran the same commands, including the governor rows (`GIGALOG_STATIC_ONLY=1 GIGALOG_PED_GOV=2`, run after the tuned baselines with `GIGALOG_BLPARAMS` unset, as `eval_final.sh` does). The tuned parameters it used are byte-identical to `results/tuned_params.json`.

At the end the script prints a summary (`grep orders` over the `.out` files).

The same runs from Python:

```python
import gigalog

pol = gigalog.load_policy("runs/v5_25d_final.pt")
on = gigalog.evaluate(pol, gigalog.SimConfig(mode="2.5d", shield=True, assist_lift=True), maps=16, episodes=4)
off = gigalog.evaluate(
    pol, gigalog.SimConfig(mode="2.5d", shield=True, static_only=True, assist_lift=True), maps=16, episodes=2
)
```

## How exact is a rerun?

- **Policy rows** sample actions from torch's unseeded global RNG, as the old code did. A rerun gives statistically equivalent numbers, not identical ones.
  - Use `--seed N` (CLI) or `seed=N` (`evaluate`) for bit-exact reruns of *your own* evaluations.
  - The published files were produced unseeded and cannot be matched bit for bit.
- **Baseline rows** are deterministic for a given code version and machine.
  - Every file in `results/v6/` was produced on the final code (snapshot gigalogistics-src-1220-final), and each `.out`/`.json` pair comes from one run. The default-parameter 2.5D baseline rows were re-run after the port into this repository and matched bit for bit.
- **Bit-exactness needs the same CPU and compiler.** The C library is built with `-O3 -march=native`, so a different CPU (or gcc version) gives slightly different floating point and therefore different, statistically equivalent, numbers. `python tests/golden/check_final.py --mode 1 --ckpt-dir runs --ctrls ''` checks that the policy rows are statistically consistent with `results/v6`.
- The golden regression test (`make golden`) checks that the current tree gives bit-identical stats to the stored references, on the machine that made them (recorded in each file). On another machine, regenerate them from the reference commit ([FAQ](FAQ.md#golden-refs-fail-on-a-new-machine)); details in [CONTRIBUTING.md](../CONTRIBUTING.md#golden-regression).

## Training the policies again

See [TRAINING.md](TRAINING.md). The final checkpoints come out of a chain of fine-tunes over several days (v1 -> v2 -> v3 -> v4 -> v5) with changing sim rules. Only the last stage's flags are stored in the checkpoints, so expect to land near, not exactly on, the published numbers. In the robustness stream's 3-seed study, the 2.5D seed-to-seed spread was 5.6 % of throughput.
