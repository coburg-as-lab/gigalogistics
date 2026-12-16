# GigaLogistics

![A combined site: indoor hall with racks and an outdoor yard with trailers, AMRs, forklifts and people](docs/images/site_overview.jpg)

GigaLogistics is a batched multi-agent simulator for mixed intralogistics traffic, in the GigaFlow / PufferDrive style.

- **Agents:** robots (autonomous AMRs and three-wheel counterbalance forklifts) and scripted people on foot. Terms are defined in the [glossary](docs/GLOSSARY.md).
- **Maps:** procedurally generated **halls** (indoor racks, docks, mezzanine), **yards** (trailers, block stacks, canopies) and **sites** (a hall and a yard joined by gates), or your own fixed layout written in YAML ([docs/LAYOUTS.md](docs/LAYOUTS.md)).
- **Two modes:**
  - **2D:** footprints on a plane, with scripted fork handling.
  - **2.5D:** every cell has a vertical span. Forklifts drive the mast themselves, forks and loads are solid, and raised masts hit ducts, lintels and mezzanines.
- **Core:** a C engine with an OpenMP step over maps, driven zero-copy from Python through ctypes.
- **Policy:** one shared PPO policy drives every robot, trained by self-play. It is benchmarked against three scripted baselines that stand for what warehouses run today: a certified safety-field vehicle, a Nav2-DWB-style local planner and a central fleet manager. A fourth, reservation-based fleet manager is also included.

<p>
  <img src="docs/images/forklift_mast.jpg" width="49%" alt="2.5D: an autonomous forklift lifting a pallet into a rack slot">
  <img src="docs/images/people.jpg" width="49%" alt="A person on the marked walkway; people are simulated on foot alongside the robots">
</p>

## Results

![Learned policy (left) vs. the best baseline, a central fleet manager (right): same map, same orders, 1.6x the orders delivered](docs/images/policy_vs_baseline.jpg)

These are the final policies on the wide-hall maps (`results/v6/`, checkpoints `runs/v5_2d_final.pt` and `runs/v5_25d_final.pt`).

- **Maps:** 16 held-out maps per family (seeds 900000+, never used in training or tuning).
- **Episodes:** 1200 steps x 0.2 s (240 s).
- **Fleet:** 8 AMRs, 5 forklifts and 4 people per map.
- **Policy:** sampled actions. With the shield on, it was evaluated over 4 episodes per map.
- **Baselines:** their own safety stack, with default parameters (1 episode) and tuned parameters (2 episodes).

The table shows orders per robot-hour, with collisions per robot-hour in brackets:

| | hall | yard | site |
|---|---|---|---|
| **2.5D policy, shield on** | **41.7** (0.00) | **37.8** (0.02) | **37.8** (0.04) |
| 2.5D best baseline (default or tuned) | 22.7 (0.43) tuned DWB | 25.7 (0.00) fleet | 28.3 (0.43) tuned fleet |
| 2.5D policy / best baseline | 1.84x | 1.47x | 1.33x |
| **2D policy, shield on** | **43.4** (0.02) | **40.1** (0.09) | **40.6** (0.00) |
| 2D best baseline (default or tuned) | 22.8 (0.07) tuned fleet | 27.1 (0.07) tuned DWB | 28.9 (0.22) tuned DWB |
| 2D policy / best baseline | 1.90x | 1.48x | 1.41x |

### How the shield works

The shield is a safety filter between the policy and the vehicle. Every step, the policy proposes a command (acceleration, steering, mast), and the shield checks it in two stages before the robot moves:

1. **Safety layer** (`safety_layer`, the same stack the baselines use): a scanner-style **protective field** brakes fully if the robot could not stop clear of another agent after this step; a **warning field** caps the speed (0.5 m/s AMR, 0.8 m/s forklift); near people the speed is capped at 0.6 m/s within 3 m and 1.2 m/s within 6 m; and a **static guard** keeps a braking path clear of racks, walls and pallets.
2. **Exact one-step guard** (`exact_guard`, [csrc/core/shield.h](csrc/core/shield.h)): it predicts the next pose with the real dynamics, against every agent (with a 0.1 m margin, other robots moving on at their current speed) and all static geometry, and checks that the robot can still stop afterwards. If the check fails, the robot brakes.

When the shield changes a command, the robot pays a small reward cost, so the policy learns to drive in a way that rarely needs the shield. Scripted fork handling at a slot is not filtered.

For driving **without the shield**, training uses **shield dropout**: some robots drive unshielded for a whole episode but still pay the cost the shield would have charged. They keep only the rack/obstacle guard (`keep_static`), so forklifts still dock. The `--static-only` evaluation measures this mode. The optional **people governor** (`--ped-gov`) adds a speed cap near people. The exact rules are in [docs/SIM_RULES.md](docs/SIM_RULES.md#safety-layers).

The shield is part of the system. Without the people/vehicle shield, keeping only the rack/obstacle guard (`--static-only`, 2 episodes per map), the policy is faster but not safe enough:

- **2.5D:** 47.0 / 43.2 / 43.0 orders/rh at 2.78 / 2.74 / 2.49 collisions/rh, and 23-30 fast-near-people steps/rh.
- **2D:** 50.1 / 43.8 / 44.5 orders/rh at 2.92 / 2.63 / 1.44 collisions/rh, and 27-46 fast-near-people steps/rh.
- For comparison, the baselines have at most 1.2 fast-near-people steps/rh.

Adding the people speed governor (`--static-only --ped-gov 2`) takes fast-near-people steps and person collisions to 0, at 38.0-46.0 orders/rh. Collisions stay at 3.1-4.0/rh (vehicle and static, plus 1.2 rack collisions/rh in the 2.5D hall).

### Safety without the shield (round 3, `results/r3b/`)

The final shield-off checkpoints `runs/r3_25d_safe.pt` and `runs/r3_2d_safe.pt` were fine-tuned on the current
code (no-progress watchdog, static exact guard, fault-split collision cost, adaptive collision-cost multiplier;
see [docs/TRAINING.md](docs/TRAINING.md)). 16 maps x 3 episodes, hall / yard / site, orders/rh (collisions/rh):

| | hall | yard | site |
|---|---|---|---|
| 2.5D, shield off (static guard only) | 36.6 (0.87) | 33.4 (0.41) | 34.5 (0.38) |
| 2.5D, shield off + people governor | 35.8 (1.59) | 31.7 (0.53) | 32.5 (0.50) |
| 2.5D, shield on | 35.7 (0.02) | 35.4 (0.00) | 31.1 (0.00) |
| 2D, shield off (static guard only) | 37.4 (0.99) | 33.4 (0.72) | 34.0 (1.06) |
| 2D, shield off + people governor | 35.5 (0.94) | 31.9 (1.56) | 33.5 (0.60) |
| 2D, shield on | 34.8 (0.00) | 33.2 (0.02) | 32.0 (0.00) |

Shield-off collisions drop from 1.4-2.9/rh (v6 policies) to 0.4-1.1/rh, at fewer orders (33-37 vs 43-50 orders/rh),
still above the best baselines (22.7-28.9). Fast-near-people steps drop to 3.4-7.7/rh (v6: 23-46); the governor
takes them to 0. Baselines are not affected by the round-3 changes, so the v6 baseline rows still apply.
`scripts/eval_safe_final.sh` reproduces this set. A later 2D fine-tune, `runs/r3b_2d_safe.pt` (`--lag_target 0.3`), is the final 2D shield-off checkpoint: on identical seeded samples it has 0.12-0.46 collisions/rh at 33-38 orders/rh, against 0.84-1.03 for `r3_2d_safe.pt` ([results/r3_seeded](results/r3_seeded/README.md)). Shield-off collision rates vary a lot between identical runs, because the policy samples its actions and a few long contact chains dominate the count. Reruns of the 2.5D hall row ranged from 0.14 to 1.30 collisions/rh, so treat single-run collision figures as rough. Use `--seed` for repeatable runs, and more episodes for tighter numbers.

The robustness stream ran 480 map-episodes per row with cluster-bootstrap 95 % CIs on a slightly earlier version of the sim (before the 12 Dec deadlock fix). It found the shielded policy at 1.67-1.91x every DWB and fleet-manager variant, with 0.06-0.07 collisions/rh.

Details: [docs/EVALUATION.md](docs/EVALUATION.md) (protocol, metrics), [docs/REPRODUCE.md](docs/REPRODUCE.md) (how to rerun) and [results/README.md](results/README.md) (all result sets).

## Install

```bash
git clone https://github.com/coburg-as-lab/gigalogistics && cd gigalogistics
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'    # numpy, torch, matplotlib, pyyaml (+ test and lint tools); torch from PyPI
gigalog build              # compiles csrc/libgigalog.so; needs gcc with OpenMP (also done on first use)
pytest -q                  # optional check, about 1 minute
```

Training and evaluation run on the CPU. To skip the large CUDA build of torch, install the CPU wheel first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Optional extras:

- `pip install -e '.[gym,pettingzoo]'` gives real `gymnasium` spaces and the PettingZoo API test. Without them, light fallback spaces are used.
- The replay viewer needs Node.js.

Notes:

- The library is built with `-march=native`, so numbers are bit-exact only on the same CPU and compiler; other machines give statistically equivalent results ([FAQ](docs/FAQ.md#numbers-differ-on-another-machine)).
- The final checkpoints ship with the repository in `runs/` (see [Checkpoints](#checkpoints)).
- Only the editable install from a checkout is supported (the library is built from `csrc/` next to the package).

## Checkpoints

The trained policies are in [`runs/`](runs) (about 0.9 MB each, PyTorch `state_dict` plus the training
flags in `args`):

| File | Mode | What | Results |
|---|---|---|---|
| `v5_2d_final.pt` | 2D | main policy, evaluated with the shield on and off | `results/v6/` |
| `v5_25d_final.pt` | 2.5D | main policy, evaluated with the shield on and off | `results/v6/` |
| `r3_2d_safe.pt` | 2D | safety fine-tune for driving without the shield | `results/r3b/`, `results/r3_seeded/` |
| `r3b_2d_safe.pt` | 2D | longer safety fine-tune (`--lag_target 0.3`), the best 2D checkpoint without the shield | `results/r3_seeded/` |
| `r3_25d_safe.pt` | 2.5D | safety fine-tune for driving without the shield | `results/r3b/`, `results/r3_seeded/` |

Reproduce the result tables (about an hour each on 4 CPUs; numbers match statistically, see
[docs/REPRODUCE.md](docs/REPRODUCE.md)):

```bash
scripts/eval_final.sh            # results/v6: v5 policies vs. all baselines, shield on / off / people governor
scripts/eval_safe_final.sh       # results/r3b: safety checkpoints, shield off / governor / shield on
```

Or evaluate one checkpoint directly:

```bash
gigalog eval --mode 2.5d --ckpt runs/v5_25d_final.pt --ctrls policy,fleet --shield --assist --maps 16
```

## Quick start

Python:

```python
import gigalog

cfg = gigalog.SimConfig(mode="2.5d", shield=True, assist_lift=True)
policy = gigalog.load_policy("runs/v5_25d_final.pt")
res = gigalog.evaluate(policy, cfg, maps=16, episodes=1, seed=0)  # same numbers/JSON as `gigalog eval`
print({k: round(v["metrics"]["orders_per_rh"], 1) for k, v in res["results"].items()})
```

Your own loop:

- `env = gigalog.make_env(cfg)` gives a batched `VectorEnv`: `obs, info = env.reset(seed=0)`, then `env.step(actions)` with `actions` of shape `(num_agents, 4)`.
- `gigalog.make_parallel_env(cfg)` gives a PettingZoo-style env with dicts keyed `"env0/amr0"`, and so on.
- The full reference, with the episode-end semantics, is [docs/API.md](docs/API.md).

CLI:

```bash
gigalog eval --mode 2.5d --ckpt runs/v5_25d_final.pt --ctrls policy --shield --assist --episodes 4
gigalog eval --mode 2.5d --ctrls safety,dwb,fleet --shield --assist                         # baselines
gigalog eval --mode 2.5d --ckpt runs/v5_25d_final.pt --ctrls policy --static-only --assist  # shield off
gigalog train --run runs/phase1 --mode 0 --minutes 80                                       # 2D from scratch
gigalog replay --mode 2.5d --ckpt runs/v5_25d_final.pt --out media/hall.json && python3 viewer/build.py media/hall.json -o media/hall.html
```

Custom map layouts in YAML (racks, trailers, block stacks, walls with gates, overhead obstacles, docks, walkways, spawn zones) run everywhere a procedural map does ([docs/LAYOUTS.md](docs/LAYOUTS.md)):

```bash
gigalog layout check layouts/demo_hall.yaml          # validate; render with: gigalog layout render ... -o hall.png
gigalog eval --layout layouts/demo_hall.yaml --ctrls fleet,dwb --maps 4
gigalog train --run runs/my_hall --layout layouts/demo_hall.yaml --layout procedural:hall --minutes 30
gigalog layout export --family hall --seed 900000 -o my_hall.yaml   # start from a procedural map
```

The old entry points still work and give identical results. For example, `GIGALOG_SHIELD=1 GIGALOG_ASSIST=1 python -m gigalog.eval --mode 1 --ckpt ...` reads the `GIGALOG_*` variables as defaults, and flags override them ([docs/CONFIG.md](docs/CONFIG.md)). More examples are in [`examples/`](examples/).

## Repository layout

| Path | What |
|---|---|
| `csrc/` | C core: map generator, grids and routing, dynamics, people, orders and handling, collisions, rewards, observations, baselines and safety layer, batched OpenMP step and the `sim_*` API. File map: [csrc/README.md](csrc/README.md). |
| `gigalog/` | Python package. `env.py` is the low-level batched env and `envs.py` the `VectorEnv` / `ParallelEnv` wrappers. `config.py` holds `SimConfig`, `layout.py` the YAML layouts, `api.py` the public functions and `cli.py` the `gigalog` command. Then `policy.py`, `train.py` (PPO), `eval.py`, `replay.py`, `media.py`, `tune.py` / `blparams.py` (baseline tuning), `page.py`, `plots.py`. |
| `layouts/` | Example custom map layouts in YAML (`minimal`, `demo_hall`, `demo_yard`, `demo_site`; format in [docs/LAYOUTS.md](docs/LAYOUTS.md)) |
| `examples/` | Short runnable scripts using the public API |
| `scripts/` | Maintained scripts: `eval_final.sh` (the final numbers), `train_safety.sh` / `eval_safe.sh` (safety fine-tunes and their shield-off eval), page numbers, scaling study |
| `results/` | Results: `results/v6/` (main tables), `results/r3b/` and `results/r3_seeded/` (shield-off safety), tuned baseline parameters (see `results/README.md`) |
| `docs/` | Documentation ([docs/index.md](docs/index.md)), results-page template (`docs/page/`) |
| `viewer/` | three.js 2D/3D replay player (`viewer/build.py` makes one self-contained HTML), video/still renderer |
| `tests/` | pytest suite and golden regression (`make test`, `make golden`) |
| `Makefile` | `make build`, `make test`, `make golden`, `make eval-final` |
| `CONTRIBUTING.md`, `CHANGELOG.md` | Coding guidelines and workflow; history of changes |

## Documentation

Start at [docs/index.md](docs/index.md): it gives a reading order and says where each topic lives.

- [docs/GLOSSARY.md](docs/GLOSSARY.md): the terms used everywhere
- [docs/SIM_RULES.md](docs/SIM_RULES.md): what is simulated: maps, agents, rules, safety layers, observation and action layout, rewards
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): C core and Python layers, what one step does, the C API
- [docs/API.md](docs/API.md): Python API and `gigalog` command reference
- [docs/CONFIG.md](docs/CONFIG.md): every setting (SimConfig field, CLI flag, legacy env var) and training flag
- [docs/LAYOUTS.md](docs/LAYOUTS.md): custom map layouts in YAML, spawning for self-play, exporting procedural maps
- [docs/EVALUATION.md](docs/EVALUATION.md), [docs/TRAINING.md](docs/TRAINING.md), [docs/REPRODUCE.md](docs/REPRODUCE.md): protocol and metrics, PPO training, reproducing `results/v6`
- [docs/REPLAY_SCHEMA.md](docs/REPLAY_SCHEMA.md), [viewer/README.md](viewer/README.md): replays and the viewer
- [docs/FAQ.md](docs/FAQ.md): troubleshooting
- [CONTRIBUTING.md](CONTRIBUTING.md): coding guidelines, tests, workflow

## Caveats

- The baselines are our own C re-implementations of these controller families, not vendor software or the real Nav2.
- Collision counts are contact events and come in bursts, so the small rates have wide uncertainty.
- The policy is evaluated with sampled actions because greedy decoding deadlocks.
- Everything here is simulation only.
