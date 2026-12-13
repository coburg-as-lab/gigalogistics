# Evaluation

How the published numbers are measured. Terms (robot-hour, shield, static-only, ...) are defined in the [glossary](GLOSSARY.md); the Python and CLI signatures are in [API.md](API.md).

## Protocol

- **Held-out maps.**
  - Map i of episode ep uses seed **900000 + 1000·ep + i** (`sim_reset_env`).
  - Training draws its maps from its own `--seed`. Baseline tuning uses seeds 100000+ (train) and 200000+ (validation). The held-out seeds are never used for either.
  - Every controller sees exactly the same maps.
- **16 maps per family** (hall, yard, site), one batch per family. Each episode is **1200 steps of 0.2 s** (240 s).
- **Standard fleet per map:** 8 AMRs, 5 forklifts, 4 people (13 robots). Every robot of a row uses the same controller, unless you ask for `policy+<baseline>` (a 50/50 mix).
- **Caution = 0.5** for every robot.
- **Two protocols for the policy, always reported together:**
  - **shield on:** `--shield --assist` (legacy `GIGALOG_SHIELD=1 GIGALOG_ASSIST=1`). The policy drives on top of the same safety layer the baselines use, plus the exact one-step guard.
  - **shield off, static-only guard:** `--static-only --assist` (`GIGALOG_STATIC_ONLY=1`). There are no people/vehicle fields and no e-stop; only the rack/obstacle guard remains. This is the honest "how safe is the policy itself" number.
  - The final set adds a third row for the policy: static-only plus the people speed governor (`--ped-gov 2`).
  - What each layer does exactly: [SIM_RULES.md](SIM_RULES.md#safety-layers).
  - `--assist` does nothing in 2D, so the 2D numbers are the same with or without it.
- **Baselines** always run their own safety stack: footprint filter + safety layer, plus the exact guard when `--shield` is set. In the final set they run with the shield flag on. They are reported with the default parameters (16 maps x 1 episode; baselines are deterministic) and with the tuned parameters (`--baseline-params results/tuned_params.json`, 16 x 2).
- **Policy actions are sampled**, as in training. Greedy decoding (argmax) makes robots deadlock. With `greedy`, the binary interact head is still sampled.
- The people-cap observation is switched on automatically when the checkpoint was trained with `--ped_obs 1`.

## Running it

```bash
# CLI (new)
gigalog eval --mode 2.5d --ckpt runs/v5_25d_final.pt --ctrls policy --shield --assist \
             --maps 16 --episodes 4 --out results/my_eval.json
gigalog eval --mode 2.5d --ctrls safety,dwb,fleet --shield --assist --out results/bl.json

# legacy, identical results
GIGALOG_SHIELD=1 GIGALOG_ASSIST=1 python -m gigalog.eval --mode 1 --ckpt runs/v5_25d_final.pt \
             --ctrls policy --maps 16 --episodes 4 --out results/my_eval.json
```

```python
import gigalog

cfg = gigalog.SimConfig(mode="2.5d", shield=True, assist_lift=True)
policy = gigalog.load_policy("runs/v5_25d_final.pt")
res = gigalog.evaluate(policy, cfg, maps=16, episodes=4)  # same dict as the eval JSON
res_bl = gigalog.run_baselines(cfg, controllers=("safety", "dwb", "fleet"))
```

Output JSON: `{"mode", "ckpt", "maps", "episodes", "results": {"<family>/<controller>": {"stats": {...}, "metrics": {...}}}}`.
The eval also prints one line per row (here the 2.5D policy with the shield, from `results/v6/p3.out`):

```
hall  policy         orders/rh   41.7  coll/rh  0.00  coll/1k    0.0  ped-coll/rh 0.00  ovh/rh 0.00  rack/rh 0.00  pedviol/rh   0.1  stuck  0.6%  highload  0.0%  (28s)
```

## Metrics (`gigalog.metrics(stats)`)

The raw counters (`stats`) are summed over all maps and episodes of a row. A robot-hour is `robsteps · 0.2 / 3600`, summed over all robots (AMRs and forklifts).
The metrics are pooled ratios: total events / total robot-hours.

| Metric | Definition |
|---|---|
| `orders_per_rh` | Completed orders (drops) per robot-hour. **The throughput metric.** |
| `coll_per_rh` | Collision events per robot-hour. A contact counts once, on its first step. |
| `coll_per_1k_orders` | Collisions per 1000 orders |
| `coll_static_per_rh`, `coll_agent_per_rh`, `coll_ped_per_rh`, `coll_overhead_per_rh`, `coll_rack_per_rh` | Collisions by kind. `rack` means the forks or load in a rack, stack or trailer cell. A `ped` collision counts only if the vehicle was moving toward the person. |
| `ped_viol_per_rh` | **Fast-near-people:** robot steps with a person within 2.5 m while driving faster than 0.8 m/s, per robot-hour (printed as `pedviol/rh`). This counts steps, not events. |
| `stuck_frac` | Share of robot steps spent stopped for more than 10 s (outside handling) |
| `highload_frac` | Share of robot steps driving a loaded forklift with forks > 0.6 m faster than 0.3 m/s (2.5D) |
| `mean_ped_dist` | Mean distance to the nearest person, capped at 5 m |
| `shield_frac` | Share of robot steps in which the shield changed the policy's command (shielded robots only) |
| `fork_orders_per_rh` | Forklift orders per forklift-hour |
| `amr_orders_per_rh` | AMR orders per AMR-hour |
| `robot_hours` | Total robot-hours of the row |

`reward` in `stats` is the summed reward of policy robots. It is not a metric.

Because collisions are contact events, they cluster: one wedged pair on one map can contribute tens of events.
Read the collision rates with that in mind. The robustness stream's per-map cluster bootstrap (see the [README results](../README.md#results)) is the careful way to compare them.

## Seeding

There are two independent sources of randomness:

1. **The simulator** is fully deterministic given the map seed. Map generation, spawns, orders and people all use a per-map xorshift RNG. Maps are stepped independently, each with its own RNG. A batch of 16 maps gives exactly the same summed stats as the 16 maps run one by one (checked at 1 thread), so the thread count should not matter either. **Baseline rows are bit-identical when rerun with the same code on the same machine.** See [REPRODUCE.md](REPRODUCE.md#how-exact-is-a-rerun) for a comparison with the published files.
2. **Policy action sampling** uses torch's global RNG. The old `gigalog.eval` never seeded it, so every rerun of a policy row is a statistically equivalent but different sample (the docking stream saw ±2 forklift orders/h between 16-map x 1-episode evals of neighbouring checkpoints; use several episodes).
   - The new API and CLI take `seed`: `gigalog eval --seed 0`, or `evaluate(..., seed=0)`. It seeds torch before every (family, controller) run, so reruns are bit-exact.
   - With `seed=None` (the default) the behaviour is the same as the old code.
   - Seeded runs are not "the published numbers": `results/v6/` was produced unseeded.

`GIGALOG_LIB` must not point at a stale library snapshot from a training run. `scripts/eval_final.sh` unsets it.
