# Configuration reference

There are three ways to set the same simulation settings:

1. **Python:** fields of `gigalog.SimConfig` (`gigalog/config.py`).
2. **CLI:** flags of `gigalog eval` (also accepted by `python -m gigalog.eval`).
3. **Legacy environment variables `GIGALOG_*`.** They are still read as defaults, so old scripts keep working. A flag given on the command line overrides its variable.

`SimConfig.from_environ()` turns the current environment into a config. `cfg.apply(env)` calls the `GigaLogEnv` setters in the same order as the old `gigalog.eval.run`, so a config built from the environment gives identical results.
How to use `SimConfig` from Python is in [API.md](API.md#simconfig). The rules behind each setting are in [SIM_RULES.md](SIM_RULES.md).
The flags are defined in `gigalog/config.py` (`add_config_args`); `gigalog eval --help` is authoritative if this page and the code ever differ.

## Simulation / evaluation settings

| SimConfig field | CLI flag | Legacy env var | Default | Meaning |
|---|---|---|---|---|
| `mode` | `--mode 2d\|2.5d` (also `0\|1`) | – | `"2d"` | 2D (footprints on a plane, scripted fork handling) or 2.5D (vertical spans, the policy controls the mast) |
| `families` | `--families hall,yard,site` | – | all three | Map families to evaluate (one batch per family) |
| `layout` | `--layout YAML` (repeatable, or comma-separated) | – | `None` (procedural maps) | Custom map layouts ([LAYOUTS.md](LAYOUTS.md)): YAML paths and/or `procedural:<family>`, assigned to the maps round-robin. Fleet counts left at their defaults are taken from the layout's `fleet`; others must match it. Evaluation runs each distinct entry instead of `families` (keys `<layout name>/<ctrl>`). `procedural:<family>` alone is the same as `families=(<family>,)`. No environment variable. |
| `n_envs` | `--maps N` | – | 16 | Maps simulated in parallel; for eval, held-out maps per family |
| `n_amr`, `n_fork`, `n_ped` | `--n-amr`, `--n-fork`, `--n-ped` | – | 8, 5, 4 | Agents per map (at most 64 in total) |
| `seed` | – | – | 900000 | Map seed base. Eval map i of episode ep uses seed + 1000·ep + i. Seeds 900000+ are held out; training uses `--seed` (default 1) and maps derived from it, `tune.py` uses 100000+ and 200000+. |
| `threads` | `--threads N` | (`OMP_NUM_THREADS`) | 4 | OpenMP threads (set before the library loads) and torch threads |
| `controller` | `--ctrls policy,safety,…` | – | `"policy"` | `policy`, `safety`, `dwb`, `fleet`, `fleet2`. On the CLI, `policy+dwb` (or another baseline) makes half the robots of each map baseline robots. |
| `shield` | `--shield` / `--no-shield` | `GIGALOG_SHIELD=1` | off | Safety shield under the policy robots: safety fields, static guard, exact guard. Also turns on the exact guard for baseline robots. |
| `static_only` | `--static-only` | `GIGALOG_STATIC_ONLY=1` | off | Every policy robot drives without the people/vehicle shield but keeps the rack/obstacle guard and its exact one-step check (shield on, shield_p = 1e-6, keep_static) |
| `assist_lift` | `--assist` | `GIGALOG_ASSIST=1` | off | 2.5D: the handling assist moves the forks to the slot level, so the robot need not lift exactly before interacting. No effect in 2D. |
| `dock` | `--dock R,H` | `GIGALOG_DOCK=R,H` | `None` (lenient, 2 m zone) | Strict docking: the forklift must be within R m of the approach point and H rad of the station face |
| `dock_pre` | `--dock-pre` | `GIGALOG_DOCK_PRE=1` | off | With `dock`: the target is the pre-dock pose on the station axis (0-2 m out); the assist then inserts straight |
| `dispatch` | `--dispatch 0\|1\|2` | `GIGALOG_DISPATCH` | 0 | Order pool: 0 off (random per-robot orders), 1 greedy + Hungarian re-assignment every 5 s, 2 greedy only |
| `baseline_params` | `--baseline-params P` | `GIGALOG_BLPARAMS=P` | `None` | Tuned baseline parameters (JSON path or dict; `{"mode0": {...}, "mode1": {...}}` or `{"dwb": {...}}`). These are process-global in C; applying a config first restores the defaults, so the setting is absolute. |
| `ped_gov` | `--ped-gov N` | `GIGALOG_PED_GOV=N` | 0 | People speed governor for **unshielded** policy robots: 1 = speed zones, 2 = speed zones + stop zone. Only acts with `static_only` (or shield dropout). |
| `ped_obs` | `--ped-obs` / `--no-ped-obs` | `GIGALOG_PED_OBS=1` / `=0` | `None` = from the checkpoint (`args.ped_obs`) | Ego obs slot 15 = predicted people speed cap |
| `standoff` | `--standoff` / `--no-standoff` | `GIGALOG_STANDOFF=0` turns it off | on | Standoff breaker, standoff nudge, make-way requests and the no-progress watchdog for policy robots; a policy forklift blocked while turning in backs off ([rules](SIM_RULES.md#rules)) |
| `fault_split` | `--fault-split` / `--no-fault-split` | – | off | Robot-robot collisions: the robot that did not drive into the other pays 10 % of the collision cost. Reward only: the collision is still counted. ([rules](SIM_RULES.md#rewards-per-robot-and-step)) |
| `guard_twist` | `--guard-twist` / `--no-guard-twist` | – | off | Exact guard v2: also predicts neighbours that turn or handle a load, with a wider margin ([SIM_RULES.md](SIM_RULES.md#safety-layers)). Applies to shielded policy robots and to baselines with the shield. |
| `obs_v2` | `--obs-v2` / `--no-obs-v2` | `GIGALOG_OBS2=1` | off | Experimental partner observation v2: neighbours seen at their footprint centre (forks/load included), partner slot 13 = edge-to-edge gap (capped at 5 m) instead of centre distance. Tried in round 3 and not used by any released checkpoint; a checkpoint must be evaluated with the setting it was trained with. |
| `caution` | `--caution C` or `--caution LO,HI` | `GIGALOG_CAUTION=C` (or `LO,HI`) | 0.5 | Per-robot caution value. It is part of the observation and scales the safety costs. A `(lo, hi)` tuple samples it uniformly per robot. |
| `greedy` | `--greedy` | `GIGALOG_GREEDY=1` | off | Argmax for the motion and mast heads (interact is still sampled). Not recommended: greedy driving deadlocks. |
| `temperature` | `--temperature T` | `GIGALOG_TEMP=T` | 1.0 | Sampling temperature of the motion and mast heads (their logits are divided by T; interact is untouched). Below 1 is closer to greedy, 1 samples as trained. Must be > 0. A `LoadedPolicy` with its own `temperature` (`load_policy(path, temperature=T)`) overrides it. |
| – | `--ckpt PATH` | – | – | Policy checkpoint (needed if `policy` is among the controllers) |
| – | `--episodes N` | – | 1 | Episodes per map (1200 steps each) |
| – | `--out PATH` | – | `results/eval.json` | Output JSON |
| – | `--seed N` | – | unseeded | Torch seed for policy action sampling, re-applied before every (family, controller) run. Unseeded reproduces the old behaviour; see [EVALUATION.md](EVALUATION.md#seeding). |

Other environment variables:

| Variable | Meaning |
|---|---|
| `GIGALOG_LIB` | Load this `libgigalog.so` instead of `csrc/libgigalog.so` (as it is: nothing is built). `train.py` sets it to a snapshot copy in the run folder. Unset it before evaluating against freshly built sources. |
| `GIGALOG_CFLAGS` | Optimisation flags for `gigalog.build()` instead of `-O3 -march=native`, e.g. `"-O3 -march=x86-64-v3"` for a library that runs on other CPUs (`gigalog build --march x86-64-v3` does the same). The numbers then differ from the default build in the last bits; the published results and golden references use the default. |
| `OMP_NUM_THREADS`, `OMP_WAIT_POLICY=PASSIVE` | OpenMP threading. PASSIVE stops idle threads from spinning on a shared machine. OpenMP reads `OMP_NUM_THREADS` once per process; `gigalog.env.set_threads(n)` changes the thread count later (libraries with `sim_set_threads`). |
| `GIGALOG_RESULTS` | `gigalog/page.py`: results folder for the page tables (default `results`) |

### Low-level setters (`GigaLogEnv`)

`SimConfig.apply` uses these. Training sets most of them directly from its flags.

| Setter | C field(s) | Default |
|---|---|---|
| `set_weights(coll, ped, prog, pick, drop, time, high)` | reward weights | 1.0, 0.02, 0.05, 1.0, 2.0, 0.002, 0.03 |
| `set_shield(on, w)` | `shield`, `w_shield` | off, 0.05 |
| `set_shield_p(p)` | fraction of policy robots *with* the shield (dropout; used only when 0 < p < 1) | 0 (all shielded) |
| `set_keep_static(on)` | unshielded robots keep the static guard and the static part of the exact guard | off |
| `set_fault_split(on)` | robot-robot collision cost split by fault (`sim_set_fault_split`; libraries built before it raise) | off |
| `set_guard_twist(on)` | exact guard v2 (`sim_set_guard_twist`; libraries built before it raise) | off |
| `set_coll_disc(d)` | discount of the collision cost while a contact goes on (training) | 0 |
| `set_w_touch(w)` | near-touch cost of unshielded robots (training) | 0 |
| `set_obs_motion()` | partner motion block; replaces `env.obs` by a wider array | off |
| `set_virt_prot(on)` | virtual shield cost of unshielded robots without the warning field (training) | off |
| `set_obs_v2(on)` | experimental partner observation v2 (`sim_set_obs_v2`; overrides `GIGALOG_OBS2`) | off |
| `set_assist_lift(on)` | handling assist sets the fork level | off |
| `set_dock(radius, heading_tol)`, `set_dock_pre(on)`, `set_dock_shape(w)`, `set_dock_spawn(p)`, `set_dock_disc(w, r)` | docking options | 0/3.2, off, 0, 0, 1.0/2.5 |
| `set_people(w_pv, ped_obs)`, `set_ped_gov(on, p)`, `set_pv_stop(k)`, `set_widle(w)` | people/idle options | all off |
| `set_dispatch(n)` | dispatcher | 0 |
| `set_blparams(ctrl, values)`, `reset_blparams()` | baseline parameters | hand-set defaults |
| `set_standoff(on)` | standoff breaker / make-way / no-progress watchdog | `GIGALOG_STANDOFF` or 1 |
| `set_ctrl(name or codes)`, `caution[:]` + `sim_set_ctrl_refresh` | controller and caution per robot | policy, uniform(0, 1) |
| `enable_fix()` | shield-distillation labels for `--aux` | off |
| `set_layout(layout, index=-1)`, `set_layouts(entries)` | custom layout per map (`sim_set_layout`; a `Layout`, a YAML path, `procedural:<family>` or None), round-robin for a list | none (procedural) |

## Training flags (`python -m gigalog.train` / `gigalog train`)

All flags keep their historical names and defaults (read from `gigalog/train.py`); each underscore flag also
accepts the hyphenated spelling (`--dock-pre` = `--dock_pre`), and `--mode` takes `0`/`1` or `2d`/`2.5d`.
The run folder gets `args.json`, `log.csv` (every 5 updates), `libgigalog.so` (a snapshot), `model.pt` (latest) and `model_NNNNM.pt` (every `--save_every` updates; when saves are less than 1M robot-steps apart the names get the update count, `model_NNNNM_uUUUUUU.pt`, so they do not overwrite each other).
Checkpoints are `{"model": state_dict, "step", "args", "dock_u", "lagm"}` (`lagm`: the `--lag_target` cost multiplier, 1.0 without it; older checkpoints have no `lagm` and load the same way). If `log.csv` already exists with other columns, it is moved aside to `log.1.csv` before a new one is started.

`--resume 1` continues an interrupted run: run the same command again and it picks up from `model.pt` in `--run` (weights, step count, docking curriculum, and from `train_state.pt`, which `--resume 1` writes at every save, the optimiser, update count and RNG states), with the run's own library snapshot. The maps are regenerated, so the continuation is not bit-identical to an uninterrupted run. Without `train_state.pt` (a run started without `--resume`) the optimiser starts fresh. Default 0: start from scratch, as before.

### Run, scale, PPO

| Flag | Default | Meaning |
|---|---|---|
| `--run` | `runs/phase1` | Output folder |
| `--mode` | 0 | 0 = 2D, 1 = 2.5D |
| `--init` | – | Checkpoint to start from (fine-tune / phase 3 from phase 1) |
| `--resume` | 0 | 1 = continue the run in `--run` from its `model.pt` (see above) and write `train_state.pt` at every save |
| `--steps` | 200e6 | Agent-step budget. It also sets the schedules: lr decay and the ramps are fractions of it. |
| `--minutes` | 1e9 | Wall-clock budget. Training stops at whichever limit comes first. |
| `--envs` | 96 | Maps in parallel |
| `--amr`, `--fork`, `--ped` | 7, 6, 4 | Agents per map in training (eval uses 8, 5, 4) |
| `--fleet_mix` | – | `amr:fork:ped:envs,...`: several fleet/crowd sizes at once (overrides `--envs`, `--amr`, `--fork`) |
| `--layout` | – | Custom map layout ([LAYOUTS.md](LAYOUTS.md)): a YAML path or `procedural:<family>`; repeat or use commas for several, assigned to the maps round-robin. `--amr`, `--fork`, `--ped` left at their defaults are taken from the layout's `fleet`. Not with `--fleet_mix`. Without it, maps are procedural from every family and the run is unchanged. |
| `--threads` | 4 | OpenMP + torch threads |
| `--seed` | 1 | Torch, population and map seed |
| `--horizon` | 64 | Rollout length per update (batch = horizon x robots) |
| `--lr` | 5e-4 | Adam learning rate, decayed linearly to 10 % over `--steps` |
| `--gamma`, `--lam` | 0.99, 0.95 | Discount, GAE λ |
| `--epochs`, `--minibatch` | 3, 8192 | PPO epochs per update, minibatch size |
| `--clip` | 0.2 | PPO ratio clip (value clip = 5 x clip) |
| `--ent` | 0.003 | Entropy bonus |
| `--vwarm` | 0 | First N updates train only the value head (useful after `--init` with new reward terms) |
| `--anchor` | 0 | KL(init ‖ policy) penalty weight (keeps fine-tunes near the init) |
| `--aux` | 0 | Shield-distillation loss weight on the accel head (needs `--shield 1`) |
| `--mixed` | 0.15 | Fraction of robots driven by baselines (safety or DWB, resampled every episode), masked out of the loss |
| `--save_every` | 50 | Updates between checkpoints |

### Rewards and curriculum

| Flag | Default | Meaning |
|---|---|---|
| `--coll0`, `--coll1` | 0.2, 2.0 | Collision weight, ramped linearly from coll0 to coll1 |
| `--ramp` | 0.6 | Fraction of `--steps` over which every ramp runs: collision, shield_p, wshield1, ped_gov_p, time-based docking |
| `--wprog` | 0.2 | Progress (potential) weight |
| `--wped` | 0.02 | Fast-near-people cost |
| `--widle` | 0 | Idle cost while standing en route with nobody within 3 m |
| `--fault_split` | 0 | 1 = robot-robot collisions cost the robot that did not drive into the other only 10 % |
| `--lag_target` | 0 | Adaptive cost: target collisions per robot-hour (0 = off). A multiplier `lagm` on the collision weight and on the shield cost is updated every log interval: lagm · exp(lag_eta · (coll_per_rh / lag_target - 1)), kept within [1, lag_max]. Logged and saved as `lagm`; `--init` / `--resume` continue the stored value. |
| `--lag_eta` | 0.15 | Adaptive cost: step of the log-multiplier per log interval |
| `--lag_max` | 6.0 | Adaptive cost: largest multiplier |

Pick and drop reward (1, 2), time cost (0.002) and high-load cost (0.03) are fixed in `train.py`.

### Shield and shield dropout

| Flag | Default | Meaning |
|---|---|---|
| `--shield` | 0 | Safety shield under the policy |
| `--wshield` | 0.05 | Reward cost per shield intervention (also charged as the virtual cost to unshielded robots) |
| `--wshield1` | – | Ramp the shield cost to this value |
| `--shield_p0`, `--shield_p1` | 1.0, 1.0 | Fraction of policy robots *with* the shield at the start and end of the ramp (shield dropout) |
| `--guard_twist` | 0 | Exact guard v2, as `--guard-twist` at evaluation |
| `--wtouch` | 0 | Cost per step of an unshielded robot whose command the exact guard would have stopped; scaled by the `--lag_target` multiplier; use with `--guard_twist 1` |
| `--obs_motion` | 0 | Partner motion block in the observation ([SIM_RULES.md](SIM_RULES.md#observation-per-robot-obs_dim--220-float32)). Stored in the checkpoint; `--init` also takes checkpoints without it (the new inputs start at zero weight) |
| `--virt_prot` | 0 | Unshielded robots pay the virtual shield cost only for commands the protective field, the people caps or the guards would stop, not for exceeding the warning-field speed cap |
| `--adv_clip` | 0 | With `--fast`: advantages clipped at this many times their median absolute value before normalisation |
| `--coll_disc` | 0 | Discount of the collision cost on every step of a contact after its first. With 0 a wedged pair pays the full cost on every step, and its returns dominate the value loss and the advantage scale |
| `--vnorm` | 0 | With `--fast`: value loss divided by the variance of the returns and not clipped, so rare large collision costs do not drown the policy gradient |
| `--fast` | 0 | 1 = faster CPU learner (`gigalog/fast.py`): chunked data-parallel updates, bfloat16 where the CPU supports it. Statistically equivalent, not bit-identical; not with `--aux` or `--anchor` |
| `--keep_static` | 0 | Robots without the shield keep the rack/obstacle guard (essential: without it the policy learns to stand still) |
| `--assist_lift` | 0 | 2.5D handling assist finishes the lift (the final policies were trained with 1) |

### Docking

| Flag | Default | Meaning |
|---|---|---|
| `--dock_r0`, `--dock_r1` | 0, 0 | Strict docking radius at the start and end (0 = lenient 2 m zone) |
| `--dock_h0`, `--dock_h1` | 3.2, 3.2 | Heading tolerance (rad) at the start and end |
| `--dock_auto` | 0 | Adaptive curriculum: tighten only while the smoothed forklift orders/rh is at or above this (0 = time schedule) |
| `--dock_auto_step` | 0.02 | Curriculum progress per log interval when above the threshold |
| `--dock_u0` | 0 | Initial curriculum progress (resume; saved as `dock_u` in checkpoints) |
| `--dock_pre` | 0 | Strict target = the pre-dock pose on the station axis |
| `--dock_shape` | 0 | Pose shaping weight near the station |
| `--dock_spawn` | 0 | Probability that a forklift starts 1.5-7 m from its pick station |
| `--dock_disc`, `--dock_disc_r` | 1.0, 2.5 | Shield-cost factor for forklifts within `dock_disc_r` m of their station |

### People

| Flag | Default | Meaning |
|---|---|---|
| `--wpv` | 0 | Dense cost per m/s above the predicted people speed cap |
| `--wpv_ramp` | 0 | Agent-steps over which `--wpv` ramps up from 0 |
| `--pv_stop` | 0 | With `--wpv`: moving toward a person inside the stop zone costs k·max(speed, 0.3) |
| `--ped_obs` | 0 | Ego obs slot 15 = predicted people cap. It is stored in the checkpoint args, and eval turns it on automatically. |
| `--ped_gov` | 0 | People speed governor (1 zones, 2 zones + stop) for unshielded robots |
| `--ped_gov_p0`, `--ped_gov_p1` | 1.0, 1.0 | Fraction of robots with the governor (governor dropout, ramped) |

The docking stream's round-2 flags `--wstuck`, `--wfork`, `--families` and `--dock_zb` are **not** in this code base.

## Known-good recipes

The flag combinations behind the final checkpoints and the stream experiments are in
[TRAINING.md](TRAINING.md#recipes).
