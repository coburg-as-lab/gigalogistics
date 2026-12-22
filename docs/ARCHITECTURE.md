# Architecture

GigaLogistics has two layers:

- a **C core** (`csrc/`, built into `csrc/libgigalog.so`) that simulates many maps in parallel, one OpenMP loop over maps;
- a thin **Python layer** (`gigalog/`) on top. It owns every buffer as a numpy array, and holds the policy, training, evaluation and tooling.

It follows the PufferLib "ocean env" layout. C writes observations, rewards and terminals straight into numpy arrays, and reads actions from one. There is no copying and no per-step Python object.

What the simulator simulates (agents, rules, safety layers, observation and action layout, rewards) is in [SIM_RULES.md](SIM_RULES.md). Which C file holds what is in [csrc/README.md](../csrc/README.md). Terms are defined in the [glossary](GLOSSARY.md).

## Layers

```mermaid
flowchart TB
  subgraph USER["Entry points"]
    CLI["gigalog CLI<br/>(cli.py: build, train, eval, replay, page, tune, layout)"]
    SCRIPTS["scripts/, examples/, tests/"]
  end
  subgraph PY["Python package (gigalog/)"]
    API["api.py<br/>load_policy, evaluate, run_baselines,<br/>record_replay, make_env, make_parallel_env, train"]
    CFG["config.py<br/>SimConfig, CLI flags, legacy GIGALOG_* vars"]
    LAY["layout.py<br/>YAML layouts -> C buffer, export, check"]
    ENVS["envs.py<br/>VectorEnv, ParallelEnv"]
    TOOLS["eval.py, train.py (PPO), tune.py,<br/>replay.py, media.py, page.py, plots.py"]
    POL["policy.py<br/>Policy, LoadedPolicy"]
    ENV["env.py<br/>GigaLogEnv: numpy buffers, setters, ctypes bindings, metrics()"]
  end
  subgraph C["C core (csrc/, libgigalog.so)"]
    SIM["sim_* API<br/>sim_create, setters, sim_reset, sim_step, sim_stats, replay export"]
    STEP["env_step per map<br/>(OpenMP parallel for over maps)"]
    MAP["map generator or custom layout,<br/>collision grid, nav grids + Dijkstra"]
    BL["baselines + safety layer / shield"]
    OBS["compute_obs"]
  end
  VIEWER["viewer/ (three.js player, Node)"]
  CLI --> API
  CLI --> TOOLS
  SCRIPTS --> API
  API --> CFG
  API --> ENVS
  API --> TOOLS
  API --> POL
  TOOLS --> ENV
  ENVS --> ENV
  CFG -- "apply(): setters" --> ENV
  CFG --> LAY
  LAY -- "set_layout" --> ENV
  ENV <-->|"ctypes, zero-copy buffers"| SIM
  SIM --> STEP
  STEP --> MAP
  STEP --> BL
  STEP --> OBS
  TOOLS -- "replay JSON" --> VIEWER
```

The buffers shared between Python and C, all owned by `GigaLogEnv` (N = maps x robots per map):

| Buffer | Shape, dtype | Direction | Content |
|---|---|---|---|
| `obs` | (N, 220) float32 | C -> Python | Observation per robot ([layout](SIM_RULES.md#observation-per-robot-obs_dim--220-float32)) |
| `actions` | (N, 4) int32 | Python -> C | Action indices per robot ([layout](SIM_RULES.md#action-space-multidiscrete5-7-3-2)) |
| `rewards` | (N,) float32 | C -> Python | Reward of the last step |
| `terminals` | (N,) uint8 | C -> Python | 1 on the last step of an episode (time limit) |
| `ctrl` | (N,) int8 | Python -> C | Controller per robot (0 policy, 1 safety, 2 dwb, 3 fleet, 4 fleet2); re-read by `sim_set_ctrl_refresh` |
| `caution` | (N,) float32 | Python -> C | Caution per robot; re-read by `sim_set_ctrl_refresh` |

## One simulation step

`sim_step` runs, for every map in an `#pragma omp parallel for schedule(dynamic)` loop, `env_step` and then `compute_obs` for each robot.
A map that is recording a replay and has finished its episode is skipped.
Maps are independent: each has its own RNG (xorshift32) and state, so results do not depend on the thread count.
Thread-local scratch buffers (dispatcher, fleet-2 planner) are `__thread`.

The order inside `env_step` for one map is:

```mermaid
sequenceDiagram
  autonumber
  participant Py as Python (GigaLogEnv.step)
  participant S as sim_step (per map, OpenMP)
  participant R as robots
  participant P as people
  Py->>S: actions written into the shared buffer
  S->>S: dispatcher re-assignment (dispatch=1, every 25 steps), fleet-2 planning
  S->>R: standoff breaker: update still counters, nudge, make-way requests
  loop every robot (controls)
    S->>R: remember pose, shaping potential, retarget a filled drop
    alt policy robot
      R->>R: action -> command (forklift: tricycle controller, mast set-point + interlock)
      R->>R: make-way override, distillation label
      R->>R: shield (safety layer + exact guard, cost) or, unshielded: virtual cost, static guard, governor
    else baseline robot
      R->>R: baseline controller, docking state machine
      R->>R: safe_filter, safety layer, exact guard if shield
    end
  end
  loop every agent (move), robots first, then people
    S->>R: handling step (pick/drop reward, new order) or integrate + maybe start handling
    S->>P: scripted person step
  end
  S->>R: static collisions, then agent-agent collisions (SAT), revert colliding robots (up to 3 passes)
  S->>R: rewards, waypoints, stats, terminals
  S->>S: t += 1, at step 1200 terminals = 1 and the map is regenerated (unless recording)
  S->>Py: compute_obs writes the observation buffer
```

In words:

1. **Traffic control.** With `dispatch = 1`, every 25 steps the robots still driving empty are re-assigned with the Hungarian method. Fleet-2 planning runs (a no-op unless a robot uses `fleet2`). With `standoff` on, the standoff counters are updated and make-way requests and nudges are handed out ([rules](SIM_RULES.md#rules)).
2. **Controls.** For each robot in index order, a command (`Ctrl`: acceleration, steering, mast, interact) is built.
   - Bookkeeping first: the previous pose is saved for collision reverts, the shaping potential Φ is taken, a robot standing on a pallet may drive off it (`ghost_st`), and a loaded robot whose drop target filled up gets a new one.
   - **Policy robot:** its action row becomes a command (the forklift's (axle speed, yaw rate) goes through the tricycle controller; in 2.5D the mast head is a set-point with the overhead/rack interlock). A pending make-way request overrides it. With distillation on, the shield's label is computed. Then either the **shield** filters the command (safety layer, then exact guard; an intervention costs reward and counts in `shield`), or, for a robot driving unshielded this episode, the virtual shield cost is charged, the **static-only guard** applies with `keep_static`, and the **governor** caps the speed with `ped_gov`.
   - **Baseline robot:** the baseline controller and its docking state machine build the command. Then `safe_filter`, the safety layer and, with the shield flag, the exact guard.
3. **Move.** Agents are stepped in index order: robots first, then people. A robot in handling advances its scripted sequence (a finished pick or drop pays its reward, and a drop draws the next order). Any other robot integrates its command and starts handling if it asked to interact and the interact conditions hold. A person takes one scripted step.
4. **Collisions.** Static collisions per robot (not during handling), then robot-robot and robot-person overlap tests. Colliding robots go back to their previous pose with zero speed, in up to 3 passes to resolve chains. A person who walked into a robot is put back too.
5. **Rewards and statistics.** Progress (potential difference), collision, fast-near-people, people speed, high load, time and idle terms; the next waypoint; episode counters; the reward and terminal buffers.
6. **Episode end.** The step counter advances. At step 1200 every robot of the map gets `terminal = 1`, the episode is counted, and the map is regenerated in place from its RNG (unless it is recording a replay).
7. **Observations.** `compute_obs` writes every robot's observation (the next map's first observation if the map was just regenerated).

## Exported C API (ctypes)

This is the interface between the two layers. Python binds every function in `gigalog/env.py` (`lib()`), and the `GigaLogEnv` method of the same name wraps it. Defaults and meaning of the setters: [CONFIG.md](CONFIG.md#low-level-setters-gigalogenv).

| Function | Purpose |
|---|---|
| `sim_create(n_envs, mode, fam_mask, n_amr, n_fork, n_ped, seed, obs*, act*, rew*, term*, ctrl*, caution*)` | Allocate a batch and bind the caller-owned buffers above. Reads `GIGALOG_STANDOFF` once as the `standoff` default. Returns NULL (allocating nothing) for a negative count or more than 64 agents per map. |
| `sim_free`, `sim_reset`, `sim_reset_env(i, seed, family)`, `sim_step` | Lifecycle. `sim_reset_env` regenerates map i from a given seed and family (used for held-out maps). `sim_step` writes reward 0 and term 0 for a recording map whose episode has ended. |
| `sim_set_ctrl_refresh` | Re-read the ctrl/caution buffers into the agents |
| `sim_set_weights(w[7])` | Reward weights: coll, ped, prog, pick, drop, time, high |
| `sim_set_shield(on, w)`, `sim_set_shield_p(p)`, `sim_set_keep_static(on)`, `sim_set_guard_twist(on)`, `sim_set_virt_prot(on)`, `sim_set_w_touch(w)`, `sim_set_coll_disc(d)`, `sim_set_obs_motion(obs)`, `sim_set_fixbuf(buf)` | Shield, shield dropout, static guard for unshielded robots, distillation labels |
| `sim_set_assist_lift`, `sim_set_dock(r, h)`, `sim_set_dock_pre`, `sim_set_dock_shape`, `sim_set_dock_spawn`, `sim_set_dock_disc(w, r)` | Handling and docking options |
| `sim_set_people(w_pv, ped_obs)`, `sim_set_ped_gov(on, p)`, `sim_set_pv_stop(k)`, `sim_set_widle(w)` | People and idle options |
| `sim_set_dispatch(n)`, `sim_set_standoff(on)` | Order dispatcher (0 off, 1 Hungarian, 2 greedy); standoff breaker |
| `sim_set_blparams(ctrl, v, n)`, `sim_reset_blparams`, `sim_n_blparams` | Tuned baseline parameters. These are **process-global** (one row per controller), not per batch. |
| `sim_stats(out[19], clear)` | Episode counters summed over maps ([EVALUATION.md](EVALUATION.md#metrics-gigalogmetricsstats)) |
| `sim_set_record(i, on)`, `sim_env_t`, `sim_frame(i, out[nag*13])`, `sim_events(i, ...)`, `sim_map(i, ...)` | Replay export: per-agent frames, events, and the map as a flat float array ([REPLAY_SCHEMA.md](REPLAY_SCHEMA.md)). An out-of-range map index does nothing / returns 0. |
| `sim_set_layout(i, buf, n)`, `sim_map_layout(i, out, cap)`, `sim_station_lists(i, amr, fork, n)` | Custom layouts ([LAYOUTS.md](LAYOUTS.md)): give map i (or every map, i = -1) a layout buffer that `env_reset` builds instead of the generator (format in `csrc/core/layout.h`; returns a negative code for an invalid buffer); export the current map in that format; the stations each robot type can serve |
| `sim_set_threads(n)` | OpenMP threads for `sim_reset` / `sim_step` (`omp_set_num_threads`; n <= 0: no change) |
| `sim_obs_dim` | 220 |

### Build

`gigalog build` (or `make build`, or `gigalog.build()`) runs

```
gcc -O3 -march=native -fopenmp -shared -fPIC -o csrc/libgigalog.so csrc/gigalog.c -lm
```

and only rebuilds when a source is newer than the library. The whole core is one translation unit: `gigalog.c` includes the other sources (why: [CONTRIBUTING.md](../CONTRIBUTING.md#c)). `-march=native` makes results bit-exact only on the same CPU and compiler ([FAQ](FAQ.md#numbers-differ-on-another-machine)).

- `GIGALOG_LIB=/path/to/lib.so` loads a different library. `train.py` copies the library into the run folder at start and sets this, so a rebuild does not affect a running training job.

## Python layers

| Module | Role |
|---|---|
| `gigalog/env.py` | **Low-level batched env** `GigaLogEnv`. It owns the numpy buffers, wraps every setter, `reset`, `reset_env`, `step`, `stats`, and the replay helpers (`frame`, `events`, `map_dict`). It also holds `metrics(stats)`, `MultiEnv` (several batches with different fleet sizes behind one agent axis, for `train.py --fleet_mix`), `build()` / `lib()`, and the name tables `CTRL`, `FAMILIES`, `STAT_KEYS`, `ACT_NVEC`. |
| `gigalog/envs.py` | **Standard wrappers.** `VectorEnv` (Gymnasium-vector style batched arrays) and `ParallelEnv` (PettingZoo parallel API). See [API.md](API.md#environments). |
| `gigalog/layout.py` | Custom YAML layouts: parsing and validation into the C buffer, export of procedural maps, `gigalog layout check / render / export` ([LAYOUTS.md](LAYOUTS.md)) |
| `gigalog/config.py` | `SimConfig`: every simulation/evaluation setting in one place, the shared CLI flags, and the only reader of the legacy `GIGALOG_*` variables. `apply(env)` calls the setters in a fixed order. See [CONFIG.md](CONFIG.md). |
| `gigalog/api.py` | The public functions used by the CLI and by scripts. See [API.md](API.md). |
| `gigalog/cli.py` | The `gigalog` command (`build`, `train`, `eval`, `replay`, `page`, `tune`, `layout`), also `python -m gigalog` |
| `gigalog/policy.py` | `Policy` network (ego+task MLP, rays+clearance MLP, partner encoder with max-pool, 256-unit trunk, multi-discrete head, value head), `LoadedPolicy`, `policy_fn` |
| `gigalog/train.py` | Self-play PPO ([TRAINING.md](TRAINING.md)) |
| `gigalog/fast.py` | Faster CPU learner behind `--fast 1`: chunked data-parallel PPO updates, bfloat16 where supported |
| `gigalog/eval.py` | Held-out evaluation `run()` and the `eval` command ([EVALUATION.md](EVALUATION.md)) |
| `gigalog/replay.py`, `gigalog/media.py` | Replay recording in the viewer schema ([REPLAY_SCHEMA.md](REPLAY_SCHEMA.md)); players, stills and videos through `viewer/` ([viewer/README.md](../viewer/README.md)) |
| `gigalog/tune.py`, `gigalog/blparams.py` | Cross-entropy tuning of the baseline parameters (train maps 100000+, validation maps 200000+), and the parameter names, defaults and bounds |
| `gigalog/page.py`, `gigalog/plots.py` | Results page and plots |

`import gigalog` needs neither torch nor a built library: both are loaded on first use.

### Data flow of an evaluation

```
SimConfig ──apply()──▶ GigaLogEnv setters ──ctypes──▶ Sim (C)
                         │  reset_env(i, 900000 + 1000·ep + i, family)   for i in maps
                         ▼
   loop 1200 steps:  obs (N,220) ──▶ Policy.act (sampled) ──▶ actions (N,4) ──▶ sim_step
                         ▼
   sim_stats ──▶ metrics() ──▶ {"family/ctrl": {"stats":…, "metrics":…}} ──▶ JSON + one printed line per row
```

Baseline controllers need no actions. Their robots ignore the action buffer, and `step(None)` leaves the buffer as it is.
