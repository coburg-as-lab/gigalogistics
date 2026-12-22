# Python API and command line

This page is the reference for the public interface: everything exported by `import gigalog`, and the
`gigalog` command. How the pieces fit together is in [ARCHITECTURE.md](ARCHITECTURE.md); what each setting
does is in [CONFIG.md](CONFIG.md).

`import gigalog` needs neither torch nor a built C library. The library is compiled on first use (gcc with
OpenMP), and torch is imported only by the functions that need a policy.

| Name | Kind | Summary |
|---|---|---|
| [`SimConfig`](#simconfig) | dataclass | Every simulation/evaluation setting |
| [`make_env`](#make_env-and-vectorenv), `VectorEnv` | function, class | Batched env over all robots of all maps (Gymnasium-vector style) |
| [`make_parallel_env`](#make_parallel_env-and-parallelenv), `ParallelEnv` | function, class | One dict entry per robot (PettingZoo parallel API) |
| [`load_policy`](#load_policy) | function | Load a training checkpoint as a callable policy |
| [`evaluate`](#evaluate) | function | Held-out evaluation, same numbers and JSON as `gigalog eval` |
| [`run_baselines`](#run_baselines) | function | `evaluate` for the scripted baselines only |
| [`record_replay`](#record_replay) | function | Record one map as a replay for the viewer |
| [`train`](#train) | function | PPO self-play training, same as `gigalog train` |
| [`metrics`](#metrics) | function | Per robot-hour rates from summed stats |
| [`load_layout`](#load_layout), `Layout`, `LayoutError` | function, class, exception | Parse and validate a custom YAML map layout |
| `GigaLogEnv` | class | Low-level batched ctypes env (all setters; see [ARCHITECTURE.md](ARCHITECTURE.md#python-layers)) |
| `build(force=False)` | function | Compile `csrc/libgigalog.so` if a source is newer |
| `DT`, `EP_STEPS`, `STAT_KEYS` | constants | 0.2 s, 1200 steps, the 19 stat names |

The examples on this page run from any directory with the repository on `PYTHONPATH` (or after
`pip install -e .`). The ones that load a policy expect the final checkpoints in `runs/`
([REPRODUCE.md](REPRODUCE.md#2-get-the-checkpoints)). They use small sizes so that each runs in seconds.

## SimConfig

```python
gigalog.SimConfig(
    mode="2d",
    families=("hall", "yard", "site"),
    n_envs=16,
    n_amr=8,
    n_fork=5,
    n_ped=4,
    seed=900000,
    threads=4,
    controller="policy",
    shield=False,
    static_only=False,
    assist_lift=False,
    dock=None,
    dock_pre=False,
    dispatch=0,
    baseline_params=None,
    ped_gov=0,
    ped_obs=None,
    standoff=True,
    caution=0.5,
    greedy=False,
    temperature=1.0,
    fault_split=False,
    obs_v2=False,
    guard_twist=False,
    layout=None,
)
```

The meaning of each field, its CLI flag and its legacy environment variable are in the
[CONFIG.md table](CONFIG.md#simulation--evaluation-settings). The constructor validates and normalises:
`mode` accepts `"2d"`, `"2.5d"`, `0`, `1` and is stored as `"2d"` / `"2.5d"`; `families` accepts a
comma-separated string; `dock` accepts `"R,H"` or a tuple. It raises `ValueError` for an unknown mode,
family or controller, an empty `families`, a `dispatch` other than 0 / 1 / 2, a negative fleet size, or more
than 64 robots and people per map (the C core's limit). `layout` accepts a path, a list or a comma-separated
string of YAML paths and `procedural:<family>` entries and is stored as a tuple (or `None`). The layout files
are loaded and validated right away (`gigalog.LayoutError`, a `ValueError`). Fleet counts left at their
defaults are taken from the layout, and other values must match it ([LAYOUTS.md](LAYOUTS.md#spawning-and-self-play)).

| Method | Returns |
|---|---|
| `cfg.replace(**changes)` | A copy with some fields changed |
| `cfg.mode_id` | 0 (2D) or 1 (2.5D), as the C core wants it |
| `SimConfig.from_environ(environ=None, **overrides)` | A config from the legacy `GIGALOG_*` variables |
| `cfg.to_dict()`, `SimConfig.from_dict(d)` | Plain dict round trip (unknown keys raise `KeyError`) |
| `cfg.to_json(path=None)`, `SimConfig.from_json(s_or_path)` | JSON round trip |
| `cfg.make_raw_env()` | A bare `GigaLogEnv` for this config, setters not applied yet |
| `cfg.apply(env, model=None)` | Call the `GigaLogEnv` setters for this config, in a fixed order |
| `cfg.apply_controllers(env)` | Set every robot's controller and caution |
| `cfg.layout_entries()` | The layout entries as a tuple (empty for procedural maps) |

```python
import gigalog

cfg = gigalog.SimConfig(mode="2.5d", shield=True, assist_lift=True)
off = cfg.replace(static_only=True)  # the shield-off protocol
print(off.mode, off.mode_id, off.to_dict()["static_only"])
assert gigalog.SimConfig.from_json(off.to_json()) == off
```

## Environments

Both env classes expose only the **robots** as agents; people are simulated inside C
([glossary](GLOSSARY.md)). The observation of one robot is a `float32` vector of 220 values, and its action
is 4 integers `[accel 0-4, steer 0-6, mast 0-2, interact 0-1]`. The layouts are in
[SIM_RULES.md](SIM_RULES.md#observation-per-robot-obs_dim--220-float32).

**Episode end (both classes).** Robots never terminate on their own: collisions, people violations and
being stuck cost reward but do not end anything, so `terminated` is always `False`. Every map ends after
1200 steps (240 s), which is reported as `truncated = True` for all its robots. The C core resets the map
inside the same step ("same-step" autoreset): the observation returned with `truncated` is already the first
observation of the next episode, and the reward of that step still belongs to the finished one. Treat
truncation as the end of an episode when you bootstrap values, as `gigalog.train` does. Maps reset together
stay in lock-step, so they all truncate on the same step.

### make_env and VectorEnv

`gigalog.make_env(config=None, policy=None, **overrides) -> VectorEnv`

All robots of `config.n_envs` maps as one batch. Pass the policy you will drive it with (a `LoadedPolicy`, a
`Policy` or a checkpoint path), so that a checkpoint trained with the people-cap observation gets it switched
on. Keyword overrides are applied to the config.

| Member | Meaning |
|---|---|
| `num_agents`, `n_envs`, `robots_per_env`, `obs_dim` | N robots in total = maps x (n_amr + n_fork); 220 |
| `observation_space`, `action_space` | Spaces of one robot: `Box((220,))`, `MultiDiscrete([5, 7, 3, 2])` (from gymnasium if installed, otherwise light fallbacks with the same `.shape`, `.nvec`, `.sample()`, `.contains()`). `single_*` are aliases. |
| `agent_ids`, `agent_types`, `is_forklift`, `env_index` | Per robot: name (`"env0/amr0"`), `"amr"`/`"forklift"`, bool, map index. In each map the AMRs come first, then the forklifts. |
| `reset(seed=None, options=None) -> (obs, info)` | Reset all maps and clear the stats. With `seed`, map i is built from `seed + i` with family `families[i % len(families)]` (or `options["families"]`). Without it, maps come from each map's own RNG stream. |
| `step(actions=None) -> (obs, rewards, terminated, truncated, info)` | `actions`: int array (N, 4) with every value in `[0, nvec)` of its head (else `ValueError`, nothing is stepped), or `None` to keep the previous actions (baseline controllers ignore them anyway). Returns copies; `info["episode_end_envs"]` lists the maps that just ended. |
| `stats(clear=True)` | The 19 summed counters since the last clear (input of [`metrics`](#metrics)) |
| `env_t(i)` | Steps taken in map i's current episode |
| `raw` | The underlying `GigaLogEnv` (live C buffers `raw.obs`, `raw.rewards`, `raw.terminals`) |
| `close()` | Free the C side; also a context manager |

```python
import numpy as np

import gigalog

cfg = gigalog.SimConfig(mode="2d", n_envs=2, n_amr=3, n_fork=2, threads=1)
with gigalog.make_env(cfg) as env:
    obs, info = env.reset(seed=900000)
    print(obs.shape, env.action_space.nvec)  # (10, 220) [5 7 3 2]
    rng = np.random.default_rng(0)
    for _ in range(100):
        actions = rng.integers(0, env.action_space.nvec, size=(env.num_agents, 4))
        obs, rew, terminated, truncated, info = env.step(actions)
    print(gigalog.metrics(env.stats())["orders_per_rh"])
```

### make_parallel_env and ParallelEnv

`gigalog.make_parallel_env(config=None, policy=None, **overrides) -> ParallelEnv`

The PettingZoo parallel API over a `VectorEnv` (it passes pettingzoo's `parallel_api_test`; pettingzoo itself
is optional). Every dict is keyed by agent name: `"env0/amr0"`, ..., `"env0/forklift0"`, ..., `"env1/amr0"`.

| Member | Meaning |
|---|---|
| `possible_agents`, `agents` | All robot names; the live list. After the 1200-step time limit `agents` is empty until `reset()`. |
| `observation_space(agent)`, `action_space(agent)` | Per-robot spaces (the same for every robot) |
| `reset(seed=None, options=None) -> (observations, infos)` | As `VectorEnv.reset`; `infos[a] = {"type": "amr"/"forklift", "env": map index}` |
| `step(actions) -> (observations, rewards, terminations, truncations, infos)` | `actions`: dict name -> 4 ints. Every live policy robot needs an action. |
| `state()` | All robots' observations stacked, (N, 220) |
| `stats(clear=True)`, `close()` | As in `VectorEnv` |

```python
import gigalog

penv = gigalog.make_parallel_env(gigalog.SimConfig(n_envs=1, n_amr=2, n_fork=1, threads=1))
observations, infos = penv.reset(seed=900000)
actions = {a: penv.action_space(a).sample() for a in penv.agents}
observations, rewards, terminations, truncations, infos = penv.step(actions)
print(sorted(rewards))  # ['env0/amr0', 'env0/amr1', 'env0/forklift0']
penv.close()
```

## load_policy

`gigalog.load_policy(path, greedy=None, temperature=None) -> LoadedPolicy`

Loads a checkpoint written by training (`{"model": state_dict, "step", "args", "dock_u", "lagm"}`; older ones
have no `lagm`) onto the CPU
(`map_location="cpu"`, `weights_only=True`; `path` may be a `str` or `os.PathLike`). The result is
callable: `policy(obs)` maps observations (N, 220) to sampled actions (N, 4) int32. Attributes: `model` (the
torch `Policy`), `ped_obs` (whether it was trained with the people-cap observation), `greedy` (`None` =
follow `SimConfig.greedy`), `temperature` (`None` = follow `SimConfig.temperature`; a number forces that
sampling temperature of the motion and mast heads), `args` (the training flags of its last stage), `path`.
At the lower level, `Policy.act(x, greedy=False, temp=1.0)` and `gigalog.policy.policy_fn(model, greedy=False,
temp=1.0)` take the temperature directly.

Building the network draws from torch's global RNG (weight initialisation). If you seed torch for
reproducible sampling, seed it **after** `load_policy` ([FAQ](FAQ.md#seeded-policy-runs-do-not-repeat)).

```python
import gigalog

policy = gigalog.load_policy("runs/v5_2d_final.pt")
with gigalog.make_env(gigalog.SimConfig(n_envs=1, threads=1), policy=policy) as env:
    obs, _ = env.reset(seed=900000)
    for _ in range(50):
        obs, rew, term, trunc, info = env.step(policy(obs))
print(policy.args["mode"], policy.ped_obs)
```

## evaluate

```python
gigalog.evaluate(policy=None, config=None, maps=None, episodes=1, families=None, controllers=None,
                 seed=None, verbose=False, ckpt=None, out=None) -> dict
```

Runs the [evaluation protocol](EVALUATION.md#protocol) and returns exactly what `gigalog eval` writes to its JSON.

- `policy`: a `LoadedPolicy`, a `Policy` module, a checkpoint path, or `None` for baselines only.
- `config`: settings (default `SimConfig()`). `maps` defaults to `config.n_envs`, `families` to `config.families`, `controllers` to `(config.controller,)`. A controller `"policy+dwb"` (or another baseline) makes half the robots of each map baseline robots.
- `seed`: if given, `torch.manual_seed(seed)` before every (family, controller) run, so each run repeats exactly. `None` keeps torch's global RNG unseeded (how the published files were made).
- `verbose`: print one line per row, as the CLI does. `out`: also write the JSON there.

Map i of episode ep uses seed `config.seed + 1000·ep + i` (900000+, the held-out maps).

With `config.layout` set, the runs go over the distinct layout entries instead of `families`, each on all
`maps` maps. The keys are `"<layout name>/<controller>"`, or `"<family>/<controller>"` for a
`procedural:<family>` entry.

Returns `{"mode", "ckpt", "maps", "episodes", "results": {"<family>/<controller>": {"stats": {...}, "metrics": {...}}}}`.

```python
import gigalog

cfg = gigalog.SimConfig(mode="2.5d", shield=True, assist_lift=True, threads=1)
policy = gigalog.load_policy("runs/v5_25d_final.pt")
res = gigalog.evaluate(policy, cfg, maps=1, families=["hall"], seed=0)
m = res["results"]["hall/policy"]["metrics"]
print(f"{m['orders_per_rh']:.1f} orders/rh, {m['coll_per_rh']:.2f} collisions/rh")
```

## run_baselines

```python
gigalog.run_baselines(config=None, controllers=("safety", "dwb", "fleet"), maps=None, episodes=1,
                      families=None, verbose=False, out=None) -> dict
```

`evaluate` with no policy. Tuned parameters come from `config.baseline_params` (a JSON path or a dict).
They are global to the process in the C core, so applying a config sets them absolutely: `SimConfig.apply`
(called by `evaluate`, `run_baselines`, `make_env` and the other entry points) first restores the defaults and
then sets the config's `baseline_params`, if any. A config without `baseline_params` therefore always runs the
hand-set defaults, whatever ran before it in the process; the most recently applied config wins for every env
that is still open.

```python
import gigalog

cfg = gigalog.SimConfig(mode="2d", shield=True, threads=1)
res = gigalog.run_baselines(cfg, controllers=("dwb", "fleet"), maps=1, families=["yard"])
print({k: round(v["metrics"]["orders_per_rh"], 1) for k, v in res["results"].items()})
```

## record_replay

```python
gigalog.record_replay(policy, config=None, family="hall", seed=900007, out=None, steps=1200, title=None,
                      label=None, torch_seed=None) -> dict
```

Records one map as a replay dict ([REPLAY_SCHEMA.md](REPLAY_SCHEMA.md)) and writes it to `out` as compact
JSON if given. With `policy=None` it records the baseline named by `config.controller` (`"fleet"` if that is
`"policy"`). `viewer/build.py` turns one or more replay files into a self-contained HTML player
([viewer/README.md](../viewer/README.md)).

```python
import gigalog

cfg = gigalog.SimConfig(mode="2.5d", shield=True, assist_lift=True, controller="dwb")
rep = gigalog.record_replay(None, cfg, family="yard", seed=900011, steps=50, out="yard_dwb.json")
print(rep["meta"]["family"], len(rep["frames"]), "frames")
```

## train

`gigalog.train(args=None) -> str`

Runs PPO self-play ([TRAINING.md](TRAINING.md)) and returns the run directory. `args` is a dict of training
flag names to values (`{"run": "runs/x", "mode": 1}`), a list of command-line strings, or an
`argparse.Namespace`. All flags are listed in [CONFIG.md](CONFIG.md#training-flags-python--m-gigalogtrain--gigalog-train).
Training writes a snapshot of the C library, `args.json`, `log.csv` and checkpoints into the run folder, and
frees its env when it ends. `"resume": 1` continues an interrupted run in the same folder
([CONFIG.md](CONFIG.md#training-flags-python--m-gigalogtrain--gigalog-train)). `gigalog.train` stays callable
after `import gigalog.train` (that import replaces the package attribute with the module, which is callable).

```python
import gigalog

run_dir = gigalog.train(
    {
        "run": "/tmp/gigalog_smoke",
        "mode": 0,
        "envs": 2,
        "amr": 2,
        "fork": 1,
        "horizon": 16,
        "minibatch": 32,
        "steps": 400,
        "threads": 1,
    }
)
print(run_dir)
```

## load_layout

`gigalog.load_layout(path_or_dict) -> Layout`

Parses and validates a custom map layout ([LAYOUTS.md](LAYOUTS.md)) and raises `gigalog.LayoutError` (a
`ValueError`) with the file, the element and the problem. A `Layout` has `name`, `family`, `width`,
`height`, `fleet` (or `None`), `buffer` (the float32 array for the C core), `source`, `warnings`, and the
methods `counts()`, `decode()` and `summary()`. You rarely need it directly: `SimConfig(layout=...)` loads
the files, and `GigaLogEnv.set_layout(layout, index=-1)` takes a `Layout` or a path.

More helpers are in `gigalog.layout`: `export_procedural(family, seed, fleet=None)` (YAML text of a
procedural map), `build_report(layout)` (stations each robot type can serve in 2D / 2.5D) and
`render(layout, out)` (top-down picture).

```python
import gigalog
from gigalog.layout import build_report

lay = gigalog.load_layout("layouts/minimal.yaml")
print(lay.summary())
print(build_report(lay)["2.5d"])  # {'stations': 18, 'amr': 4, 'forklift': 18, 'dropped': []}
```

## metrics

`gigalog.metrics(stats, dt=0.2) -> dict`

Turns the summed counters (`env.stats()`, or `"stats"` in an evaluation result) into rates per robot-hour.
The keys and their definitions are in [EVALUATION.md](EVALUATION.md#metrics-gigalogmetricsstats).

## Command line

`gigalog <command> [flags]`, also `python -m gigalog <command>`. The old module entry points
(`python -m gigalog.eval`, `.train`, `.replay`, `.page`, `.tune`) take the same flags and still work.
`gigalog <command> --help` is authoritative.

| Command | What it does | Main flags |
|---|---|---|
| `build` | Compile `csrc/libgigalog.so` (skipped if up to date) and print its path | `--force` |
| `eval` | Evaluate a checkpoint and/or baselines on held-out maps; writes JSON, prints one line per row | `--ckpt PATH`, `--ctrls policy,safety,dwb,fleet` (default; also `fleet2`, `policy+<baseline>`), `--maps 16`, `--episodes 1`, `--families hall,yard,site`, `--out results/eval.json`, `--threads 4`, `--seed N`, plus the simulation settings below |
| `replay` | Record one map as a replay JSON | `--out PATH` (required), `--family hall`, `--seed 900007`, `--ckpt PATH`, `--ctrl NAME` (default policy with `--ckpt`, else fleet), `--steps 1200`, `--title`, `--label`, `--torch-seed N`, plus the simulation settings below |
| `train` | PPO self-play | the training flags ([CONFIG.md](CONFIG.md#training-flags-python--m-gigalogtrain--gigalog-train)) |
| `tune` | Cross-entropy tuning of one baseline's parameters | `--ctrl` and `--out` (required), `--mode 1`, `--families`, `--maps`, `--val_maps 10`, `--pop 12`, `--elite 4`, `--gens 8`, `--sigma 0.25`, `--topk 3`, `--threads 1`, `--dispatch`, `--seed 0`, `--init LOG` |
| `page` | Build the results page `index.html` | `--site DIR` (required), `--template HTML` |
| `layout` | Custom YAML layouts ([LAYOUTS.md](LAYOUTS.md)) | `export --family F --seed S -o OUT` (a procedural map as YAML; `--amr`, `--fork`, `--ped`, `--name`), `check FILE...` (validate, summary, usable stations; `--no-build`), `render FILE -o OUT.png` |

**Simulation settings** (shared by `eval` and `replay`; each overrides its legacy `GIGALOG_*` variable):
`--mode 2d|2.5d`, `--shield/--no-shield`, `--static-only/--no-static-only`, `--assist/--no-assist`,
`--dock R,H`, `--dock-pre/--no-dock-pre`, `--dispatch 0|1|2`, `--baseline-params JSON`, `--ped-gov N`,
`--ped-obs/--no-ped-obs`, `--greedy/--no-greedy`, `--temperature T`, `--caution C|LO,HI`,
`--standoff/--no-standoff`, `--fault-split/--no-fault-split`, `--obs-v2/--no-obs-v2`, `--guard-twist/--no-guard-twist`, `--layout YAML` (repeatable),
`--n-amr N`, `--n-fork N`, `--n-ped N`. Their meaning: [CONFIG.md](CONFIG.md#simulation--evaluation-settings).
A layout given to `replay` replaces `--family` (the first entry is recorded).

```bash
gigalog eval --mode 2.5d --ckpt runs/v5_25d_final.pt --ctrls policy --shield --assist --maps 2 --threads 1 --out /tmp/p.json
gigalog eval --mode 2d --ctrls dwb,fleet --shield --maps 1 --families hall --threads 1 --out /tmp/bl.json
gigalog replay --mode 2.5d --ckpt runs/v5_25d_final.pt --shield --assist --steps 100 --out /tmp/hall.json
```
