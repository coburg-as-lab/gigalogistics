"""Public Python API: thin functions over the env, the evaluation harness and the trainer.

    import gigalog
    cfg = gigalog.SimConfig(mode="2.5d", shield=True, assist_lift=True)
    policy = gigalog.load_policy("runs/v5_25d_final.pt")
    res = gigalog.evaluate(policy, cfg, maps=16, episodes=1)     # same numbers / JSON as python -m gigalog.eval
    res = gigalog.run_baselines(cfg, controllers=("safety", "dwb", "fleet"))
    gigalog.record_replay(policy, cfg, family="hall", seed=900007, out="hall.json")
    env = gigalog.make_env(cfg)                                  # VectorEnv (batched arrays)
    penv = gigalog.make_parallel_env(cfg)                        # PettingZoo-parallel style dicts

torch is imported lazily (only load_policy, evaluate / record_replay with a policy, and train need it), so
``import gigalog`` works without torch.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .config import SimConfig
from .env import EP_STEPS, metrics

if TYPE_CHECKING:
    from .envs import ParallelEnv, VectorEnv
    from .policy import LoadedPolicy

PolicyLike = Any
"""A LoadedPolicy, a gigalog.policy.Policy module, a checkpoint path, or None (baselines only)."""


def _cfg(config: SimConfig | Mapping[str, Any] | None, **overrides: Any) -> SimConfig:
    """Normalise a config argument (None = defaults, dict = SimConfig.from_dict) and apply overrides."""
    cfg = config if config is not None else SimConfig()
    if not isinstance(cfg, SimConfig):
        cfg = SimConfig.from_dict(cfg)
    return cfg.replace(**overrides) if overrides else cfg


def load_policy(
    path: str | os.PathLike[str], greedy: bool | None = None, temperature: float | None = None
) -> LoadedPolicy:
    """Load a training checkpoint (a .pt file with a "model" state_dict and the training "args").

    Args:
        path: Checkpoint written by :mod:`gigalog.train`.
        greedy: None = follow ``SimConfig.greedy`` in :func:`evaluate`; True / False = force it.
        temperature: None = follow ``SimConfig.temperature``; a number forces that sampling temperature.

    Returns:
        A :class:`gigalog.policy.LoadedPolicy`: callable ``obs (N, obs_dim) -> actions (N, 4) int32``, with
        ``.model``, ``.ped_obs`` (from the checkpoint's training args), ``.greedy``, ``.temperature`` and
        ``.path``.
    """
    from .policy import LoadedPolicy

    return LoadedPolicy.load(path, greedy=greedy, temperature=temperature)


def _resolve_policy(policy: PolicyLike) -> PolicyLike:
    """Load ``policy`` if it is a checkpoint path (str or os.PathLike); return anything else unchanged."""
    if isinstance(policy, (str, os.PathLike)):
        return load_policy(policy)
    return policy


def _print_row(fam: str, name: str, m: Mapping[str, float], seconds: float) -> None:
    """One line of evaluate(verbose=True) output (the historical gigalog.eval format)."""
    print(
        f"{fam:5s} {name:14s} orders/rh {m['orders_per_rh']:6.1f}  coll/rh {m['coll_per_rh']:5.2f}  "
        f"coll/1k {m['coll_per_1k_orders']:6.1f}  ped-coll/rh {m['coll_ped_per_rh']:4.2f}  "
        f"ovh/rh {m['coll_overhead_per_rh']:4.2f}  "
        f"rack/rh {m['coll_rack_per_rh']:4.2f}  pedviol/rh {m['ped_viol_per_rh']:5.1f}  "
        f"stuck {100 * m['stuck_frac']:4.1f}%  "
        f"highload {100 * m['highload_frac']:4.1f}%  ({seconds:.0f}s)",
        flush=True,
    )


def evaluate(
    policy: PolicyLike = None,
    config: SimConfig | None = None,
    maps: int | None = None,
    episodes: int = 1,
    families: Iterable[str] | None = None,
    controllers: Iterable[str] | None = None,
    seed: int | None = None,
    verbose: bool = False,
    ckpt: str | None = None,
    out: str | None = None,
) -> dict[str, Any]:
    """Evaluate controllers on held-out maps: the same runs, stats and JSON layout as ``python -m gigalog.eval``.

    Map ``i`` of episode ``ep`` is generated from seed ``config.seed + 1000 * ep + i`` (900000+ by default).
    Each episode is 1200 steps (240 s).

    Args:
        policy: LoadedPolicy, Policy module, checkpoint path, or None (baseline controllers only; a "policy"
            controller without a policy drives with all-zero actions, as the old CLI did without --ckpt).
        config: Settings (default ``SimConfig()``).
        maps: Maps per family or layout (default ``config.n_envs``).
        episodes: Episodes per map.
        families: Map families (default ``config.families``). With ``config.layout`` set, the runs go over the
            layout entries instead (one run per distinct entry, keyed ``"<layout name>/<ctrl>"``, or
            ``"<family>/<ctrl>"`` for ``procedural:<family>``) and ``families`` is ignored.
        controllers: Controllers to run (default ``(config.controller,)``). ``"policy+dwb"`` etc. runs a
            50/50 mixed fleet.
        seed: If not None, ``torch.manual_seed(seed)`` right before every (family, controller) run, so each
            run is reproducible on its own. None keeps the old behaviour (torch's global RNG, unseeded).
        verbose: Print one line per run.
        ckpt: Checkpoint path stored in the result (default: the policy's ``.path``).
        out: Also write the result as JSON to this path.

    Returns:
        ``{"mode", "ckpt", "maps", "episodes", "results": {"<family>/<ctrl>": {"stats", "metrics"}}}``.

    Side effects:
        With a policy, calls ``torch.set_num_threads(config.threads)`` as the CLI does. Tuned baseline
        parameters from ``config.baseline_params`` are set process-wide in the C core.
    """
    cfg = _cfg(config)
    policy = _resolve_policy(policy)
    cfg = _policy_overrides(cfg, policy)
    maps = cfg.n_envs if maps is None else maps
    families = list(cfg.families if families is None else families)
    controllers = list((cfg.controller,) if controllers is None else controllers)
    if ckpt is None:
        ckpt = getattr(policy, "path", None)
    seed_torch = None
    if policy is not None:
        import torch

        torch.set_num_threads(cfg.threads)  # the thread count can change float results, so match the CLI
        seed_torch = torch.manual_seed
    groups = _layout_groups(cfg) if cfg.layout else [(fam, cfg, fam) for fam in families]
    res = {}
    for label, gcfg, fam in groups:
        for name in controllers:
            t0 = time.time()
            if seed is not None and seed_torch is not None:
                seed_torch(seed)
            st = _run_one(gcfg, fam, name, policy, maps, episodes)
            m = metrics(st)
            res[f"{label}/{name}"] = {"stats": st, "metrics": m}
            if verbose:
                _print_row(label, name, m, time.time() - t0)
    out_d = {"mode": cfg.mode_id, "ckpt": ckpt, "maps": maps, "episodes": episodes, "results": res}
    if out:
        _write_json(out, out_d, indent=1)
    return out_d


def _layout_groups(cfg: SimConfig) -> list[tuple[str, SimConfig, str]]:
    """One evaluation group per distinct layout entry: (result label, config for it, map family)."""
    from .layout import entry_family, entry_label, load_layout

    groups: list[tuple[str, SimConfig, str]] = []
    seen: set[str] = set()
    fleet = {"n_amr": cfg.n_amr, "n_fork": cfg.n_fork, "n_ped": cfg.n_ped}
    for entry in dict.fromkeys(cfg.layout_entries()):
        fam = entry_family(entry)
        if fam is not None:
            label, gcfg = fam, cfg.replace(layout=None, families=(fam,), **fleet)
        else:
            lay = load_layout(entry)
            label, fam = entry_label(lay), lay.family
            gcfg = cfg.replace(layout=(entry,), families=(fam,), **fleet)
        base, k = label, 2
        while label in seen:
            label, k = f"{base}_{k}", k + 1
        seen.add(label)
        groups.append((label, gcfg, fam))
    return groups


def _policy_overrides(cfg: SimConfig, policy: PolicyLike) -> SimConfig:
    """``cfg`` with the ``greedy`` / ``temperature`` a LoadedPolicy forces (attributes that are not None)."""
    ch: dict[str, Any] = {}
    if policy is not None and getattr(policy, "greedy", None) is not None:
        ch["greedy"] = bool(policy.greedy)
    if policy is not None and getattr(policy, "temperature", None) is not None:
        ch["temperature"] = float(policy.temperature)
    return cfg.replace(**ch) if ch else cfg


def _run_one(cfg: SimConfig, fam: str, name: str, policy: PolicyLike, maps: int, episodes: int) -> dict[str, float]:
    """Summed counters of one (family, controller) evaluation run; ``"policy+dwb"`` is a 50/50 mixed fleet."""
    from .eval import run

    if name.startswith("policy+"):
        ctrl, mixed = "policy", name.split("+")[1]
    else:
        ctrl, mixed = name, None
    return run(
        ctrl,
        fam,
        cfg.mode_id,
        maps,
        policy if ctrl == "policy" else None,
        episodes,
        cfg.threads,
        mixed,
        cfg.n_amr,
        cfg.n_fork,
        cfg.n_ped,
        config=cfg,
    )


def _write_json(path: str, data: Any, **kw: Any) -> None:
    """Write ``data`` as JSON to ``path``, creating its folder (``kw`` goes to ``json.dump``)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, **kw)


def run_baselines(
    config: SimConfig | None = None,
    controllers: Sequence[str] = ("safety", "dwb", "fleet"),
    maps: int | None = None,
    episodes: int = 1,
    families: Iterable[str] | None = None,
    verbose: bool = False,
    out: str | None = None,
) -> dict[str, Any]:
    """Run :func:`evaluate` for the scripted (C) baselines only; same arguments and result layout.

    Tuned parameters come from ``config.baseline_params``. Side effect: they are process-global in the C
    core, so they stay set for later runs in the same process.
    """
    return evaluate(
        None, config, maps=maps, episodes=episodes, families=families, controllers=controllers, verbose=verbose, out=out
    )


def record_replay(
    policy: PolicyLike,
    config: SimConfig | None = None,
    family: str = "hall",
    seed: int = 900007,
    out: str | None = None,
    steps: int = EP_STEPS,
    title: str | None = None,
    label: str | None = None,
    torch_seed: int | None = None,
) -> dict[str, Any]:
    """Record one map as a replay dict (docs/REPLAY_SCHEMA.md).

    All config settings are applied (:meth:`SimConfig.apply`); fleet sizes and caution come from the config
    (a caution range is replaced by its midpoint).

    Args:
        policy: LoadedPolicy / Policy / checkpoint path for the "policy" controller, or None to record the
            baseline named by ``config.controller`` (a "policy" controller with no policy falls back to
            "fleet").
        config: Settings (default ``SimConfig()``).
        family: Map family.
        seed: Map seed (900007 is a held-out hall map).
        out: Also write the replay as compact JSON to this path.
        steps: Steps to record (at most one episode, 1200 steps = 240 s).
        title: Title shown in the viewer.
        label: Policy label stored in ``meta.policy``.
        torch_seed: Seed torch's global RNG before recording (sampled policy actions).

    Returns:
        The replay dict.
    """
    from .replay import record

    cfg = _cfg(config)
    policy = _resolve_policy(policy)
    ctrl = cfg.controller
    fn = None
    if policy is not None:
        ctrl = "policy"
        if torch_seed is not None:
            import torch

            torch.manual_seed(torch_seed)
        from .policy import policy_fn

        pcfg = _policy_overrides(cfg, policy)
        fn = policy_fn(policy, greedy=bool(pcfg.greedy), temp=pcfg.temperature)
    elif ctrl == "policy":
        ctrl = "fleet"
    caution = cfg.caution if not isinstance(cfg.caution, tuple) else sum(cfg.caution) / 2
    rep = record(
        fn,
        family,
        seed,
        mode=cfg.mode_id,
        ctrl=ctrl,
        steps=steps,
        title=title,
        label=label,
        n_amr=cfg.n_amr,
        n_fork=cfg.n_fork,
        n_ped=cfg.n_ped,
        caution=caution,
        config=cfg.replace(controller=ctrl),
        model=policy,
    )
    if out:
        _write_json(out, rep, separators=(",", ":"))
    return rep


def make_env(config: SimConfig | None = None, policy: PolicyLike = None, **overrides: Any) -> VectorEnv:
    """Create a :class:`gigalog.envs.VectorEnv` (batched numpy arrays) for ``config``.

    Args:
        config: Settings (default ``SimConfig()``).
        policy: The policy you will drive it with (LoadedPolicy, Policy module or checkpoint path), so a
            checkpoint trained with the people-cap observation gets it switched on. A path is loaded with
            :func:`load_policy` only to read that setting; load it yourself to drive the env.
        **overrides: SimConfig fields to change.
    """
    from .envs import VectorEnv

    return VectorEnv(_cfg(config, **overrides), policy=_resolve_policy(policy))


def make_parallel_env(config: SimConfig | None = None, policy: PolicyLike = None, **overrides: Any) -> ParallelEnv:
    """Create a :class:`gigalog.envs.ParallelEnv` (PettingZoo parallel API, agents ``"env0/amr0"``, ...).

    Arguments as for :func:`make_env`.
    """
    from .envs import ParallelEnv

    return ParallelEnv(_cfg(config, **overrides), policy=_resolve_policy(policy))


def train(args: Mapping[str, Any] | Sequence[str] | Any = None) -> str:
    """Run PPO self-play training (:func:`gigalog.train.train`).

    Args:
        args: Dict of flag names -> values (e.g. ``{"mode": 1, "run": "runs/x"}``), a list of command-line
            strings, or an argparse.Namespace.

    Returns:
        The run directory.
    """
    from .train import train as _train

    return _train(args)
