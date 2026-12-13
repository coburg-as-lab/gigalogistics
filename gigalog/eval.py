"""Evaluation harness: the policy and the scripted baselines on held-out maps.

Held-out maps use seeds never seen in training (900000+), for every map family. The self-play policy is
sampled, as trained, by default.

python -m gigalog.eval --ckpt runs/phase1/model.pt --mode 0 --out results/eval.json
gigalog eval --mode 2.5d --ckpt runs/v5_25d_final.pt --shield --assist --ctrls policy

Settings come from the legacy GIGALOG_* environment variables (see gigalog.config) and are overridden
by the named flags (--shield, --static-only, --assist, --dock R,H, ...). The Python entry point is
gigalog.evaluate(); run() below keeps its signature (scripts/scaling.py imports it).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from typing import Any

from .config import HELDOUT_SEED0, SimConfig, add_config_args, config_from_args, parse_mode  # noqa: F401
from .env import CTRL, EP_STEPS, FAM_NAMES, GigaLogEnv, metrics  # noqa: F401  (re-exported for old imports)


def __getattr__(name: str) -> Any:
    """Old module constants ``SHIELD`` / ``GREEDY``, now read from the environment when accessed.

    They used to be frozen at import time while every other GIGALOG_* variable was read at call time;
    every setting is now read at call time (:meth:`SimConfig.from_environ`).
    """
    if name in ("SHIELD", "GREEDY"):
        return getattr(SimConfig.from_environ(), name.lower())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run(
    ctrl: str,
    family: str,
    mode: str | int,
    n_maps: int,
    model: Any = None,
    episodes: int = 1,
    threads: int = 4,
    mixed_with: str | None = None,
    n_amr: int = 8,
    n_fork: int = 5,
    n_ped: int = 4,
    ped_obs: bool | None = None,
    config: SimConfig | None = None,
) -> dict[str, float]:
    """Run one controller on ``n_maps`` held-out maps of one family and return the summed stats.

    Map ``i`` of episode ``ep`` is generated from seed ``config.seed + 1000 * ep + i`` (900000+ by default);
    each episode is 1200 steps (240 s). The signature is kept for older scripts (scripts/scaling.py).

    Args:
        ctrl: Controller for every robot (``policy``, ``safety``, ``dwb``, ``fleet``, ``fleet2``).
        family: Map family.
        mode: ``"2d"`` / ``"2.5d"`` or 0 / 1.
        n_maps: Maps simulated in parallel.
        model: Policy for the ``policy`` controller (None = all-zero actions).
        episodes: Episodes per map.
        threads: OpenMP threads.
        mixed_with: Baseline that drives about half of the robots (``"policy+dwb"`` in eval terms).
        n_amr: AMRs per map.
        n_fork: Forklifts per map.
        n_ped: People per map.
        ped_obs: Force the people-cap observation on / off (None = from the config or the checkpoint).
        config: Settings. None reads the GIGALOG_* environment variables at call time. The explicit
            arguments above take precedence.

    Returns:
        Counters summed over all maps and episodes (see :data:`gigalog.env.STAT_KEYS`).
    """
    if config is None:
        config = SimConfig.from_environ()
    cfg = config.replace(
        mode=parse_mode(mode),
        families=(family,),
        n_envs=n_maps,
        threads=threads,
        controller=ctrl,
        n_amr=n_amr,
        n_fork=n_fork,
        n_ped=n_ped,
    )
    env = cfg.make_raw_env()
    cfg.apply(env, model=model, ped_obs=ped_obs)
    cfg.apply_controllers(env, mixed_with=mixed_with)
    if model is not None:
        from .policy import policy_fn

        f = policy_fn(model, greedy=cfg.greedy, temp=cfg.temperature)
    else:
        f = None
    tot: dict[str, float] | None = None
    for ep in range(episodes):
        for i in range(n_maps):
            env.reset_env(i, cfg.seed + 1000 * ep + i, family)
        env.stats(clear=True)
        obs = env.obs
        for _ in range(EP_STEPS):
            env.step(f(obs) if f is not None else None)
        st = env.stats(clear=True)
        tot = st if tot is None else {k: tot[k] + st[k] for k in st}
    env.close()
    assert tot is not None, "episodes must be >= 1"
    return tot


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Command line of ``python -m gigalog.eval`` / ``gigalog eval``."""
    p = argparse.ArgumentParser(
        prog=prog,
        description="Evaluate the policy and/or the scripted baselines on held-out maps (seeds 900000+).",
        epilog="Legacy GIGALOG_* environment variables are still read as defaults; flags override them.",
    )
    p.add_argument("--ckpt", default=None, help="policy checkpoint (.pt written by gigalog.train)")
    p.add_argument("--maps", type=int, default=16, help="held-out maps per family (default 16)")
    p.add_argument("--episodes", type=int, default=1, help="episodes per map, 1200 steps = 240 s each (default 1)")
    p.add_argument("--families", default="hall,yard,site", help="comma-separated map families (default hall,yard,site)")
    p.add_argument(
        "--ctrls",
        default="policy,safety,dwb,fleet",
        help="comma-separated controllers: policy, safety, dwb, fleet, fleet2, or policy+<baseline> for "
        "a 50/50 mixed fleet (default policy,safety,dwb,fleet)",
    )
    p.add_argument("--out", default="results/eval.json", help="output JSON (default results/eval.json)")
    p.add_argument("--threads", type=int, default=4, help="OpenMP and torch threads (default 4)")
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="torch seed for policy action sampling, re-applied before every (family, controller) run "
        "(default: unseeded, as before)",
    )
    add_config_args(p, mode_default="0")
    return p


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    """Evaluate and write the result JSON to ``--out``."""
    a = build_parser(prog).parse_args(argv)
    import torch

    from .api import evaluate, load_policy

    torch.set_num_threads(a.threads)
    model = load_policy(a.ckpt) if a.ckpt else None
    cfg = config_from_args(a, base=SimConfig.from_environ(), threads=a.threads)
    res = evaluate(
        model,
        cfg,
        maps=a.maps,
        episodes=a.episodes,
        families=a.families.split(","),
        controllers=a.ctrls.split(","),
        seed=a.seed,
        verbose=True,
        ckpt=a.ckpt,
    )
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fo:
        json.dump(res, fo, indent=1)


if __name__ == "__main__":
    main()
