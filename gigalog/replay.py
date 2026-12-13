"""Record replays (docs/REPLAY_SCHEMA.md) from the C core, for any controller or a policy.

    python -m gigalog.replay --family hall --seed 900007 --mode 2.5d --ckpt runs/v5_25d_final.pt \
        --shield --assist --out hall.json
    python -m gigalog.replay --family yard --seed 900011 --ctrl fleet --out yard_fleet.json

The replay JSON is played by the three.js viewer (viewer/build.py bundles it into one HTML file).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .config import SimConfig, add_config_args, config_from_args
from .env import DT, EP_STEPS, GigaLogEnv

RECT_KINDS = ["rack", "wall", "trailer", "pallet", "outbuilding", "fence", "overhead", "mezzanine", "column"]
"""``meta.rect_kinds``: names of the ``kind`` codes of ``map.rects``."""
STATION_KINDS = ["rack", "dock", "trailer", "block"]
"""``meta.station_kinds``: names of the ``kind`` codes of ``map.stations``."""
META_STATS = ["orders", "picks", "coll", "coll_static", "coll_agent", "coll_ped", "coll_ovh", "coll_rack", "pedviol"]
"""Counters copied into ``meta.stats``."""


def _apply_settings(env: GigaLogEnv, ctrl: str, config: SimConfig | None, model: Any) -> None:
    """Apply ``config`` to ``env``, or without one the legacy GIGALOG_SHIELD / DOCK / DOCK_PRE / ASSIST."""
    if config is None:
        c = SimConfig.from_environ()
        env.set_shield(c.shield)
        if c.dock:
            env.set_dock(*c.dock)
        if c.dock_pre:
            env.set_dock_pre(True)
        env.set_assist_lift(c.assist_lift)
    else:
        config.apply(env, model=model, controller=ctrl)


def _run_recording(
    env: GigaLogEnv, policy_fn: Callable[[np.ndarray], np.ndarray] | None, steps: int
) -> tuple[list[list[list[float]]], list[dict[str, Any]]]:
    """Step map 0 for up to ``steps`` steps (stopping at the episode end); returns the frames and events."""
    frames, events = [], []
    obs = env.obs
    events += env.events(0)
    for _ in range(steps):
        fr = env.frame(0)
        frames.append([[round(float(v), 3) for v in row] for row in fr])
        act = policy_fn(obs) if policy_fn is not None else None
        env.step(act)
        events += env.events(0)
        if env.env_t(0) >= EP_STEPS:
            break
    return frames, events


def _add_order_points(events: list[dict[str, Any]], stations: list[list[float]]) -> None:
    """Give every order event its ``pick`` and ``drop`` points ``[x, y, z]`` (schema form)."""
    for ev in events:
        if ev["type"] == "order":
            p, d = stations[ev["pick_station"]], stations[ev["drop_station"]]
            ev["pick"] = [p[0], p[1], p[3]]
            ev["drop"] = [d[0], d[1], d[3]]


def _map_name(lay: Any, family: str) -> str:
    """Map name for titles: the layout name, else the family."""
    return family if lay is None or isinstance(lay, str) else str(lay.name)


def record(
    policy_fn: Callable[[np.ndarray], np.ndarray] | None,
    family: str,
    seed: int,
    mode: int = 0,
    ctrl: str = "policy",
    steps: int = EP_STEPS,
    title: str | None = None,
    label: str | None = None,
    n_amr: int = 8,
    n_fork: int = 5,
    n_ped: int = 4,
    caution: float = 0.5,
    config: SimConfig | None = None,
    model: Any = None,
) -> dict[str, Any]:
    """Record one map for up to ``steps`` steps of 0.2 s (recording stops at the end of the episode, 1200 steps).

    Args:
        policy_fn: ``obs (num_agents, OBS_DIM) -> actions (num_agents, 4)``, or None for baseline controllers.
        family: Map family.
        seed: Map seed.
        mode: 0 = 2D, 1 = 2.5D.
        ctrl: Controller for every robot.
        steps: Steps to record.
        title: Replay title (default ``"<label or ctrl> · <family> map"``).
        label: Stored as ``meta.policy`` (default ``ctrl``).
        n_amr: AMRs on the map.
        n_fork: Forklifts on the map.
        n_ped: People on the map.
        caution: Caution of every robot.
        config: None (legacy) applies only GIGALOG_SHIELD / DOCK / DOCK_PRE / ASSIST from the environment,
            as this function always did. A SimConfig applies all of its settings (:meth:`SimConfig.apply`);
            with ``config.layout`` the map uses the first layout entry and ``family`` is replaced by its family.
        model: Policy model whose ``ped_obs`` decides the people-cap observation when ``config`` is given.

    Returns:
        The replay dict: ``meta``, ``map``, ``agents``, ``frames`` (one per step, one row per agent) and
        ``events``.
    """
    env = GigaLogEnv(
        n_envs=1,
        mode=mode,
        families=(family,),
        seed=seed,
        ctrl=ctrl,
        n_amr=n_amr,
        n_fork=n_fork,
        n_ped=n_ped,
        caution=(caution, caution),
    )
    try:
        _apply_settings(env, ctrl, config, model)
        lay = env.layouts[0]  # a custom layout (config.layout) replaces the family
        if lay is not None:
            family = lay if isinstance(lay, str) else lay.family
        env.set_record(0, True)
        env.reset_env(0, seed, family)
        frames, events = _run_recording(env, policy_fn, steps)
        st = env.stats()
        mp = env.map_dict(0)
    finally:
        env.close()
    _add_order_points(events, mp["stations"])
    types = ["amr"] * n_amr + ["forklift"] * n_fork + ["ped"] * n_ped
    rep: dict[str, Any] = {
        "meta": {
            "title": title or f"{label or ctrl} · {_map_name(lay, family)} map",
            "policy": label or ctrl,
            "seed": seed,
            "dt": DT,
            "family": family,
            "mode": "2.5d" if mode == 1 else "2d",
            "stats": {k: st[k] for k in META_STATS},
            "rect_kinds": list(RECT_KINDS),
            "station_kinds": list(STATION_KINDS),
        },
        "map": {k: mp[k] for k in ("width", "height", "zones", "rects", "racks", "stations")},
        "agents": [{"id": i, "type": t} for i, t in enumerate(types)],
        "frames": frames,
        "events": events,
    }
    if lay is not None and not isinstance(lay, str):
        rep["meta"]["layout"] = lay.name
    return rep


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Command line of ``python -m gigalog.replay`` / ``gigalog replay``."""
    p = argparse.ArgumentParser(
        prog=prog,
        description="Record one replay JSON (docs/REPLAY_SCHEMA.md) for the viewer.",
        epilog="Legacy GIGALOG_* environment variables are still read as defaults; flags override them.",
    )
    p.add_argument("--family", default="hall", choices=("hall", "yard", "site"), help="map family (default hall)")
    p.add_argument("--seed", type=int, default=900007, help="map seed (default 900007, a held-out hall map)")
    p.add_argument("--ckpt", default=None, help="policy checkpoint; without it --ctrl must be a baseline")
    p.add_argument(
        "--ctrl",
        default=None,
        help="controller: policy (needs --ckpt), safety, dwb, fleet, fleet2 (default: policy with --ckpt, else fleet)",
    )
    p.add_argument("--steps", type=int, default=EP_STEPS, help=f"steps to record (default {EP_STEPS} = one episode)")
    p.add_argument("--title", default=None, help="replay title shown in the viewer")
    p.add_argument("--label", default=None, help="policy label stored in meta.policy")
    p.add_argument("--torch-seed", dest="torch_seed", type=int, default=None, help="torch seed for action sampling")
    p.add_argument("--out", required=True, help="output replay JSON")
    add_config_args(p)
    return p


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    """Record one replay and write it to ``--out``."""
    a = build_parser(prog).parse_args(argv)
    from .api import load_policy, record_replay

    cfg = config_from_args(a)
    ctrl = a.ctrl or ("policy" if a.ckpt else "fleet")
    pol = load_policy(a.ckpt) if a.ckpt and ctrl == "policy" else None
    if ctrl == "policy" and pol is None:
        raise SystemExit("--ctrl policy needs --ckpt")
    record_replay(
        pol,
        cfg.replace(controller=ctrl),
        family=a.family,
        seed=a.seed,
        out=a.out,
        steps=a.steps,
        title=a.title,
        label=a.label,
        torch_seed=a.torch_seed,
    )
    print("wrote", a.out)


if __name__ == "__main__":
    main()
