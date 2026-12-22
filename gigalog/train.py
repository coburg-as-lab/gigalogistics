"""Self-play PPO for GigaLogistics (CleanRL / PufferLib style, CPU friendly).

One shared policy drives every AMR and forklift. A fraction of the robots (``--mixed``) is driven by the
scripted baselines, as other vendors' robots that do not coordinate, and is masked out of the loss.
A per-robot caution in [0, 1] scales the safety penalties and is part of the observation (GigaFlow-style
reward conditioning). Curricula ramp the collision penalty, the shield / governor dropout, the shield
cost and the strict-docking tolerances over the first ``--ramp`` fraction of training.

Entry points: ``python -m gigalog.train`` / ``gigalog train`` (:func:`main`) and :func:`train`.

A run folder holds ``args.json``, ``log.csv`` (one row every 5 updates), ``model.pt`` (latest),
``model_<N>M.pt`` (every ``--save_every`` updates; see :func:`periodic_checkpoint_name`) and
``libgigalog.so``, a private snapshot of the C core. A checkpoint is
``{"model": state_dict, "step": robot_steps, "args": vars(args), "dock_u": progress, "lagm": multiplier}``
(``lagm``: the adaptive cost multiplier of ``--lag_target``, 1.0 without it). With ``--resume 1``
the run also keeps ``train_state.pt`` (optimiser and RNG state) and can be continued after an interruption
by running the same command again.

Determinism: with a fixed ``--seed`` and ``--threads`` a run is bit-reproducible. The torch and numpy
random streams are consumed in a fixed order (model init, then per update: action sampling during the
rollout, population resampling at episode ends, minibatch permutations), so code changes here must keep
that order.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import shutil
import sys
import time
import types
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

import numpy as np
import torch

from .config import add_dashed_argument, mode_arg
from .env import LIB, GigaLogEnv, MultiEnv, metrics
from .fast import FastLearner
from .policy import Policy, load_checkpoint

TrainEnv = GigaLogEnv | MultiEnv

LOG_EVERY = 5
"""Updates between log.csv rows."""
_PRINT_KEYS = (
    "step",
    "time",
    "sps",
    "wcoll",
    "orders_per_rh",
    "coll_per_rh",
    "coll_ped_per_rh",
    "coll_overhead_per_rh",
    "coll_rack_per_rh",
    "stuck_frac",
    "fork_orders_per_rh",
    "dock_u",
    "fork_ema",
    "lagm",
    "entropy",
    "reward_per_step",
)


# ---------------------------------------------------------------------- command line
def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build the training command line.

    Flag names and defaults are historical and also stored in every checkpoint's ``args``; keep them stable.
    Every underscore flag also accepts its hyphenated spelling (``--dock-pre`` = ``--dock_pre``), with the
    same ``dest``. ``--mode`` takes ``0`` / ``1`` or ``2d`` / ``2.5d`` like the other commands and is stored
    as the int.
    """
    p = argparse.ArgumentParser(
        prog=prog, description="PPO self-play training (one shared policy for every AMR and forklift)."
    )
    add_dashed_argument(
        p,
        "--run",
        default="runs/phase1",
        help="run folder for args.json, log.csv, checkpoints and the library snapshot",
    )
    add_dashed_argument(p, "--mode", type=mode_arg, default=0, help="0 or 2d = 2D, 1 or 2.5d = 2.5D")
    add_dashed_argument(p, "--envs", type=int, default=96, help="maps simulated in parallel")
    add_dashed_argument(p, "--horizon", type=int, default=64, help="rollout length per update, in steps of 0.2 s")
    add_dashed_argument(p, "--steps", type=float, default=200e6, help="training budget in robot-steps")
    add_dashed_argument(p, "--minutes", type=float, default=1e9, help="wall-clock budget in minutes")
    add_dashed_argument(p, "--lr", type=float, default=5e-4, help="Adam learning rate (decays linearly to 10%%)")
    add_dashed_argument(p, "--gamma", type=float, default=0.99, help="discount per step")
    add_dashed_argument(p, "--lam", type=float, default=0.95, help="GAE lambda")
    add_dashed_argument(p, "--epochs", type=int, default=3, help="PPO epochs per update")
    add_dashed_argument(p, "--minibatch", type=int, default=8192, help="PPO minibatch size in samples")
    add_dashed_argument(p, "--ent", type=float, default=0.003, help="entropy bonus weight")
    add_dashed_argument(p, "--clip", type=float, default=0.2, help="PPO ratio clip (the value clip is 5x this)")
    add_dashed_argument(p, "--coll0", type=float, default=0.2, help="collision penalty at the start of the ramp")
    add_dashed_argument(p, "--wprog", type=float, default=0.2, help="route-progress shaping weight")
    add_dashed_argument(p, "--wped", type=float, default=0.02, help="penalty per step driving fast near a person")
    add_dashed_argument(p, "--coll1", type=float, default=2.0, help="collision penalty at the end of the ramp")
    add_dashed_argument(p, "--ramp", type=float, default=0.6, help="fraction of training for the collision ramp")
    add_dashed_argument(
        p, "--assist_lift", type=int, default=0, help="2.5D: handling assist finishes the lift to slot level"
    )
    add_dashed_argument(p, "--shield", type=int, default=0, help="safety shield under the policy")
    add_dashed_argument(p, "--wshield", type=float, default=0.05, help="reward cost per shield intervention")
    add_dashed_argument(
        p, "--shield_p0", type=float, default=1.0, help="fraction of policy robots with the shield at the start"
    )
    add_dashed_argument(
        p, "--shield_p1", type=float, default=1.0, help="... at the end of the ramp (shield dropout curriculum)"
    )
    add_dashed_argument(
        p, "--dock_r0", type=float, default=0.0, help="strict docking radius at start (0 = lenient zone)"
    )
    add_dashed_argument(p, "--dock_r1", type=float, default=0.0, help="... at the end of the ramp")
    add_dashed_argument(p, "--dock_h0", type=float, default=3.2, help="docking heading tolerance (rad) at start")
    add_dashed_argument(p, "--dock_h1", type=float, default=3.2, help="... at the end of the ramp")
    add_dashed_argument(
        p, "--dock_shape", type=float, default=0.0, help="strict docking: lateral/approach shaping weight (0 = off)"
    )
    add_dashed_argument(
        p,
        "--dock_auto",
        type=float,
        default=0.0,
        help="adaptive docking curriculum: tighten only while the smoothed forklift orders/rh stay above this "
        "(0 = time schedule)",
    )
    add_dashed_argument(
        p,
        "--dock_auto_step",
        type=float,
        default=0.02,
        help="curriculum progress per log interval when above the threshold",
    )
    add_dashed_argument(p, "--dock_u0", type=float, default=0.0, help="initial curriculum progress (resume)")
    add_dashed_argument(
        p,
        "--dock_pre",
        type=int,
        default=0,
        help="strict docking target = pre-dock pose on the station axis (policy turns in, assist inserts straight)",
    )
    add_dashed_argument(
        p,
        "--dock_spawn",
        type=float,
        default=0.0,
        help="training: probability a forklift starts an episode 1.5-7 m from its pick station",
    )
    add_dashed_argument(
        p, "--dock_disc", type=float, default=1.0, help="shield-cost factor for forklifts within 2.5 m of their station"
    )
    add_dashed_argument(p, "--dock_disc_r", type=float, default=2.5, help="radius in m for --dock_disc")
    add_dashed_argument(
        p, "--keep_static", type=int, default=0, help="robots without the shield keep the rack/obstacle guard"
    )
    add_dashed_argument(
        p,
        "--fault_split",
        type=int,
        default=0,
        help="robot-robot contact: the robot that did not drive into the other pays 10%% of the collision cost",
    )
    add_dashed_argument(
        p, "--aux", type=float, default=0.0, help="weight of the shield-distillation loss on the accel head"
    )
    add_dashed_argument(
        p,
        "--lag_target",
        type=float,
        default=0.0,
        help="adaptive cost: target collisions per robot-hour (0 = off); a multiplier on the collision and "
        "shield costs follows it",
    )
    add_dashed_argument(
        p, "--lag_eta", type=float, default=0.15, help="adaptive cost: log-multiplier step per log interval"
    )
    add_dashed_argument(p, "--lag_max", type=float, default=6.0, help="adaptive cost: largest multiplier")
    add_dashed_argument(
        p,
        "--wshield1",
        type=float,
        default=None,
        help="ramp the shield cost to this value (same schedule as the collision ramp)",
    )
    add_dashed_argument(
        p, "--guard_twist", type=int, default=0, help="exact guard v2 (eval: --guard-twist), see docs/SIM_RULES.md"
    )
    add_dashed_argument(
        p,
        "--virt_prot",
        type=int,
        default=0,
        help="virtual shield cost of unshielded robots ignores the warning field: only commands that would not "
        "leave room to stop (or break the people caps) are charged",
    )
    add_dashed_argument(
        p,
        "--wtouch",
        type=float,
        default=0.0,
        help="cost per step of an unshielded robot whose command the exact guard would have stopped (about to "
        "touch another agent, at any speed); scaled by --lag_target; use with --guard_twist 1",
    )
    add_dashed_argument(
        p,
        "--obs_motion",
        type=int,
        default=0,
        help="partner motion block in the observation: predicted gaps, true velocity, turn rate and load handling of "
        "every partner; stored in the checkpoint, --init accepts checkpoints without it",
    )
    add_dashed_argument(
        p,
        "--coll_disc",
        type=float,
        default=0.0,
        help="discount of the collision cost on every step of a contact after its first (0 = full cost every step)",
    )
    add_dashed_argument(p, "--mixed", type=float, default=0.15, help="fraction of robots driven by baselines")
    add_dashed_argument(p, "--init", default=None, help="checkpoint to start from")
    add_dashed_argument(
        p,
        "--widle",
        type=float,
        default=0.0,
        help="cost per step for a robot standing still en route with nobody within 3 m",
    )
    add_dashed_argument(p, "--vwarm", type=int, default=0, help="updates at the start that train only the value head")
    add_dashed_argument(
        p,
        "--anchor",
        type=float,
        default=0.0,
        help="KL(init policy || policy) penalty weight, keeps fine-tunes near the init",
    )
    add_dashed_argument(p, "--threads", type=int, default=4, help="OpenMP and torch threads")
    add_dashed_argument(
        p,
        "--fast",
        type=int,
        default=0,
        help="1 = faster CPU learner (gigalog/fast.py: chunked, data-parallel, bfloat16 where the CPU has it); "
        "statistically equivalent, not bit-identical; not with --aux or --anchor",
    )
    add_dashed_argument(
        p,
        "--vnorm",
        type=int,
        default=0,
        help="with --fast: divide the value loss by the variance of the returns and do not clip it (for runs with "
        "large, rare collision costs)",
    )
    add_dashed_argument(
        p,
        "--adv_clip",
        type=float,
        default=0.0,
        help="with --fast: clip advantages at this many times their median absolute value before they are "
        "normalised (0 = off)",
    )
    add_dashed_argument(p, "--seed", type=int, default=1, help="seed for torch, the population sampler and the maps")
    add_dashed_argument(p, "--amr", type=int, default=7, help="AMRs per map")
    add_dashed_argument(p, "--fork", type=int, default=6, help="forklifts per map")
    add_dashed_argument(p, "--save_every", type=int, default=50, help="updates between checkpoints")
    add_dashed_argument(
        p,
        "--wpv",
        type=float,
        default=0.0,
        help="people stream: cost per m/s above the predicted people speed cap (0 = off)",
    )
    add_dashed_argument(
        p,
        "--wpv_ramp",
        type=float,
        default=0.0,
        help="people stream: steps over which --wpv ramps up from 0 (0 = no ramp)",
    )
    add_dashed_argument(
        p,
        "--ped_obs",
        type=int,
        default=0,
        help="people stream: ego obs slot 15 = predicted people speed cap (needs the same flag at eval; stored in the "
        "checkpoint args)",
    )
    add_dashed_argument(
        p,
        "--ped_gov",
        type=int,
        default=0,
        help="people stream: unshielded robots keep a people speed governor (eval: GIGALOG_PED_GOV=1)",
    )
    add_dashed_argument(
        p,
        "--ped_gov_p0",
        type=float,
        default=1.0,
        help="people stream: fraction of robots with the governor at the start (governor dropout)",
    )
    add_dashed_argument(p, "--ped_gov_p1", type=float, default=1.0, help="... at the end of the ramp")
    add_dashed_argument(
        p,
        "--pv_stop",
        type=float,
        default=0.0,
        help="people stream: with --wpv, charge this x speed for moving toward a person inside the governor stop zone",
    )
    add_dashed_argument(p, "--ped", type=int, default=4, help="people per map in training")
    add_dashed_argument(
        p,
        "--fleet_mix",
        default=None,
        help="robustness: train on several fleet/crowd sizes at once, 'amr:fork:ped:envs,...' "
        "(overrides --envs/--amr/--fork)",
    )
    add_dashed_argument(
        p,
        "--layout",
        action="append",
        default=None,
        help="custom map layout (docs/LAYOUTS.md): a YAML file or procedural:<family>; repeat or use commas for "
        "several, assigned to the maps round-robin. --amr/--fork/--ped left at their defaults are taken from "
        "the layout's fleet (default: procedural maps of every family)",
    )
    add_dashed_argument(
        p,
        "--resume",
        type=int,
        default=0,
        help="1 = continue the run in --run from its model.pt (step count, curriculum, and with train_state.pt "
        "the optimiser and RNG state; not bit-identical to an uninterrupted run), and write train_state.pt "
        "at every save (default 0: start from scratch)",
    )
    return p


def parse_args(args: argparse.Namespace | Mapping[str, Any] | Sequence[str] | None = None) -> argparse.Namespace:
    """Normalise the accepted forms of training arguments to an ``argparse.Namespace``.

    Args:
        args: None (read ``sys.argv``), a list of command-line strings, a dict of flag name -> value (dashes
            or underscores; unknown keys are an error, missing ones keep their defaults, values are converted
            with the flag's type), or a Namespace (returned as is).

    Returns:
        The parsed arguments.

    Raises:
        KeyError: A dict key is not a training flag.
    """
    p = build_parser()
    if isinstance(args, argparse.Namespace):
        return args
    if isinstance(args, Mapping):
        a = p.parse_args([])
        types = {act.dest: act.type for act in p._actions}
        for k, v in args.items():
            k = k.replace("-", "_")
            if not hasattr(a, k):
                raise KeyError(f"unknown training argument {k!r}")
            convert = types.get(k)
            if v is not None and callable(convert):
                v = convert(v)  # same conversion as the command line (e.g. steps=1000 -> 1000.0)
            setattr(a, k, v)
        return a
    return p.parse_args(args)


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    """Command-line entry point (``python -m gigalog.train`` / ``gigalog train``)."""
    train(build_parser(prog).parse_args(argv))


# ---------------------------------------------------------------------- setup
def _write_args(a: argparse.Namespace) -> None:
    os.makedirs(a.run, exist_ok=True)
    with open(os.path.join(a.run, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)


def _snapshot_library(run: str) -> None:
    """Build the C core and load a private copy of it from the run folder (via GIGALOG_LIB).

    Rebuilding the sources while the run is going then does not affect it.
    """
    from . import env as envmod

    snap = os.path.join(run, "libgigalog.so")
    envmod.build()
    shutil.copy(LIB, snap)
    os.environ["GIGALOG_LIB"] = os.path.abspath(snap)


def parse_fleet_mix(spec: str) -> list[tuple[int, ...]]:
    """Parse ``--fleet_mix`` ("amr:fork:ped:envs,...") into a list of (n_amr, n_fork, n_ped, n_envs)."""
    return [tuple(int(x) for x in group.split(":")) for group in spec.split(",")]


def resolve_layout_args(a: argparse.Namespace) -> None:
    """Normalise ``--layout`` and take ``--amr`` / ``--fork`` / ``--ped`` from the layout's fleet.

    A count left at its flag default is replaced by the layout's ``fleet``; any other value must match it.
    Without ``--layout`` nothing changes.

    Raises:
        ValueError: ``--layout`` together with ``--fleet_mix``, or a count that conflicts with the layout.
    """
    if not getattr(a, "layout", None):
        return
    from .layout import common_fleet, load_entries, parse_entries

    a.layout = list(parse_entries(a.layout))
    if a.fleet_mix:
        raise ValueError("--layout cannot be combined with --fleet_mix (every map of a batch has one fleet size)")
    fleet = common_fleet(load_entries(a.layout))
    if fleet is None:
        return
    p = build_parser()
    for flag, key in (("amr", "amr"), ("fork", "forklift"), ("ped", "person")):
        have, want = getattr(a, flag), fleet[key]
        if have != want and have != p.get_default(flag):
            raise ValueError(f"--{flag} {have} conflicts with fleet.{key}={want} of the layout; leave --{flag} unset")
        setattr(a, flag, want)


def make_training_env(a: argparse.Namespace) -> TrainEnv:
    """Create the training env and apply the fixed (non-curriculum) options from the arguments."""
    if a.fleet_mix:
        env: TrainEnv = MultiEnv(parse_fleet_mix(a.fleet_mix), mode=a.mode, seed=a.seed, threads=a.threads)
    else:
        env = GigaLogEnv(
            n_envs=a.envs, mode=a.mode, seed=a.seed, threads=a.threads, n_amr=a.amr, n_fork=a.fork, n_ped=a.ped
        )
        if getattr(a, "layout", None):
            env.set_layouts(a.layout)
    if a.wpv > 0 or a.ped_obs:
        env.set_people(a.wpv, bool(a.ped_obs))
    if a.ped_gov:
        env.set_ped_gov(a.ped_gov, a.ped_gov_p0)
    if a.pv_stop > 0:
        env.set_pv_stop(a.pv_stop)
    env.set_shield(bool(a.shield), a.wshield)
    env.set_assist_lift(bool(a.assist_lift))
    env.set_dock_disc(a.dock_disc, a.dock_disc_r)
    env.set_keep_static(bool(a.keep_static))
    if a.fault_split:
        env.set_fault_split(True)
    if a.coll_disc > 0:
        env.set_coll_disc(a.coll_disc)
    if a.obs_motion:
        env.set_obs_motion()
    if a.virt_prot:
        env.set_virt_prot(True)
    if a.guard_twist:
        env.set_guard_twist(True)
    if a.widle > 0:
        env.set_widle(a.widle)
    if a.dock_shape > 0:
        env.set_dock_shape(a.dock_shape)
    if a.dock_pre:
        env.set_dock_pre(True)
    if a.dock_spawn > 0:
        env.set_dock_spawn(a.dock_spawn)
    if a.aux > 0:
        env.enable_fix()
    return env


def make_population_sampler(env: TrainEnv, rng: np.random.Generator, mixed: float) -> Callable[[], None]:
    """Return a function that redraws which robots the baselines drive, and every robot's caution.

    Each robot is a baseline robot with probability ``mixed``, then safety-field (1) or DWB (2) with equal
    odds; the rest are policy robots (0). Draws from ``rng`` and from the env's caution RNG.
    """

    def resample_population() -> None:
        ctrl = np.zeros(env.num_agents, np.int8)
        m = rng.random(env.num_agents) < mixed
        ctrl[m] = rng.choice([1, 2], m.sum())
        env.set_ctrl(ctrl)
        env.sample_caution()

    return resample_population


def make_model(a: argparse.Namespace) -> tuple[Policy, torch.optim.Optimizer, Policy | None]:
    """Create the policy (optionally from ``--init``), its Adam optimiser and the frozen ``--anchor`` reference."""
    model = Policy(obs_motion=bool(a.obs_motion))
    if a.init:
        model.load_weights(load_checkpoint(a.init)["model"])
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    ref = copy.deepcopy(model).eval() if a.anchor > 0 else None
    return model, opt, ref


# ---------------------------------------------------------------------- curriculum
def _ramp(frac: float, ramp: float) -> float:
    """Curriculum progress in [0, 1]: linear over the first ``ramp`` fraction of training."""
    return min(1.0, frac / ramp)


def apply_curriculum(
    env: TrainEnv, a: argparse.Namespace, steps: int, total: int, dock_u: float, lagm: float = 1.0
) -> float:
    """Set the scheduled env options for the next update and return the collision weight.

    Args:
        env: Training env.
        a: Training arguments.
        steps: Robot-steps done so far.
        total: Robot-step budget.
        dock_u: Adaptive docking-curriculum progress (used instead of time when ``--dock_auto`` > 0).
        lagm: Adaptive cost multiplier (``--lag_target``) on the collision and shield costs.

    Returns:
        The collision penalty weight of this update (multiplier included).
    """
    frac = steps / total
    wcoll = a.coll0 + (a.coll1 - a.coll0) * _ramp(frac, a.ramp)
    if a.dock_r0 > 0:
        u = dock_u if a.dock_auto > 0 else _ramp(frac, a.ramp)
        env.set_dock(a.dock_r0 + (a.dock_r1 - a.dock_r0) * u, a.dock_h0 + (a.dock_h1 - a.dock_h0) * u)
    if a.ped_gov and (a.ped_gov_p0 < 1 or a.ped_gov_p1 < 1):
        env.set_ped_gov(a.ped_gov, a.ped_gov_p0 + (a.ped_gov_p1 - a.ped_gov_p0) * _ramp(frac, a.ramp))
    env.set_shield_p(a.shield_p0 + (a.shield_p1 - a.shield_p0) * _ramp(frac, a.ramp))
    wsh = a.wshield if a.wshield1 is None else a.wshield + (a.wshield1 - a.wshield) * _ramp(frac, a.ramp)
    if a.wshield1 is not None or a.lag_target > 0:
        env.set_shield(bool(a.shield), wsh * lagm)
    if a.wtouch > 0:
        env.set_w_touch(a.wtouch * lagm)
    wcoll = wcoll * lagm
    if a.wpv > 0 and a.wpv_ramp > 0:
        env.set_people(a.wpv * min(1.0, steps / a.wpv_ramp), bool(a.ped_obs))
    env.set_weights(coll=wcoll, ped=a.wped, prog=a.wprog, pick=1.0, drop=2.0, time=0.002, high=0.03)
    return wcoll


def update_lagrange(a: argparse.Namespace, coll_per_rh: float, lagm: float) -> float:
    """Adaptive cost (``--lag_target``): move the cost multiplier toward the target collision rate.

    A Lagrangian-style multiplier on the collision and shield costs, updated once per log interval:
    ``lagm * exp(lag_eta * (coll_per_rh / lag_target - 1))``, kept within ``[1, lag_max]``.

    Args:
        a: Training arguments (``lag_target`` collisions per robot-hour, ``lag_eta``, ``lag_max``).
        coll_per_rh: Collisions per robot-hour of the last log interval.
        lagm: Multiplier so far.

    Returns:
        The new multiplier.
    """
    return min(a.lag_max, max(1.0, lagm * math.exp(a.lag_eta * (coll_per_rh / a.lag_target - 1.0))))


def set_learning_rate(opt: torch.optim.Optimizer, a: argparse.Namespace, steps: int, total: int) -> None:
    """Linear learning-rate decay to 10% of ``--lr`` over the budget."""
    for g in opt.param_groups:
        g["lr"] = a.lr * max(0.1, 1 - steps / total)


def update_dock_auto(
    a: argparse.Namespace, fork_orders: float, fork_ema: float | None, dock_u: float
) -> tuple[float, float]:
    """Adaptive docking curriculum: tighten only while the smoothed forklift throughput stays high.

    Args:
        a: Training arguments (``dock_auto`` threshold in forklift orders per forklift-hour, ``dock_auto_step``).
        fork_orders: Forklift orders per forklift-hour of the last log interval.
        fork_ema: Exponential moving average so far (None before the first interval).
        dock_u: Curriculum progress so far.

    Returns:
        The new ``(fork_ema, dock_u)``.
    """
    fork_ema = fork_orders if fork_ema is None else 0.8 * fork_ema + 0.2 * fork_orders
    if fork_ema >= a.dock_auto and dock_u < 1.0:
        dock_u = min(1.0, dock_u + a.dock_auto_step)
    return fork_ema, dock_u


# ---------------------------------------------------------------------- rollout
@dataclass
class RolloutBuffer:
    """Per-step rollout tensors, shape ``(horizon, num_agents, ...)``, reused across updates."""

    obs: torch.Tensor
    act: torch.Tensor
    fix: torch.Tensor
    logp: torch.Tensor
    val: torch.Tensor
    rew: torch.Tensor
    done: torch.Tensor

    @classmethod
    def allocate(cls, horizon: int, num_agents: int, obs_dim: int) -> RolloutBuffer:
        """Zero-filled buffers; ``fix`` starts at -1 (no shield label)."""
        T, N = horizon, num_agents
        return cls(
            obs=torch.zeros(T, N, obs_dim),
            act=torch.zeros(T, N, 4, dtype=torch.long),
            fix=torch.full((T, N), -1, dtype=torch.long),
            logp=torch.zeros(T, N),
            val=torch.zeros(T, N),
            rew=torch.zeros(T, N),
            done=torch.zeros(T, N),
        )


def collect_rollout(
    env: TrainEnv,
    model: Policy,
    obs: np.ndarray,
    buf: RolloutBuffer,
    resample_population: Callable[[], None],
    record_fix: bool,
    fast: FastLearner | None = None,
) -> tuple[np.ndarray, torch.Tensor]:
    """Run ``buf.obs.shape[0]`` env steps with the sampled policy and fill ``buf``.

    When any map ends its episode, the robot population is redrawn. Robots that were driven by a baseline at
    any point of the rollout are excluded from the loss.

    Args:
        env: Training env.
        model: Policy (sampled actions).
        obs: Current observations (the env's live buffer).
        buf: Rollout buffer to fill.
        resample_population: See :func:`make_population_sampler`.
        record_fix: Store the shield-distillation labels (``--aux``).
        fast: Sample the actions with the ``--fast`` learner instead of ``model.act``.

    Returns:
        The observations after the last step and the boolean learner mask ``(num_agents,)``.
    """
    learner = torch.from_numpy(env.ctrl == 0)
    for t in range(buf.obs.shape[0]):
        o = torch.from_numpy(obs)
        if fast is not None:
            act, logp, v = fast.act(o)
        else:
            with torch.no_grad():
                act, logp, _, v = model.act(o)
        buf.obs[t] = o
        buf.act[t] = act
        buf.logp[t] = logp
        buf.val[t] = v
        obs, rew, term = env.step(act.numpy().astype(np.int32))
        if record_fix:
            buf.fix[t] = torch.from_numpy(env.fix.astype(np.int64))
        buf.rew[t] = torch.from_numpy(rew.copy())
        buf.done[t] = torch.from_numpy(term.astype(np.float32))
        if term.any():
            resample_population()
            learner = learner & torch.from_numpy(env.ctrl == 0)
    return obs, learner


def compute_gae(
    rew: torch.Tensor, val: torch.Tensor, done: torch.Tensor, next_value: torch.Tensor, gamma: float, lam: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation over a ``(T, N)`` rollout.

    ``done[t]`` marks the step on which an episode ended (the env auto-resets in the same step), so the
    value after it is not bootstrapped.

    Returns:
        ``(advantages, returns)``, both ``(T, N)``.
    """
    T, N = rew.shape
    adv = torch.zeros(T, N)
    last = torch.zeros(N)
    for t in reversed(range(T)):
        nvv = next_value if t == T - 1 else val[t + 1]
        nd = 1.0 - done[t]
        delta = rew[t] + gamma * nvv * nd - val[t]
        last = delta + gamma * lam * nd * last
        adv[t] = last
    return adv, adv + val


# ---------------------------------------------------------------------- PPO update
@dataclass
class UpdateStats:
    """Losses of the last minibatch of an update (for logging)."""

    loss_pi: torch.Tensor
    loss_v: torch.Tensor
    entropy: torch.Tensor


def _anchor_kl(model: Policy, ref: Policy, obs: torch.Tensor) -> torch.Tensor:
    """KL(ref || model) summed over the action heads, averaged over the batch."""
    with torch.no_grad():
        ref_logits, _ = ref.forward(obs)
    cur_logits, _ = model.forward(obs)
    kl: Any = 0.0
    for r_, c_ in zip(Policy.split(ref_logits), Policy.split(cur_logits), strict=True):
        rp = torch.log_softmax(r_, -1)
        cp = torch.log_softmax(c_, -1)
        kl = kl + (rp.exp() * (rp - cp)).sum(-1).mean()
    return kl


def _shield_aux_loss(model: Policy, obs: torch.Tensor, fix: torch.Tensor) -> torch.Tensor | None:
    """Safe-set loss for shield distillation, or None if the shield intervened on none of the samples.

    Any accel command no stronger than the one the shield allowed is fine, so the loss only pushes
    probability mass off the commands the shield had to override.
    """
    m = fix >= 0
    if not m.any():
        return None
    lg, _ = model.forward(obs[m])
    lp = torch.log_softmax(Policy.split(lg)[0], -1)
    ok = torch.arange(lp.shape[1]).unsqueeze(0) <= fix[m].unsqueeze(1)
    return -torch.logsumexp(lp.masked_fill(~ok, -1e9), -1).mean()


def ppo_update(
    model: Policy,
    opt: torch.optim.Optimizer,
    ref: Policy | None,
    a: argparse.Namespace,
    batch: Sequence[torch.Tensor],
    value_only: bool,
) -> UpdateStats | None:
    """Clipped PPO with a clipped value loss, entropy bonus and optional anchor / shield-distillation terms.

    Args:
        model: Policy to train.
        opt: Its optimiser.
        ref: Frozen initial policy for the ``--anchor`` KL term, or None.
        a: Training arguments (``epochs``, ``minibatch``, ``clip``, ``ent``, ``anchor``, ``aux``).
        batch: Flat learner samples ``(obs, act, logp, adv, ret, val, fix)``.
        value_only: Train only the value head (``--vwarm`` warm-up).

    Returns:
        The losses of the last minibatch, or None if there were no samples.
    """
    fo, fa, fl, fadv, fret, fv, ffix = batch
    n_samples = fo.shape[0]
    stats = None
    for _ in range(a.epochs):
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, a.minibatch):
            idx = perm[i : i + a.minibatch]
            nl, ent, v = model.evaluate(fo[idx], fa[idx])
            ratio = (nl - fl[idx]).exp()
            ad = fadv[idx]
            ad = (ad - ad.mean()) / (ad.std() + 1e-8)
            pl = torch.max(-ad * ratio, -ad * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
            vcl = fv[idx] + (v - fv[idx]).clamp(-a.clip * 5, a.clip * 5)
            vl = 0.5 * torch.max((v - fret[idx]) ** 2, (vcl - fret[idx]) ** 2).mean()
            if value_only:
                loss = 0.5 * vl
            else:
                loss = pl + 0.5 * vl - a.ent * ent.mean()
                if ref is not None:
                    loss = loss + a.anchor * _anchor_kl(model, ref, fo[idx])
            if a.aux > 0:
                aux_l = _shield_aux_loss(model, fo[idx], ffix[idx])
                if aux_l is not None:
                    loss = loss + a.aux * aux_l
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            stats = UpdateStats(pl, vl, ent)
    return stats


# ---------------------------------------------------------------------- logging and checkpoints
def _csv_header(path: str) -> list[str] | None:
    """Column names in the first line of an existing CSV file, or None if it is missing or empty."""
    try:
        with open(path, newline="") as f:
            return next(csv.reader(f), None)
    except FileNotFoundError:
        return None


def _free_name(path: str) -> str:
    """``<stem>.1<ext>``, ``<stem>.2<ext>``, ...: the first name next to ``path`` that does not exist."""
    stem, ext = os.path.splitext(path)
    k = 1
    while os.path.exists(f"{stem}.{k}{ext}"):
        k += 1
    return f"{stem}.{k}{ext}"


class CsvLog:
    """Appends rows to a CSV file (``<run>/log.csv``); the header comes from the first row.

    The file is created (empty) on construction. Rows are appended to an existing file only if its header
    has the same columns; otherwise the old file is moved aside to ``log.1.csv`` (``log.2.csv``, ...) with a
    warning and a new file is started, so a column never ends up under another column's name.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self.f: TextIO = open(path, "a", newline="")  # noqa: SIM115  (closed in close())
        self.writer: csv.DictWriter | None = None

    def write(self, row: dict[str, Any]) -> None:
        """Append one row and flush, so the log can be followed while training runs."""
        if self.writer is None:
            fields = list(row.keys())
            old = _csv_header(self.path)
            if old is not None and old != fields:
                self.f.close()
                aside = _free_name(self.path)
                os.replace(self.path, aside)
                warnings.warn(
                    f"{self.path} has other columns than this run logs; moved it to {aside}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.f = open(self.path, "a", newline="")  # noqa: SIM115
            self.writer = csv.DictWriter(self.f, fieldnames=fields)
            if self.f.tell() == 0:
                self.writer.writeheader()
        self.writer.writerow(row)
        self.f.flush()

    def close(self) -> None:
        """Close the file."""
        self.f.close()

    def __enter__(self) -> CsvLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def save_checkpoint(
    path: str, model: Policy, steps: int, a: argparse.Namespace, dock_u: float, lagm: float = 1.0
) -> None:
    """Write ``{"model", "step", "args", "dock_u", "lagm"}`` to ``path`` (the format gigalog.policy.LoadedPolicy
    reads; ``lagm`` is the adaptive cost multiplier, see :func:`update_lagrange`)."""
    torch.save({"model": model.state_dict(), "step": steps, "args": vars(a), "dock_u": dock_u, "lagm": lagm}, path)


def periodic_checkpoint_name(steps: int, updates: int, steps_per_save: int) -> str:
    """File name of the periodic checkpoint written every ``--save_every`` updates.

    Saves at least 1M robot-steps apart (every normal run) keep the historical ``model_<NNNN>M.pt`` names,
    which are then unique. Closer saves would all map to the same name and overwrite each other, so they add
    the update count: ``model_<NNNN>M_u<updates>.pt``.

    Args:
        steps: Robot-steps done.
        updates: PPO updates done.
        steps_per_save: Robot-steps between two periodic saves (``save_every * horizon * num_agents``).
    """
    name = f"model_{steps // 1000000:04d}M"
    if steps_per_save < 1000000:
        name += f"_u{updates:06d}"
    return name + ".pt"


TRAIN_STATE = "train_state.pt"
"""File in the run folder with the optimiser and RNG state for ``--resume`` (written only with ``--resume``)."""


@dataclass
class Progress:
    """Counters of a training run that a ``--resume`` continues from."""

    steps: int = 0
    updates: int = 0
    dock_u: float = 0.0
    fork_ema: float | None = None
    lagm: float = 1.0  # adaptive cost multiplier (--lag_target)


def _sub_envs(env: TrainEnv) -> list[GigaLogEnv]:
    return list(env.envs) if isinstance(env, MultiEnv) else [env]


def save_train_state(
    path: str, opt: torch.optim.Optimizer, prog: Progress, rng: np.random.Generator, env: TrainEnv
) -> None:
    """Write the optimiser state, update count, curriculum EMA and RNG states for ``--resume``."""
    torch.save(
        {
            "optim": opt.state_dict(),
            "updates": prog.updates,
            "fork_ema": prog.fork_ema,
            "torch_rng": torch.get_rng_state(),
            "np_rng": rng.bit_generator.state,
            "env_rngs": [e.rng.bit_generator.state for e in _sub_envs(env)],
        },
        path,
    )


def resume_run(
    a: argparse.Namespace, model: Policy, opt: torch.optim.Optimizer, rng: np.random.Generator, env: TrainEnv
) -> Progress | None:
    """Continue the run in ``a.run`` from its ``model.pt`` (``--resume``), if there is one.

    Loads the weights, the robot-step count and the docking-curriculum progress from ``model.pt``, and,
    if ``train_state.pt`` is there (runs started with ``--resume``), the optimiser state, update count and
    RNG states. The maps are regenerated, so a resumed run is not bit-identical to an uninterrupted one.

    Returns:
        The progress to continue from, or None if the run folder has no ``model.pt`` (start from scratch).
    """
    path = os.path.join(a.run, "model.pt")
    if not os.path.exists(path):
        return None
    ck = load_checkpoint(path)
    model.load_state_dict(ck["model"])
    prog = Progress(steps=int(ck["step"]), dock_u=float(ck.get("dock_u", a.dock_u0)))
    if a.lag_target > 0:
        prog.lagm = float(ck.get("lagm", 1.0))
    state_path = os.path.join(a.run, TRAIN_STATE)
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=True)
        opt.load_state_dict(st["optim"])
        prog.updates, prog.fork_ema = int(st["updates"]), st["fork_ema"]
        torch.set_rng_state(st["torch_rng"])
        rng.bit_generator.state = st["np_rng"]
        for e, s in zip(_sub_envs(env), st["env_rngs"], strict=True):
            e.rng.bit_generator.state = s
    else:
        warnings.warn(f"{state_path} not found: resuming with a fresh optimiser", RuntimeWarning, stacklevel=2)
        prog.updates = prog.steps // (a.horizon * env.num_agents)
    print(f"resuming {a.run} at step {prog.steps} (update {prog.updates})", flush=True)
    return prog


def save_all(
    a: argparse.Namespace,
    model: Policy,
    opt: torch.optim.Optimizer,
    prog: Progress,
    rng: np.random.Generator,
    env: TrainEnv,
    periodic: str | None,
) -> None:
    """Write ``model.pt`` (and the periodic checkpoint ``periodic``, and with ``--resume`` the train state)."""
    save_checkpoint(os.path.join(a.run, "model.pt"), model, prog.steps, a, prog.dock_u, prog.lagm)
    if periodic:
        save_checkpoint(os.path.join(a.run, periodic), model, prog.steps, a, prog.dock_u, prog.lagm)
    if a.resume:
        save_train_state(os.path.join(a.run, TRAIN_STATE), opt, prog, rng, env)


# ---------------------------------------------------------------------- training loop
def _ppo_iteration(
    a: argparse.Namespace,
    env: TrainEnv,
    model: Policy,
    opt: torch.optim.Optimizer,
    ref: Policy | None,
    obs: np.ndarray,
    buf: RolloutBuffer,
    resample_population: Callable[[], None],
    value_only: bool,
    fast: FastLearner | None = None,
) -> tuple[np.ndarray, UpdateStats | None, float]:
    """One rollout and one PPO update.

    Returns:
        The observations after the rollout, the losses of the update (None without learner samples) and
        the seconds spent (rollout + update, for the steps-per-second column).
    """
    T, N = buf.obs.shape[0], buf.obs.shape[1]
    ts = time.time()
    obs, learner = collect_rollout(env, model, obs, buf, resample_population, a.aux > 0, fast)
    t_roll = time.time() - ts

    with torch.no_grad():
        _, next_value = model.forward(torch.from_numpy(obs))
    adv, ret = compute_gae(buf.rew, buf.val, buf.done, next_value, a.gamma, a.lam)
    mask = learner.unsqueeze(0).expand(T, N).reshape(-1)
    batch = [x.reshape(T * N, *x.shape[2:])[mask] for x in (buf.obs, buf.act, buf.logp, adv, ret, buf.val, buf.fix)]
    ts = time.time()
    if fast is not None:
        losses = fast.update(opt, a, batch, value_only)
        stats = UpdateStats(*losses) if losses else None
    else:
        stats = ppo_update(model, opt, ref, a, batch, value_only=value_only)
    return obs, stats, t_roll + time.time() - ts


def _log_row(
    a: argparse.Namespace, env: TrainEnv, prog: Progress, last: UpdateStats, wcoll: float, t0: float, secs: float
) -> dict[str, Any]:
    """The log.csv row of this update (reads and clears the env counters; advances the adaptive cost multiplier
    and the docking curriculum)."""
    st = env.stats()
    m = metrics(st)
    row = {
        "step": prog.steps,
        "time": round(time.time() - t0, 1),
        "wcoll": round(wcoll, 3),
        "sps": round(a.horizon * env.num_agents / secs),
        "loss_pi": round(last.loss_pi.item(), 4),
        "loss_v": round(last.loss_v.item(), 4),
        "entropy": round(last.entropy.mean().item(), 3),
        "reward_per_step": round(st["reward"] / max(st["robsteps"], 1), 4),
    }
    row.update({k: round(v, 4) for k, v in m.items()})
    if a.lag_target > 0:
        prog.lagm = update_lagrange(a, m["coll_per_rh"], prog.lagm)
        row["lagm"] = round(prog.lagm, 3)
    if a.dock_auto > 0:
        prog.fork_ema, prog.dock_u = update_dock_auto(a, m["fork_orders_per_rh"], prog.fork_ema, prog.dock_u)
        row["dock_u"] = round(prog.dock_u, 3)
        row["fork_ema"] = round(prog.fork_ema, 2)
    return row


def _use_run_library(a: argparse.Namespace) -> None:
    """Load the C core from the run folder: a fresh snapshot, or with ``--resume`` the run's existing one."""
    snap = os.path.join(a.run, "libgigalog.so")
    if a.resume and os.path.exists(snap):
        os.environ["GIGALOG_LIB"] = os.path.abspath(snap)
    else:
        _snapshot_library(a.run)


def train(args: argparse.Namespace | Mapping[str, Any] | Sequence[str] | None = None) -> str:
    """Run PPO self-play training until ``--steps`` robot-steps or ``--minutes`` have passed.

    Side effects: creates the run folder, sets the torch thread count and seed, and points the
    ``GIGALOG_LIB`` environment variable of this process at the run's library snapshot. The env is freed
    when training ends, also on an error.

    With ``--resume``, a run folder that already has a ``model.pt`` is continued (see :func:`resume_run`)
    with the run's own library snapshot, and every save also writes ``train_state.pt``.

    Args:
        args: See :func:`parse_args`.

    Returns:
        The run directory.
    """
    a = parse_args(args)
    resolve_layout_args(a)

    _write_args(a)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    _use_run_library(a)

    env = make_training_env(a)
    try:
        _train_loop(a, env)
    finally:
        env.close()
    return a.run


def _train_loop(a: argparse.Namespace, env: TrainEnv) -> None:
    """The training loop of :func:`train` on an env it owns."""
    rng = np.random.default_rng(a.seed)
    resample_population = make_population_sampler(env, rng, a.mixed)
    resample_population()
    obs = env.reset()
    model, opt, ref = make_model(a)
    prog = Progress(dock_u=a.dock_u0)
    if a.init and a.lag_target > 0:  # continue the multiplier of the run the init checkpoint comes from
        prog.lagm = float(load_checkpoint(a.init).get("lagm", 1.0))
    if a.resume:
        prog = resume_run(a, model, opt, rng, env) or prog

    if a.fast and (a.aux > 0 or a.anchor > 0):
        raise ValueError("--fast does not support --aux or --anchor")
    if (a.vnorm or a.adv_clip > 0) and not a.fast:
        raise ValueError("--vnorm and --adv_clip need --fast 1")
    fast = FastLearner(model, a.threads) if a.fast else None

    T, N = a.horizon, env.num_agents
    buf = RolloutBuffer.allocate(T, N, env.obs_dim)
    t0 = time.time()
    total = int(a.steps)
    last: UpdateStats | None = None
    with CsvLog(os.path.join(a.run, "log.csv")) as log:
        while prog.steps < total and (time.time() - t0) < a.minutes * 60:
            wcoll = apply_curriculum(env, a, prog.steps, total, prog.dock_u, prog.lagm)
            set_learning_rate(opt, a, prog.steps, total)
            obs, stats, secs = _ppo_iteration(
                a, env, model, opt, ref, obs, buf, resample_population, value_only=prog.updates < a.vwarm, fast=fast
            )
            last = stats or last
            prog.steps += T * N
            prog.updates += 1

            if prog.updates % LOG_EVERY == 0:
                assert last is not None, "no learner samples yet: every robot was driven by a baseline"
                row = _log_row(a, env, prog, last, wcoll, t0, secs)
                log.write(row)
                print(" ".join(f"{k}={v}" for k, v in row.items() if k in _PRINT_KEYS), flush=True)
            if prog.updates % a.save_every == 0:
                periodic = periodic_checkpoint_name(prog.steps, prog.updates, a.save_every * T * N)
                save_all(a, model, opt, prog, rng, env, periodic)
    if fast is not None:
        fast.close()
    save_all(a, model, opt, prog, rng, env, None)
    print("done", prog.steps)


class _CallableModule(types.ModuleType):
    """Module type that makes ``gigalog.train`` callable even after this submodule is imported.

    ``import gigalog.train`` (done by :func:`gigalog.api.train`, ``python -m gigalog.train`` and the CLI) binds
    the package attribute ``gigalog.train`` to this module, replacing the public function of the same name.
    Calling the module runs :func:`train`, so ``gigalog.train({...})`` keeps working either way.
    """

    def __call__(self, args: argparse.Namespace | Mapping[str, Any] | Sequence[str] | None = None) -> str:
        return train(args)


sys.modules[__name__].__class__ = _CallableModule


if __name__ == "__main__":
    main()
