"""GigaLogistics: multi-agent intralogistics simulator (C core via ctypes) with PPO self-play.

Public API (importing gigalog needs neither torch nor a built C library; both are loaded on first use):

    SimConfig                          every simulation / evaluation setting in one dataclass
    make_env, VectorEnv                batched numpy arrays over every robot (Gymnasium-vector style)
    make_parallel_env, ParallelEnv     one dict entry per robot (PettingZoo parallel API)
    load_policy, evaluate              trained checkpoints and held-out evaluation
    run_baselines, record_replay       scripted baselines and replay JSON for the viewer
    train                              PPO self-play training
    metrics                            per robot-hour rates from the summed counters
    load_layout, Layout, LayoutError   custom YAML map layouts (docs/LAYOUTS.md)
    GigaLogEnv, build                  the low-level batched ctypes env and the C build
    DT, EP_STEPS, STAT_KEYS            step length (s), steps per episode, counter names

Units: metres, radians, seconds; one simulation step is DT = 0.2 s and an episode is 1200 steps (240 s).
"""

from __future__ import annotations

from typing import Any

from .api import evaluate, load_policy, make_env, make_parallel_env, record_replay, run_baselines, train
from .config import SimConfig
from .env import DT, EP_STEPS, STAT_KEYS, GigaLogEnv, build, metrics
from .envs import ParallelEnv, VectorEnv

__version__ = "0.5.0"  # keep in sync with pyproject.toml

_LAZY = {"Layout", "LayoutError", "load_layout"}


def __getattr__(name: str) -> Any:
    """``Layout``, ``LayoutError`` and ``load_layout`` come from gigalog.layout, imported on first use.

    (Importing it here eagerly would make ``python -m gigalog.layout`` load the module twice.)
    """
    if name in _LAZY:
        from . import layout

        return getattr(layout, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DT",
    "EP_STEPS",
    "STAT_KEYS",
    "GigaLogEnv",
    "Layout",
    "LayoutError",
    "ParallelEnv",
    "SimConfig",
    "VectorEnv",
    "__version__",
    "build",
    "evaluate",
    "load_layout",
    "load_policy",
    "make_env",
    "make_parallel_env",
    "metrics",
    "record_replay",
    "run_baselines",
    "train",
]
