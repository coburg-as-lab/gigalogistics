"""Standardised multi-agent wrappers around the batched C env (GigaLogEnv).

VectorEnv   Gymnasium-vector style, batched numpy arrays over every robot of every map.
ParallelEnv PettingZoo parallel API, one dict entry per robot ("env0/amr0", "env0/forklift0", ...).

Spaces come from gymnasium.spaces when gymnasium is installed, otherwise from the small fallback
classes below (same .shape / .dtype / .nvec / .sample() / .contains()). Neither gymnasium nor
pettingzoo is required.

Episode end, as implemented in csrc/gigalog.c (env_step / sim_step):
  * Robots never terminate individually: collisions, pedestrian violations and being stuck are
    penalised and counted in the stats but do not end the episode, so `terminated` is always False.
  * Every map ends after EP_STEPS = 1200 steps (240 s at dt = 0.2 s). On that step the C core sets
    terminals = 1 for all robots of that map, counts the episode, and immediately resets the map in
    place (auto-reset; new map drawn from the map's RNG and the family mask). This is a time limit,
    so it is reported as `truncated` = True.
  * Because the reset happens inside the same sim_step call, the observation returned on a
    truncation step is already the FIRST observation of the next episode ("same-step" autoreset);
    the last observation of the finished episode is not available. Rewards on that step belong to
    the finished episode. A value-bootstrapping learner should treat truncation as done, as
    gigalog.train does.
  * Maps reset together (reset()) stay in lock-step, so all of them truncate on the same step.
  * Per-env episode time is available from GigaLogEnv.env_t(i).
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from .config import SimConfig
from .env import ACT_NVEC, EP_STEPS, FAM_NAMES, FAMILIES, check_actions

try:  # optional dependency
    from gymnasium import spaces as _gym_spaces
except Exception:  # pragma: no cover - depends on the environment
    _gym_spaces = None


# ---------------------------------------------------------------------- fallback spaces
class Box:
    """Minimal stand-in for gymnasium.spaces.Box (used only when gymnasium is not installed)."""

    def __init__(
        self,
        low: npt.ArrayLike,
        high: npt.ArrayLike,
        shape: Sequence[int] | None = None,
        dtype: npt.DTypeLike = np.float32,
        seed: int | None = None,
    ) -> None:
        self.dtype = np.dtype(dtype)
        self.shape = tuple(shape) if shape is not None else np.shape(low)
        self.low = np.broadcast_to(np.asarray(low, self.dtype), self.shape)
        self.high = np.broadcast_to(np.asarray(high, self.dtype), self.shape)
        self.np_random = np.random.default_rng(seed)

    def seed(self, seed: int | None = None) -> list[int | None]:
        """Reseed the sampler."""
        self.np_random = np.random.default_rng(seed)
        return [seed]

    def sample(self) -> np.ndarray:
        """Uniform sample (unbounded dimensions are sampled in [-1, 1])."""
        lo = np.where(np.isfinite(self.low), self.low, -1.0)
        hi = np.where(np.isfinite(self.high), self.high, 1.0)
        return self.np_random.uniform(lo, hi, self.shape).astype(self.dtype)

    def contains(self, x: npt.ArrayLike) -> bool:
        """True if ``x`` has the space's shape and lies within its bounds."""
        x = np.asarray(x)
        return x.shape == self.shape and bool(np.all(x >= self.low) and np.all(x <= self.high))

    __contains__ = contains

    def __repr__(self) -> str:
        return f"Box({self.shape}, {self.dtype})"


class MultiDiscrete:
    """Minimal stand-in for gymnasium.spaces.MultiDiscrete (used only when gymnasium is not installed)."""

    def __init__(self, nvec: npt.ArrayLike, dtype: npt.DTypeLike = np.int64, seed: int | None = None) -> None:
        self.nvec = np.asarray(nvec, np.int64)
        self.shape = self.nvec.shape
        self.dtype = np.dtype(dtype)
        self.np_random = np.random.default_rng(seed)

    def seed(self, seed: int | None = None) -> list[int | None]:
        """Reseed the sampler."""
        self.np_random = np.random.default_rng(seed)
        return [seed]

    def sample(self) -> np.ndarray:
        """Uniform sample of every sub-action."""
        return (self.np_random.random(self.shape) * self.nvec).astype(self.dtype)

    def contains(self, x: npt.ArrayLike) -> bool:
        """True if ``x`` has the space's shape and every entry is in ``[0, nvec)``."""
        x = np.asarray(x)
        return x.shape == self.shape and bool(np.all(x >= 0) and np.all(x < self.nvec))

    __contains__ = contains

    def __repr__(self) -> str:
        return f"MultiDiscrete({self.nvec.tolist()})"


def box_space(
    shape: Sequence[int], low: float = -np.inf, high: float = np.inf, dtype: npt.DTypeLike = np.float32
) -> Any:
    """A ``gymnasium.spaces.Box`` if gymnasium is installed, else the fallback :class:`Box`."""
    if _gym_spaces is not None:
        return _gym_spaces.Box(low=low, high=high, shape=tuple(shape), dtype=dtype)
    return Box(low, high, shape, dtype)


def multi_discrete_space(nvec: npt.ArrayLike) -> Any:
    """A ``gymnasium.spaces.MultiDiscrete`` if gymnasium is installed, else the fallback :class:`MultiDiscrete`."""
    if _gym_spaces is not None:
        return _gym_spaces.MultiDiscrete(np.asarray(nvec))
    return MultiDiscrete(nvec)


# ---------------------------------------------------------------------- VectorEnv
class VectorEnv:
    """All robots of `config.n_envs` maps as one batch (PufferLib / Gymnasium-vector style).

    obs: (num_agents, obs_dim) float32; actions: (num_agents, 4) ints [accel 5, steer 7, mast 3, interact 2].
    Agent k belongs to map k // robots_per_env; within a map the first n_amr robots are AMRs, then n_fork
    forklifts (agent_types). Pedestrians are scripted inside C and are not agents.

    observation_space / action_space describe ONE agent (Box(obs_dim), MultiDiscrete([5, 7, 3, 2]));
    single_observation_space / single_action_space are aliases. Robots driven by a baseline controller
    (config.controller != "policy") ignore their actions; step(None) is allowed then.
    See the module docstring for the terminated / truncated semantics (truncated at 1200 steps, auto-reset).
    The returned arrays are copies; the live C buffers are .raw.obs / .raw.rewards / .raw.terminals.
    """

    metadata: ClassVar[dict[str, Any]] = {"autoreset_mode": "same-step", "episode_steps": EP_STEPS}

    def __init__(self, config: SimConfig | None = None, policy: Any = None, **overrides: Any) -> None:
        """Create the env and apply every config setting.

        Args:
            config: Settings (default ``SimConfig()``).
            policy: The policy that will drive it; a checkpoint trained with the people-cap observation gets
                it switched on (see :meth:`SimConfig.apply`).
            **overrides: SimConfig fields to change.
        """
        cfg = config if config is not None else SimConfig()
        if overrides:
            cfg = cfg.replace(**overrides)
        self.config = cfg
        self.raw = cfg.make_raw_env()
        cfg.apply(self.raw, model=policy)
        cfg.apply_controllers(self.raw)
        e = self.raw
        self.n_envs, self.robots_per_env = e.n_envs, e.robots_per_env
        self.num_agents = e.num_agents
        self.obs_dim = e.obs_dim
        self.agent_types = e.agent_types.copy()  # "amr" / "forklift" per agent
        self.is_forklift = e.is_forklift.copy()
        self.env_index = np.repeat(np.arange(self.n_envs), self.robots_per_env)
        per_env = [f"amr{i}" for i in range(e.n_amr)] + [f"forklift{i}" for i in range(e.n_fork)]
        self.agent_ids: list[str] = [f"env{k}/{n}" for k in range(self.n_envs) for n in per_env]
        self.observation_space = box_space((self.obs_dim,))
        self.action_space = multi_discrete_space(ACT_NVEC)
        self.single_observation_space = self.observation_space
        self.single_action_space = self.action_space
        self.steps = 0

    # ------------------------------------------------------------------
    def _info(self) -> dict[str, Any]:
        return {"agent_types": self.agent_types, "env_index": self.env_index}

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset every map and clear the stats counters.

        Args:
            seed: None draws each map from its own RNG stream (seeded by ``config.seed`` at creation) with a
                random family from ``config.families``. An int generates map ``i`` from ``seed + i`` with
                family ``families[i % len(families)]``, deterministically (the scheme of gigalog.eval with
                seed 900000).
            options: ``{"families": [...]}``: per-map families (cycled) for a seeded reset.

        Returns:
            ``(obs, info)``: a copy of the observations ``(num_agents, obs_dim)`` and the info dict
            (``agent_types``, ``env_index``).

        Raises:
            ValueError: ``options["families"]`` is empty.
        """
        fams = list((options or {}).get("families", self.config.families))
        if not fams:
            raise ValueError("options['families'] must name at least one map family")
        if seed is None:
            self.raw.reset()
        else:
            for i in range(self.n_envs):
                self.raw.reset_env(i, int(seed) + i, fams[i % len(fams)])
        self.raw.stats(clear=True)
        self.steps = 0
        return self.raw.obs.copy(), self._info()

    def step(
        self, actions: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Advance every map by one step (0.2 s).

        Args:
            actions: ``(num_agents, 4)`` ints, or None to keep the previous actions (for baseline controllers).

        Returns:
            ``(obs, rewards, terminated, truncated, info)``: copies of the observations and float32 rewards,
            ``terminated`` (always False), ``truncated`` (the 1200-step time limit) and the info dict, which
            gains ``episode_end_envs`` (indices of the maps that just ended) on a truncation step.

        Raises:
            ValueError: ``actions`` has the wrong shape, or a value outside ``[0, nvec)`` of its head
                (``action_space.nvec``); nothing is stepped then.
        """
        if actions is not None:
            actions = np.asarray(actions)
            if actions.shape != (self.num_agents, 4):
                raise ValueError(f"actions must have shape ({self.num_agents}, 4), got {actions.shape}")
            check_actions(actions)
        self.raw.step(actions)
        self.steps += 1
        trunc = self.raw.terminals.astype(bool)
        term = np.zeros(self.num_agents, bool)
        info = self._info()
        if trunc.any():
            info["episode_end_envs"] = np.unique(self.env_index[trunc])
        return self.raw.obs.copy(), self.raw.rewards.copy(), term, trunc, info

    @property
    def unwrapped(self) -> VectorEnv:
        """Return self (there are no wrappers; Gymnasium API compatibility)."""
        return self

    def stats(self, clear: bool = True) -> dict[str, float]:
        """Summed counters since the last clear (see gigalog.env.STAT_KEYS; gigalog.metrics() turns them into rates)."""
        return self.raw.stats(clear)

    def env_t(self, index: int) -> int:
        """Steps taken in map ``index``'s current episode."""
        return self.raw.env_t(index)

    def close(self) -> None:
        """Free the C batch."""
        self.raw.close()

    def __enter__(self) -> VectorEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        # At interpreter shutdown ctypes may already be torn down; nothing useful to report then.
        with contextlib.suppress(Exception):
            self.close()


# ---------------------------------------------------------------------- ParallelEnv
class ParallelEnv:
    """PettingZoo parallel API over a VectorEnv: dicts keyed by agent name ("env0/amr0", "env0/forklift3", ...).

    possible_agents is fixed; agents is the live list (all robots until the 1200-step time limit, then []
    until reset(), as PettingZoo expects). observation_space(agent) / action_space(agent) return the per-agent
    spaces. step(actions) -> (observations, rewards, terminations, truncations, infos), each a dict over the
    agents that were live before the step. Missing actions are only allowed for baseline-driven robots.
    """

    metadata: ClassVar[dict[str, Any]] = {"name": "gigalog_parallel_v0", "is_parallelizable": True}

    def __init__(self, config: SimConfig | None = None, policy: Any = None, **overrides: Any) -> None:
        """Create the underlying :class:`VectorEnv` (same arguments)."""
        self.venv = VectorEnv(config, policy=policy, **overrides)
        self.config = self.venv.config
        self.possible_agents: list[str] = list(self.venv.agent_ids)
        self.agents: list[str] = []
        self._idx = {a: k for k, a in enumerate(self.possible_agents)}
        self._types = {a: t for a, t in zip(self.possible_agents, self.venv.agent_types.tolist(), strict=True)}
        self._actions = np.zeros((self.venv.num_agents, 4), np.int32)
        self._policy_driven = self.config.controller == "policy"

    @property
    def unwrapped(self) -> ParallelEnv:
        """Return self (there are no wrappers; PettingZoo API compatibility)."""
        return self

    @property
    def num_agents(self) -> int:
        """Number of live agents."""
        return len(self.agents)

    @property
    def max_num_agents(self) -> int:
        """Number of possible agents."""
        return len(self.possible_agents)

    def observation_space(self, agent: str) -> Any:
        """Observation space of one agent (the same for all)."""
        return self.venv.observation_space

    def action_space(self, agent: str) -> Any:
        """Action space of one agent (the same for all)."""
        return self.venv.action_space

    def _infos(self) -> dict[str, dict[str, Any]]:
        return {a: {"type": self._types[a], "env": int(self.venv.env_index[self._idx[a]])} for a in self.agents}

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        """Reset every map (see :meth:`VectorEnv.reset`); returns per-agent observations and infos."""
        obs, _ = self.venv.reset(seed=seed, options=options)
        self.agents = list(self.possible_agents)
        return {a: obs[k] for k, a in enumerate(self.agents)}, self._infos()

    def step(self, actions: dict[str, Sequence[int]]) -> tuple[dict[str, Any], ...]:
        """Step every map.

        Args:
            actions: Agent name -> action ``[accel, steer, mast, interact]``. Robots without an entry keep
                their previous action, which is only allowed when a baseline drives them.

        Returns:
            ``(observations, rewards, terminations, truncations, infos)``, each a dict over the agents that
            were live before the step.

        Raises:
            RuntimeError: Every agent is done; call :meth:`reset`.
            KeyError: A policy-driven agent has no action.
            ValueError: An action has the wrong length or a value out of range; nothing is stepped and the
                stored previous actions are kept.
        """
        if not self.agents:
            raise RuntimeError("all agents are done: call reset()")
        new = self._actions.copy()
        for a in self.agents:
            if a in actions:
                new[self._idx[a]] = actions[a]
            elif self._policy_driven:
                raise KeyError(f"missing action for {a}")
        obs, rew, term, trunc, _ = self.venv.step(new)
        self._actions = new
        live = self.agents
        infos = self._infos()
        out = (
            {a: obs[self._idx[a]] for a in live},
            {a: float(rew[self._idx[a]]) for a in live},
            {a: bool(term[self._idx[a]]) for a in live},
            {a: bool(trunc[self._idx[a]]) for a in live},
            infos,
        )
        self.agents = [a for a in live if not (term[self._idx[a]] or trunc[self._idx[a]])]
        return out

    def state(self) -> np.ndarray:
        """Global state = all agents' observations stacked (num_agents, obs_dim)."""
        return self.venv.raw.obs.copy()

    def render(self) -> None:
        """No rendering; record a replay with :func:`gigalog.record_replay` instead."""
        return None

    def close(self) -> None:
        """Free the C batch."""
        self.venv.close()

    def stats(self, clear: bool = True) -> dict[str, float]:
        """See :meth:`VectorEnv.stats`."""
        return self.venv.stats(clear)


__all__ = [
    "FAMILIES",
    "FAM_NAMES",
    "Box",
    "MultiDiscrete",
    "ParallelEnv",
    "VectorEnv",
    "box_space",
    "multi_discrete_space",
]
