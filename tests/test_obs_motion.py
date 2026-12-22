"""Partner motion block of the observation (``obs_motion``) and the near-touch cost (``wtouch``)."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

import gigalog
from gigalog.config import SimConfig
from gigalog.env import GigaLogEnv, MultiEnv
from gigalog.policy import NPART, OBS_DIM, OBS_MOTION, Policy

WIDE = OBS_DIM + NPART * OBS_MOTION


def _random_actions(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.stack([rng.integers(0, k, n) for k in (5, 7, 3, 2)], 1).astype(np.int32)


def _pair(steps: int) -> tuple[GigaLogEnv, GigaLogEnv]:
    """Two identical envs after the same steps, the second with the motion block."""
    envs = GigaLogEnv(n_envs=2, seed=5, threads=1), GigaLogEnv(n_envs=2, seed=5, threads=1)
    envs[1].set_obs_motion()
    for e in envs:
        e.reset()
        rng = np.random.default_rng(0)
        for _ in range(steps):
            e.step(_random_actions(rng, e.num_agents))
    return envs


def test_motion_block_only_appends() -> None:
    a, b = _pair(60)
    try:
        assert b.obs.shape == (b.num_agents, WIDE)
        assert np.array_equal(a.obs, b.obs[:, :OBS_DIM])
        block = b.obs[:, OBS_DIM:].reshape(-1, NPART, OBS_MOTION)
        used = np.abs(b.obs[:, 108:OBS_DIM].reshape(-1, NPART, 14)).sum(-1) > 0
        assert np.isfinite(block).all()
        assert (block[~used] == 0).all()
        assert (block[..., :4] >= 0).all() and (block[..., :4] <= 1).all()
        assert np.abs(block[used][:, 4:7]).max() > 0
    finally:
        a.close()
        b.close()


def test_multi_env_motion_block() -> None:
    env = MultiEnv([(2, 1, 1, 1), (1, 1, 0, 2)], mode=0, seed=1, threads=1)
    env.set_obs_motion()
    obs = env.reset()
    assert obs.shape == (env.num_agents, WIDE)


def test_old_weights_give_the_same_policy() -> None:
    old, new = Policy(), Policy(obs_motion=True)
    new.load_weights(old.state_dict())
    x = torch.randn(16, WIDE)
    for p, q in zip(old(x[:, :OBS_DIM]), new(x), strict=True):
        assert torch.allclose(p, q, atol=1e-5)


def test_checkpoint_switches_the_block_on(tmp_path) -> None:
    path = os.path.join(tmp_path, "m.pt")
    torch.save({"model": Policy(obs_motion=True).state_dict(), "step": 0, "args": {"obs_motion": 1}}, path)
    pol = gigalog.load_policy(path)
    assert pol.obs_motion
    env = gigalog.make_env(SimConfig(n_envs=1, threads=1), policy=pol)
    try:
        obs, _ = env.reset(seed=900000)
        assert obs.shape[1] == WIDE == env.obs_dim
        assert pol(obs).shape == (env.num_agents, 4)
    finally:
        env.close()


@pytest.mark.parametrize("w", [0.0, 5.0])
def test_near_touch_cost_lowers_reward_only(w: float) -> None:
    def run(weight: float) -> tuple[np.ndarray, float]:
        env = GigaLogEnv(n_envs=2, seed=5, threads=1)
        env.set_shield(True, 0.0)
        env.set_shield_p(1e-6)
        env.set_guard_twist(True)
        env.set_w_touch(weight)
        env.reset()
        rng = np.random.default_rng(0)
        tot = 0.0
        for _ in range(400):
            _, rew, _ = env.step(_random_actions(rng, env.num_agents))
            tot += float(rew.sum())
        obs = env.obs.copy()
        env.close()
        return obs, tot

    (o0, r0), (o1, r1) = run(0.0), run(w)
    assert np.array_equal(o0, o1)
    assert r1 < r0 if w > 0 else r1 == r0
