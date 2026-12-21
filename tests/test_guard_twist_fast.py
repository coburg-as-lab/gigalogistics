"""Exact guard v2 (``guard_twist``), virtual shield cost option (``virt_prot``) and the ``--fast`` learner."""

from __future__ import annotations

import argparse
import copy
import os

import numpy as np
import pytest
import torch

import gigalog
from gigalog.config import SimConfig, add_config_args, config_from_args
from gigalog.fast import FastLearner, features
from gigalog.policy import OBS_DIM, Policy
from gigalog.train import build_parser, ppo_update


def test_guard_twist_flag() -> None:
    p = argparse.ArgumentParser()
    add_config_args(p)
    assert config_from_args(p.parse_args(["--guard-twist"]), base=SimConfig()).guard_twist is True
    assert config_from_args(p.parse_args([]), base=SimConfig()).guard_twist is False


def _rollout(guard_twist: bool, steps: int = 900) -> tuple[np.ndarray, dict[str, float]]:
    cfg = SimConfig(n_envs=2, families=("hall",), threads=1, shield=True, guard_twist=guard_twist)
    env = cfg.make_raw_env()
    cfg.apply(env)
    cfg.apply_controllers(env, "dwb")
    for i in range(2):
        env.reset_env(i, 900000 + i, "hall")
    rng = np.random.default_rng(0)
    try:
        env.stats(clear=True)
        for _ in range(steps):
            a = np.stack([rng.integers(0, n, env.num_agents) for n in (5, 7, 3, 2)], 1).astype(np.int32)
            env.step(a)
        return env.obs.copy(), env.stats()
    finally:
        env.close()


def test_guard_twist_changes_guard_only_when_on() -> None:
    a, _ = _rollout(False)
    b, _ = _rollout(False)
    c, st = _rollout(True)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert st["coll_agent"] == 0


def _obs(n: int) -> torch.Tensor:
    x = torch.randn(n, OBS_DIM, generator=torch.Generator().manual_seed(0))
    x[: n // 2, 150:] = 0  # empty partner slots
    x[0, 108:] = 0  # no partner at all
    return x


def test_fast_features_match_policy() -> None:
    m, x = Policy(), _obs(64)
    with torch.no_grad():
        assert torch.allclose(features(m, x), m.features(x), atol=1e-5)


@pytest.mark.parametrize("threads", [1, 2])
def test_fast_update_matches_default(threads: int) -> None:
    n = 3000
    a = build_parser().parse_args(["--epochs", "1", "--minibatch", "2000"])
    m1, x = Policy(), _obs(n)
    m2 = copy.deepcopy(m1)
    act, logp, _, v = m1.act(x)
    g = torch.Generator().manual_seed(1)
    batch = [x, act, logp.detach(), torch.randn(n, generator=g), torch.randn(n, generator=g), v.detach()]
    torch.manual_seed(3)
    ppo_update(m1, torch.optim.SGD(m1.parameters(), lr=0.1), None, a, [*batch, torch.zeros(n)], value_only=False)
    fast = FastLearner(m2, threads, bf16=False)
    torch.manual_seed(3)
    fast.update(torch.optim.SGD(m2.parameters(), lr=0.1), a, batch, value_only=False)
    fast.close()
    for p, q in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.allclose(p, q, atol=1e-5)


def test_fast_act_logprob() -> None:
    m, x = Policy(), _obs(100)
    fast = FastLearner(m, 2, bf16=False)
    act, logp, v = fast.act(x)
    fast.close()
    ref, _, vref = m.evaluate(x, act)
    assert act.shape == (100, 4)
    assert torch.allclose(logp, ref, atol=1e-5)
    assert torch.allclose(v, vref, atol=1e-5)


def test_train_fast_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GIGALOG_LIB", os.environ.get("GIGALOG_LIB", ""))
    flags = "--envs 2 --horizon 8 --steps 400 --threads 1 --minibatch 128 --save_every 1 --fast 1 --shield 1"
    extra = "--shield_p0 0.5 --shield_p1 0.5 --keep_static 1 --guard_twist 1 --virt_prot 1"
    run = str(tmp_path / "r")
    gigalog.train([*flags.split(), *extra.split(), "--run", run])
    assert gigalog.load_policy(os.path.join(run, "model.pt")).args["fast"] == 1


def test_fast_rejects_unsupported_losses(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GIGALOG_LIB", os.environ.get("GIGALOG_LIB", ""))
    with pytest.raises(ValueError, match="--fast"):
        gigalog.train(["--envs", "1", "--threads", "1", "--fast", "1", "--aux", "0.1", "--run", str(tmp_path / "r")])
