"""VectorEnv / ParallelEnv (gigalog/envs.py): seeding, spaces, agent naming, the 1200-step time limit with
same-step autoreset, action validation and lifetime; and the fallback space classes."""

import numpy as np
import pytest

from gigalog.env import ACT_NVEC, EP_STEPS
from gigalog.envs import Box, MultiDiscrete, ParallelEnv, VectorEnv, box_space, multi_discrete_space

N_AMR, N_FORK = 2, 1


@pytest.fixture
def venv(small_cfg):
    env = VectorEnv(small_cfg(n_amr=N_AMR, n_fork=N_FORK, n_ped=1))
    yield env
    env.close()


def _random_actions(env, seed):
    return np.random.default_rng(seed).integers(0, ACT_NVEC, size=(env.num_agents, 4)).astype(np.int32)


# ---------------------------------------------------------------------- VectorEnv
def test_vector_layout(venv):
    n = 2 * (N_AMR + N_FORK)
    assert venv.num_agents == n and venv.n_envs == 2 and venv.robots_per_env == N_AMR + N_FORK
    assert venv.agent_ids == [
        "env0/amr0",
        "env0/amr1",
        "env0/forklift0",
        "env1/amr0",
        "env1/amr1",
        "env1/forklift0",
    ]
    assert venv.agent_types.tolist() == ["amr", "amr", "forklift"] * 2
    assert venv.is_forklift.tolist() == [False, False, True] * 2
    assert venv.env_index.tolist() == [0, 0, 0, 1, 1, 1]
    assert venv.unwrapped is venv
    assert venv.metadata["autoreset_mode"] == "same-step" and venv.metadata["episode_steps"] == EP_STEPS


def test_vector_overrides(small_cfg):
    with VectorEnv(small_cfg(), n_envs=1, n_amr=1, n_fork=0) as env:
        assert env.num_agents == 1 and env.config.n_envs == 1 and env.agent_ids == ["env0/amr0"]


def test_vector_spaces_contain_obs_and_actions(venv):
    obs, info = venv.reset(seed=0)
    assert set(info) == {"agent_types", "env_index"}
    for row in obs:
        assert venv.observation_space.contains(row)
    assert venv.single_observation_space is venv.observation_space
    assert venv.single_action_space is venv.action_space
    for a in _random_actions(venv, 0):
        assert venv.action_space.contains(a)
    assert not venv.action_space.contains(np.array([5, 0, 0, 0]))
    assert not venv.action_space.contains(np.array([0, 0, 0, -1]))
    assert not venv.action_space.contains(np.zeros(3, int))
    sample = venv.action_space.sample()
    assert venv.action_space.contains(sample)


def test_vector_reset_seed_reproducible(venv):
    acts = _random_actions(venv, 1)
    o1, _ = venv.reset(seed=900000)
    r1 = [venv.step(acts)[1] for _ in range(10)]
    o2, _ = venv.reset(seed=900000)
    r2 = [venv.step(acts)[1] for _ in range(10)]
    assert np.array_equal(o1, o2)
    assert all(np.array_equal(a, b) for a, b in zip(r1, r2, strict=True))
    o3, _ = venv.reset(seed=900001)
    assert not np.array_equal(o1, o3)
    assert venv.steps == 0  # reset() restarts the step counter


def test_vector_reset_seed_shifts_per_map(small_cfg):
    """Map i is built from seed + i: map 1 of reset(seed=s) equals map 0 of reset(seed=s+1)."""
    with VectorEnv(small_cfg(n_amr=N_AMR, n_fork=N_FORK)) as env:
        a, _ = env.reset(seed=5)
        b, _ = env.reset(seed=6)
        k = env.robots_per_env
        assert np.array_equal(a[k : 2 * k], b[:k])


def test_vector_reset_options_families(small_cfg):
    with VectorEnv(small_cfg(n_envs=1)) as e1, VectorEnv(small_cfg(n_envs=1, families="yard")) as e2:
        o1, _ = e1.reset(seed=3, options={"families": ["yard"]})
        o2, _ = e2.reset(seed=3)
        assert np.array_equal(o1, o2)


def test_vector_reset_empty_families_option(venv):
    with pytest.raises(ValueError, match="families"):
        venv.reset(seed=0, options={"families": []})


def test_vector_unseeded_reset_follows_config_seed(small_cfg):
    with VectorEnv(small_cfg()) as a, VectorEnv(small_cfg()) as b, VectorEnv(small_cfg(seed=1)) as c:
        oa, ob, oc = a.reset()[0], b.reset()[0], c.reset()[0]
        assert np.array_equal(oa, ob)
        assert not np.array_equal(oa, oc)
        assert not np.array_equal(oa, a.reset()[0])  # the map stream moves on


def test_vector_step_returns_copies(venv):
    venv.reset(seed=0)
    obs, rew, term, trunc, info = venv.step(_random_actions(venv, 0))
    assert obs.dtype == np.float32 and rew.dtype == np.float32
    assert term.dtype == bool and trunc.dtype == bool and not term.any() and not trunc.any()
    assert "episode_end_envs" not in info
    obs[:] = 123.0
    assert not np.array_equal(venv.raw.obs, obs)


@pytest.mark.parametrize("shape", [(6, 3), (5, 4), (6,), (24,)])
def test_vector_action_shape_error(venv, shape):
    venv.reset(seed=0)
    with pytest.raises(ValueError, match="actions must have shape"):
        venv.step(np.zeros(shape, np.int32))


BAD_ACTIONS = [[5, 0, 0, 0], [0, 7, 0, 0], [-1, 0, 0, 0], [0, 0, 3, 0], [0, 0, 0, 2], [0, -1, 0, 0]]


@pytest.mark.parametrize("bad", BAD_ACTIONS)
def test_vector_action_value_error(venv, monkeypatch, bad):
    venv.reset(seed=0)

    def reached_c(*a, **k):  # never let the bad actions reach the C core
        raise AssertionError("out-of-range actions were passed to the C core")

    monkeypatch.setattr(venv.raw, "step", reached_c)
    acts = np.zeros((venv.num_agents, 4), np.int32)
    acts[0] = bad
    with pytest.raises(ValueError, match="out of range"):
        venv.step(acts)


@pytest.mark.parametrize("bad", BAD_ACTIONS)
def test_raw_step_rejects_bad_actions_and_keeps_buffer(venv, bad):
    """GigaLogEnv.step checks too, and leaves the action buffer and the simulation untouched."""
    raw = venv.raw
    venv.reset(seed=0)
    good = np.ones((raw.num_agents, 4), np.int32)
    raw.step(good)
    t = raw.env_t(0)
    acts = good.copy()
    acts[-1] = bad
    with pytest.raises(ValueError, match="out of range"):
        raw.step(acts)
    assert np.array_equal(raw.actions, good) and raw.env_t(0) == t


def test_highest_valid_actions_accepted(venv):
    venv.reset(seed=0)
    top = np.tile(np.array(ACT_NVEC) - 1, (venv.num_agents, 1))
    venv.step(top)
    venv.raw.step(np.zeros((venv.num_agents, 4), np.int64))  # any integer dtype


def test_vector_truncation_and_autoreset(small_cfg):
    """Baseline robots (step(None)) through one full episode: truncation on step 1200, then a new episode."""
    with VectorEnv(small_cfg(controller="safety")) as env:
        env.reset(seed=900000)
        for t in range(1, EP_STEPS):
            _, _, term, trunc, info = env.step(None)
            assert not trunc.any() and not term.any(), t
            assert env.env_t(0) == t
        _, _, term, trunc, info = env.step(None)
        assert trunc.all() and not term.any()
        assert info["episode_end_envs"].tolist() == [0, 1]
        assert env.env_t(0) == 0 and env.env_t(1) == 0
        st = env.stats(clear=True)
        assert st["episodes"] == 2 and st["robsteps"] == EP_STEPS * env.num_agents
        _, _, _, trunc, info = env.step(None)  # stepping on after the auto-reset is fine
        assert not trunc.any() and "episode_end_envs" not in info and env.env_t(0) == 1
        assert env.steps == EP_STEPS + 1


def test_vector_stats_clear(venv):
    venv.reset(seed=0)
    for _ in range(3):
        venv.step(_random_actions(venv, 0))
    st = venv.stats(clear=False)
    assert st["robsteps"] == 3 * venv.num_agents
    assert venv.stats()["robsteps"] == 3 * venv.num_agents
    assert venv.stats()["robsteps"] == 0
    venv.step(_random_actions(venv, 0))
    venv.reset(seed=0)  # reset clears the counters too
    assert venv.stats()["robsteps"] == 0


def test_vector_close_twice_and_context(small_cfg):
    env = VectorEnv(small_cfg(n_envs=1))
    env.close()
    env.close()
    assert env.raw.handle is None
    with VectorEnv(small_cfg(n_envs=1)) as env2:
        env2.reset(seed=0)
    assert env2.raw.handle is None
    env2.__del__()  # must not raise after close


# ---------------------------------------------------------------------- ParallelEnv
@pytest.fixture
def penv(small_cfg):
    env = ParallelEnv(small_cfg(n_amr=N_AMR, n_fork=N_FORK, n_ped=1))
    yield env
    env.close()


def _zero_actions(env):
    return {a: np.zeros(4, np.int64) for a in env.agents}


def test_parallel_names_and_reset(penv):
    assert penv.agents == [] and penv.num_agents == 0 and penv.max_num_agents == 6
    obs, infos = penv.reset(seed=0)
    assert penv.agents == penv.possible_agents and penv.num_agents == 6
    assert list(obs) == penv.possible_agents
    assert infos["env1/forklift0"] == {"type": "forklift", "env": 1}
    assert infos["env0/amr1"] == {"type": "amr", "env": 0}
    assert np.array_equal(penv.state(), np.stack([obs[a] for a in penv.agents]))
    assert penv.unwrapped is penv and penv.render() is None
    assert penv.metadata["name"] == "gigalog_parallel_v0"
    for a in penv.agents:
        assert penv.observation_space(a).contains(obs[a])
        assert penv.action_space(a).contains(penv.action_space(a).sample())


def test_parallel_matches_vector(small_cfg):
    cfg = small_cfg(n_amr=N_AMR, n_fork=N_FORK)
    with VectorEnv(cfg) as v:
        p = ParallelEnv(cfg)
        acts = _random_actions(v, 4)
        vo, _ = v.reset(seed=11)
        po, _ = p.reset(seed=11)
        assert all(np.array_equal(po[a], vo[k]) for k, a in enumerate(p.agents))
        vo, vr, _, _, _ = v.step(acts)
        po, pr, pte, ptr, _ = p.step({a: acts[k] for k, a in enumerate(p.agents)})
        for k, a in enumerate(p.possible_agents):
            assert np.array_equal(po[a], vo[k]) and pr[a] == pytest.approx(float(vr[k]))
            assert pte[a] is False and ptr[a] is False
        assert p.stats()["robsteps"] == v.stats()["robsteps"]
        p.close()


def test_parallel_missing_action_policy(penv):
    penv.reset(seed=0)
    acts = _zero_actions(penv)
    del acts["env1/amr0"]
    with pytest.raises(KeyError, match="env1/amr0"):
        penv.step(acts)


def test_parallel_missing_action_baseline_ok(small_cfg):
    p = ParallelEnv(small_cfg(controller="dwb", n_envs=1, n_amr=1, n_fork=1))
    try:
        p.reset(seed=0)
        out = p.step({})
        assert set(out[0]) == {"env0/amr0", "env0/forklift0"}
    finally:
        p.close()


@pytest.mark.parametrize("bad", BAD_ACTIONS[:2])
def test_parallel_bad_action_rejected(penv, bad):
    penv.reset(seed=0)
    acts = _zero_actions(penv)
    acts[penv.agents[0]] = bad
    with pytest.raises(ValueError, match="out of range"):
        penv.step(acts)
    penv.step(_zero_actions(penv))  # the bad action was not kept


def test_parallel_step_before_reset(penv):
    with pytest.raises(RuntimeError, match="reset"):
        penv.step({})


def test_parallel_truncation_clears_agents(small_cfg):
    p = ParallelEnv(small_cfg(controller="safety", n_envs=1, n_amr=1, n_fork=1))
    try:
        p.reset(seed=900000)
        for _ in range(EP_STEPS - 1):
            p.step({})
        assert len(p.agents) == 2
        _, _, terms, truncs, _ = p.step({})
        assert all(truncs.values()) and not any(terms.values())
        assert p.agents == [] and p.num_agents == 0
        with pytest.raises(RuntimeError):
            p.step({})
        p.reset(seed=900000)
        assert len(p.agents) == 2
    finally:
        p.close()


def test_parallel_close_twice(small_cfg):
    p = ParallelEnv(small_cfg(n_envs=1))
    p.close()
    p.close()


# ---------------------------------------------------------------------- fallback spaces
def test_fallback_box():
    b = Box(-1.0, 2.0, shape=(3,), seed=0)
    assert b.shape == (3,) and b.dtype == np.float32 and repr(b) == "Box((3,), float32)"
    s = b.sample()
    assert s.shape == (3,) and s.dtype == np.float32 and b.contains(s) and s in b
    assert not b.contains(np.array([3.0, 0.0, 0.0])) and not b.contains(np.zeros(2))
    b.seed(1)
    s1 = b.sample()
    assert b.seed(1) == [1] and np.array_equal(b.sample(), s1)


def test_fallback_box_unbounded_sample():
    b = Box(-np.inf, np.inf, shape=(4,), seed=0)
    s = b.sample()
    assert np.all(np.abs(s) <= 1.0) and b.contains(s)


def test_fallback_multidiscrete():
    m = MultiDiscrete([5, 7, 3, 2], seed=0)
    assert m.shape == (4,) and m.dtype == np.int64 and repr(m) == "MultiDiscrete([5, 7, 3, 2])"
    samples = np.stack([m.sample() for _ in range(200)])
    assert samples.min() == 0 and (samples.max(0) == np.array([4, 6, 2, 1])).all()
    assert all(s in m for s in samples)
    assert not m.contains([5, 0, 0, 0]) and not m.contains([0, 0, 0])
    m.seed(3)
    a = m.sample()
    m.seed(3)
    assert np.array_equal(a, m.sample())


def test_space_factories():
    b = box_space((220,))
    m = multi_discrete_space(ACT_NVEC)
    assert tuple(b.shape) == (220,) and list(np.asarray(m.nvec)) == ACT_NVEC
