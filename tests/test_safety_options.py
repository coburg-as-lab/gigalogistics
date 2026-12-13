"""Safety options of the 1605 snapshot: the static-only exact guard, the no-progress watchdog, the
fault split of robot-robot collision costs, and the sampling temperature.

Bit-exactness against the original snapshot is covered by the golden cases (m0_fault_split_policy,
m1_temp_policy, m0_tiny_static_fault); these tests check what each option does.
"""

import numpy as np
import pytest
import torch

import gigalog
from gigalog.env import GigaLogEnv, MultiEnv
from gigalog.policy import OBS_DIM, Policy, policy_fn

IDLE = np.array([2, 3, 1, 0], np.int32)  # accel 0, yaw rate 0, mast hold, no interact


def _env(mode=0, family="hall", n_envs=1, standoff=True, static_only=False, fault_split=False):
    e = GigaLogEnv(n_envs=n_envs, mode=mode, families=(family,), seed=5, ctrl="policy", threads=1)
    e.set_standoff(standoff)
    if static_only:  # as SimConfig(static_only=True): every policy robot unshielded, static guard kept
        e.set_shield(True)
        e.set_shield_p(1e-6)
        e.set_keep_static(True)
    if fault_split:
        e.set_fault_split(True)
    e.caution[:] = 0.5
    e.clib.sim_set_ctrl_refresh(e.handle)
    for i in range(n_envs):
        e.reset_env(i, 900001 + i, family)
    return e


def _random_actions(rng, n):
    return np.stack([rng.integers(0, k, n) for k in (5, 7, 3, 2)], 1).astype(np.int32)


def _run_random(env, steps, seed=0):
    """Step with seeded random actions; returns (stats, summed reward per robot)."""
    rng = np.random.default_rng(seed)
    total = np.zeros(env.num_agents)
    for _ in range(steps):
        env.step(_random_actions(rng, env.num_agents))
        total += env.rewards
    st = env.stats()
    env.close()
    return st, total


@pytest.mark.parametrize("mode", [0, 1])
def test_static_only_never_hits_static_geometry(mode):
    """keep_static without the shield: static_exact_guard stops every move into racks, walls and pallets.

    Random actions without the watchdog (standoff off) hit static geometry with the static guard alone.
    """
    st, _ = _run_random(_env(mode=mode, n_envs=2, standoff=False, static_only=True), 600)
    assert st["coll_agent"] > 0  # the robots do drive around (no vehicle guard)
    assert st["coll_static"] == st["coll_rack"] == st["coll_ovh"] == 0


def test_watchdog_moves_idle_policy_robots_toward_their_target():
    """Policy robots that make no route progress for 30 s get 8 s on the local planner (standoff on)."""

    def route_gain(standoff):
        env = _env(standoff=standoff)
        d0 = env.obs[:, 18] * 50  # remaining route distance (m)
        for _ in range(400):
            env.step(np.tile(IDLE, (env.num_agents, 1)))
        gain = d0 - env.obs[:, 18] * 50
        env.close()
        return gain

    assert np.all(route_gain(False) == 0)  # nothing moves a robot that is told to stand still
    gain = route_gain(True)
    assert np.all(gain > 0.5) and gain.mean() > 5.0


def test_fault_split_changes_only_the_reward():
    a, ra = _run_random(_env(static_only=True), 300)
    b, rb = _run_random(_env(static_only=True, fault_split=True), 300)
    assert a["coll_agent"] > 0
    assert {k for k in a if a[k] != b[k]} == {"reward"}  # same motion and counters
    assert np.all(rb >= ra - 1e-4) and rb.sum() > ra.sum()  # the robot hit pays less, nobody pays more


def test_fault_split_setter_on_multienv():
    m = MultiEnv([(2, 1, 1, 1), (1, 1, 0, 1)], mode=0, seed=1, threads=1)
    try:
        m.set_fault_split(True)
        m.set_fault_split(False)
    finally:
        m.close()


def test_fault_split_old_library_raises(lib, monkeypatch):
    env = GigaLogEnv(n_envs=1, mode=0, families=("hall",), seed=1, threads=1)
    try:

        class _Old:  # a library snapshot from before the setter
            def __getattr__(self, name):
                if name == "sim_set_fault_split":
                    raise AttributeError(name)
                return getattr(lib, name)

        monkeypatch.setattr(env, "clib", _Old())
        with pytest.raises(RuntimeError, match="sim_set_fault_split"):
            env.set_fault_split(True)
    finally:
        monkeypatch.undo()
        env.close()


# ---------------------------------------------------------------------- temperature
@pytest.fixture
def model():
    torch.manual_seed(0)
    return Policy().eval()


def _obs(n=64, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).normal(size=(n, OBS_DIM)).astype(np.float32))


def test_temperature_one_is_the_default(model):
    x = _obs()
    torch.manual_seed(3)
    a = model.act(x)
    torch.manual_seed(3)
    b = model.act(x, temp=1.0)
    assert all(torch.equal(u, v) for u, v in zip(a, b, strict=True))


def test_temperature_sharpens_motion_heads_only(model):
    x = _obs()
    with torch.no_grad():
        _, _, ent1, _ = model.act(x)
        _, _, ent_lo, _ = model.act(x, temp=0.3)
        _, _, ent_hi, _ = model.act(x, temp=3.0)
    assert (ent_lo < ent1).all() and (ent_hi > ent1).all()
    # the interact head (index 3) keeps its logits; every head draws once from the RNG whatever the
    # temperature, so with the same seed head 3 samples the same actions
    with torch.no_grad():
        torch.manual_seed(5)
        a = model.act(x, temp=0.3)[0][:, 3]
        torch.manual_seed(5)
        b = model.act(x)[0][:, 3]
    assert torch.equal(a, b)


def test_policy_fn_and_loaded_policy_temperature(model, tmp_path):
    obs = _obs().numpy()
    torch.manual_seed(1)
    a = policy_fn(model, temp=0.5)(obs)
    path = tmp_path / "m.pt"
    torch.save({"model": model.state_dict(), "step": 0, "args": {}, "dock_u": 0.0}, path)
    pol = gigalog.load_policy(path, temperature=0.5)
    assert pol.temperature == 0.5
    torch.manual_seed(1)
    b = pol(obs)
    torch.manual_seed(1)
    c = policy_fn(pol, temp=0.5)(obs)
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_policy_fn_without_temp_argument_still_works():
    """Duck-typed models whose act() has no temp argument keep working at the default temperature."""

    class _M:
        def act(self, x, greedy=False):
            return torch.zeros(x.shape[0], 4, dtype=torch.long), None, None, None

    assert policy_fn(_M())(np.zeros((3, OBS_DIM), np.float32)).shape == (3, 4)


@pytest.mark.slow
def test_evaluate_uses_config_and_policy_temperature(model):
    """SimConfig.temperature reaches the sampler; a LoadedPolicy's own temperature overrides it."""
    from gigalog.policy import LoadedPolicy

    cfg = gigalog.SimConfig(n_envs=1, families=("hall",), threads=1, n_amr=2, n_fork=1, n_ped=0)

    def stats(policy, **kw):
        return gigalog.evaluate(policy, cfg.replace(**kw), maps=1, seed=0)["results"]["hall/policy"]["stats"]

    base = stats(model)
    cold = stats(model, temperature=0.2)
    assert base != cold
    assert stats(LoadedPolicy(model, temperature=0.2)) == cold
    assert stats(LoadedPolicy(model, temperature=1.0), temperature=0.2) == base
