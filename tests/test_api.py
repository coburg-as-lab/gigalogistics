"""Public API contract (PLAN.md): SimConfig, make_env (VectorEnv), make_parallel_env (ParallelEnv),
load_policy / evaluate / run_baselines / record_replay, and the `gigalog` CLI.

Written against the contract; every test skips cleanly when the API is not there (old tree)."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from conftest import ROOT

import gigalog

N_AMR, N_FORK = 8, 5


def need(*names, mod=gigalog):
    for n in names:
        if not hasattr(mod, n):
            pytest.skip(f"gigalog.{n} not available (API not on this tree)")
    return [getattr(mod, n) for n in names]


def small_cfg(**kw):
    (SimConfig,) = need("SimConfig")
    d = dict(mode="2d", families=("hall",), n_envs=2, threads=1)
    d.update(kw)
    return SimConfig(**d)


# ------------------------------------------------------------------ SimConfig
def test_simconfig_defaults():
    (SimConfig,) = need("SimConfig")
    c = SimConfig()
    exp = dict(
        families=("hall", "yard", "site"),
        n_envs=16,
        n_amr=8,
        n_fork=5,
        n_ped=4,
        seed=900000,
        threads=4,
        controller="policy",
        shield=False,
        static_only=False,
        assist_lift=False,
        dock=None,
        dock_pre=False,
        dispatch=0,
        baseline_params=None,
        ped_gov=0,
        ped_obs=None,
        standoff=True,
        caution=0.5,
    )
    for k, v in exp.items():
        got = getattr(c, k)
        assert (tuple(got) if k == "families" else got) == v, k
    assert c.mode in ("2d", "2.5d", 0, 1)  # PLAN example shows "2.5d"; old eval CLI default is mode 0


@pytest.mark.parametrize("m,other", [(0, "2d"), (1, "2.5d")])
def test_simconfig_mode_aliases(m, other):
    (SimConfig,) = need("SimConfig")
    a, b = SimConfig(mode=m), SimConfig(mode=other)
    if hasattr(a, "mode_id"):
        assert a.mode_id == b.mode_id == m
    else:
        assert a.to_dict()["mode"] == b.to_dict()["mode"]


def test_simconfig_from_environ_defaults():
    (SimConfig,) = need("SimConfig")
    a, b = SimConfig.from_environ(), SimConfig()
    for k in (
        "shield",
        "static_only",
        "assist_lift",
        "dock",
        "dock_pre",
        "dispatch",
        "baseline_params",
        "ped_gov",
        "ped_obs",
        "standoff",
    ):
        assert getattr(a, k) == getattr(b, k), k


def test_simconfig_from_environ_legacy(monkeypatch, tmp_path):
    (SimConfig,) = need("SimConfig")
    bp = str(tmp_path / "bp.json")
    for k, v in {
        "GIGALOG_SHIELD": "1",
        "GIGALOG_STATIC_ONLY": "1",
        "GIGALOG_ASSIST": "1",
        "GIGALOG_DOCK": "0.35,0.15",
        "GIGALOG_DOCK_PRE": "1",
        "GIGALOG_DISPATCH": "1",
        "GIGALOG_BLPARAMS": bp,
        "GIGALOG_PED_GOV": "1",
        "GIGALOG_PED_OBS": "1",
        "GIGALOG_STANDOFF": "0",
    }.items():
        monkeypatch.setenv(k, v)
    c = SimConfig.from_environ()
    assert c.shield is True and c.static_only is True and c.assist_lift is True
    assert tuple(c.dock) == pytest.approx((0.35, 0.15))
    assert c.dock_pre is True and c.dispatch == 1 and c.baseline_params == bp
    assert c.ped_gov == 1 and c.ped_obs is True and c.standoff is False


def test_simconfig_dict_json_roundtrip(tmp_path):
    (SimConfig,) = need("SimConfig")
    c = SimConfig(
        mode="2d",
        families=("yard",),
        shield=True,
        dock=(0.35, 0.15),
        dispatch=2,
        seed=5,
        baseline_params={"dwb": {"vscale": 0.9}},
    )
    for to, frm in (("to_dict", "from_dict"), ("to_json", "from_json")):
        if not (hasattr(c, to) and hasattr(SimConfig, frm)):
            pytest.skip(f"SimConfig.{to}/{frm} missing")
    d = c.to_dict()
    json.dumps(d)
    assert SimConfig.from_dict(d) == c
    assert SimConfig.from_json(c.to_json()) == c


# ------------------------------------------------------------------ VectorEnv
def _shape(space):
    return tuple(getattr(space, "shape", ()) or ())


def test_make_env_vector():
    (make_env,) = need("make_env")
    from gigalog.policy import OBS_DIM

    env = make_env(small_cfg(controller="policy"))
    n = 2 * (N_AMR + N_FORK)
    try:
        assert env.num_agents == n
        r = env.reset(seed=0)
        assert isinstance(r, tuple) and len(r) == 2
        obs, info = r
        assert isinstance(info, dict)
        assert obs.shape == (n, OBS_DIM) and obs.dtype == np.float32
        acts = np.zeros((n, 4), np.int32)
        out = env.step(acts)
        assert len(out) == 5
        obs, rew, term, trunc, info = out
        assert obs.shape == (n, OBS_DIM)
        assert np.shape(rew) == (n,) and np.shape(term) == (n,) and np.shape(trunc) == (n,)
        assert isinstance(info, dict)
        # spaces
        assert _shape(env.observation_space)[-1] == OBS_DIM
        assert _shape(env.action_space)[-1] == 4
        nvec = np.asarray((env.single_action_space if hasattr(env, "single_action_space") else env.action_space).nvec)
        assert nvec.reshape(-1, 4)[0].tolist() == [5, 7, 3, 2]
    finally:
        env.close()


def test_make_env_reset_seed_reproducible():
    (make_env,) = need("make_env")
    e1, e2 = make_env(small_cfg()), make_env(small_cfg())
    try:
        o1, _ = e1.reset(seed=3)
        o2, _ = e2.reset(seed=3)
        assert np.array_equal(o1, o2)
        a = np.ones((e1.num_agents, 4), np.int32)
        for _ in range(5):
            o1 = e1.step(a)[0].copy()
            o2 = e2.step(a)[0].copy()
        assert np.array_equal(o1, o2)
    finally:
        e1.close()
        e2.close()


# ------------------------------------------------------------------ ParallelEnv
def test_make_parallel_env():
    (make_parallel_env,) = need("make_parallel_env")
    from gigalog.policy import OBS_DIM

    penv = make_parallel_env(small_cfg())
    try:
        obs, infos = penv.reset(seed=0)
        agents = list(penv.agents)
        assert len(agents) == 2 * (N_AMR + N_FORK)
        assert "env0/amr0" in agents and "env0/forklift0" in agents and "env1/forklift4" in agents
        assert set(obs) == set(agents) and set(infos) == set(agents)
        assert np.asarray(obs["env0/amr0"]).shape == (OBS_DIM,)
        assert _shape(penv.observation_space("env0/amr0")) == (OBS_DIM,)
        sp = penv.action_space("env0/forklift0")
        assert list(np.asarray(sp.nvec)) == [5, 7, 3, 2]
        acts = {a: np.zeros(4, np.int64) for a in agents}
        out = penv.step(acts)
        assert len(out) == 5
        for d in out:
            assert isinstance(d, dict)
        o, r, te, tr, _infos = out
        assert set(o) <= set(agents) and set(r) == set(o) and set(te) == set(o) and set(tr) == set(o)
    finally:
        penv.close()


# ------------------------------------------------------------------ evaluate / baselines / policy
def _res_stats(res, key):
    r = res.get("results", res)
    v = r[key]
    return v.get("stats", v)


def test_run_baselines_matches_eval_run():
    (run_baselines,) = need("run_baselines")
    import gigalog.eval as E

    cfg = small_cfg(mode="2d", families=("hall",), n_envs=1, controller="safety")
    res = (
        run_baselines(cfg, controllers=("safety",), maps=1)
        if _accepts(run_baselines, "maps")
        else run_baselines(cfg, controllers=("safety",))
    )
    ref = E.run("safety", "hall", 0, 1, threads=1)
    assert _res_stats(res, "hall/safety") == ref


def _accepts(fn, kw):
    import inspect

    try:
        return kw in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


@pytest.mark.needs_ckpt
def test_load_policy(ckpt2d):
    (load_policy,) = need("load_policy")
    pol = load_policy(ckpt2d)
    assert callable(pol) and hasattr(pol, "greedy") and hasattr(pol, "ped_obs")
    from gigalog.policy import OBS_DIM

    a = np.asarray(pol(np.zeros((6, OBS_DIM), np.float32)))
    assert a.shape == (6, 4)
    assert (a >= 0).all() and (a < np.array([5, 7, 3, 2])).all()


@pytest.mark.needs_ckpt
def test_evaluate_matches_eval_run(ckpt2d):
    """evaluate() with the torch RNG seeded gives exactly the stats of gigalog.eval.run (old path)."""
    evaluate, load_policy = need("evaluate", "load_policy")
    import torch

    import gigalog.eval as E
    from gigalog.policy import Policy

    cfg = small_cfg(mode="2d", families=("hall",), n_envs=1)
    pol = load_policy(ckpt2d)  # building a Policy consumes torch RNG (orthogonal init): seed after loading
    torch.manual_seed(0)
    res = evaluate(pol, cfg, maps=1, episodes=1)
    ck = torch.load(ckpt2d)
    model = Policy()
    model.load_state_dict(ck["model"])
    model.eval()
    model.ped_obs = bool(ck.get("args", {}).get("ped_obs", 0))
    torch.manual_seed(0)
    ref = E.run("policy", "hall", 0, 1, model, 1, threads=1)
    assert _res_stats(res, "hall/policy") == ref


def test_record_replay(tmp_path):
    (record_replay,) = need("record_replay")
    out = tmp_path / "r.json"
    kw = {"steps": 30} if _accepts(record_replay, "steps") else {}
    record_replay(None, small_cfg(n_envs=1, controller="safety"), family="hall", seed=900001, out=str(out), **kw)
    data = json.loads(out.read_text())
    reps = data if isinstance(data, list) else [data]
    for rep in reps:
        assert {"meta", "map", "agents", "frames", "events"} <= set(rep)
        assert rep["meta"]["family"] == "hall"


def test_metrics_reexport():
    (metrics,) = need("metrics")
    from gigalog.env import metrics as m0

    assert metrics is m0


# ------------------------------------------------------------------ CLI
def _cli_available():
    return os.path.exists(os.path.join(ROOT, "gigalog", "__main__.py")) or os.path.exists(
        os.path.join(ROOT, "gigalog", "cli.py")
    )


@pytest.mark.parametrize("sub", ["eval", "train", "replay", "build"])
def test_cli_help(sub):
    if not _cli_available():
        pytest.skip("gigalog CLI not on this tree")
    r = subprocess.run(
        [sys.executable, "-m", "gigalog", sub, "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=ROOT),
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    if sub == "eval":
        for flag in (
            "--mode",
            "--ckpt",
            "--shield",
            "--assist",
            "--static-only",
            "--dock",
            "--dock-pre",
            "--dispatch",
            "--baseline-params",
            "--ped-gov",
            "--seed",
        ):
            assert flag in r.stdout, flag
