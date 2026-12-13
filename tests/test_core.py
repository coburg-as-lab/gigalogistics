"""Low-level core: build, GigaLogEnv buffers, stats/metrics, maps, replays, baseline determinism,
legacy GIGALOG_* env-var handling of `python -m gigalog.eval`. Runs on the original tree too."""

import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
from conftest import ROOT

from gigalog import env as genv
from gigalog.env import ACT_NVEC, CTRL, STAT_KEYS, GigaLogEnv, metrics

N_AMR, N_FORK, N_PED = 8, 5, 4


def test_build_and_load(lib):
    genv.build()
    assert os.path.exists(genv.LIB)
    assert lib.sim_obs_dim() > 0


def test_build_compiles_from_scratch(tmp_path):
    """gcc + OpenMP can compile the C core (into a temp file; the repo lib is not touched)."""
    out = tmp_path / "lib.so"
    subprocess.check_call(
        ["gcc", "-O1", "-fopenmp", "-shared", "-fPIC", "-o", str(out), os.path.join(genv.CSRC, "gigalog.c"), "-lm"]
    )
    assert out.stat().st_size > 0


@pytest.fixture
def env():
    e = GigaLogEnv(n_envs=2, mode=1, families=("hall",), seed=1, ctrl="policy", threads=1)
    yield e
    e.close()


def test_shapes(env):
    from gigalog.policy import OBS_DIM

    n = 2 * (N_AMR + N_FORK)
    assert env.num_agents == n
    assert env.obs_dim == OBS_DIM
    assert env.obs.shape == (n, OBS_DIM) and env.obs.dtype == np.float32
    assert env.actions.shape == (n, 4) and env.actions.dtype == np.int32
    assert env.rewards.shape == (n,) and env.terminals.shape == (n,)
    assert list(ACT_NVEC) == [5, 7, 3, 2]
    assert list(env.agent_types[: N_AMR + N_FORK]) == ["amr"] * N_AMR + ["forklift"] * N_FORK
    assert env.is_fork.sum() == 2 * N_FORK


def test_step_random_actions(env):
    rng = np.random.default_rng(0)
    for i in range(2):
        env.reset_env(i, 900000 + i, "hall")
    for _ in range(20):
        a = np.stack([rng.integers(0, k, env.num_agents) for k in ACT_NVEC], 1).astype(np.int32)
        obs, rew, _term = env.step(a)
        assert np.isfinite(obs).all() and np.isfinite(rew).all()
    st = env.stats()
    assert list(st) == STAT_KEYS
    assert st["robsteps"] == 20 * env.num_agents


def test_metrics_keys():
    st = dict.fromkeys(STAT_KEYS, 0.0)
    st.update(orders=10, robsteps=18000, coll=2, fork_steps=9000, fork_orders=4)
    m = metrics(st)
    for k in (
        "robot_hours",
        "orders_per_rh",
        "coll_per_rh",
        "coll_per_1k_orders",
        "coll_ped_per_rh",
        "coll_overhead_per_rh",
        "coll_rack_per_rh",
        "ped_viol_per_rh",
        "stuck_frac",
        "highload_frac",
        "mean_ped_dist",
        "shield_frac",
        "fork_orders_per_rh",
        "amr_orders_per_rh",
    ):
        assert k in m
    assert m["robot_hours"] == pytest.approx(1.0)
    assert m["orders_per_rh"] == pytest.approx(10.0)
    assert m["coll_per_1k_orders"] == pytest.approx(200.0)
    assert m["fork_orders_per_rh"] == pytest.approx(8.0)
    assert m["amr_orders_per_rh"] == pytest.approx(12.0)


@pytest.mark.parametrize("family", ["hall", "yard", "site"])
def test_map_dict(family):
    e = GigaLogEnv(n_envs=1, mode=1, families=(family,), seed=3, threads=1)
    e.reset_env(0, 900003, family)
    m = e.map_dict(0)
    e.close()
    assert m["family"] == family
    assert m["width"] > 0 and m["height"] > 0
    assert set(m) == {"family", "width", "height", "zones", "rects", "racks", "stations"}
    assert m["zones"] and all(len(z) == 5 for z in m["zones"])
    assert all(len(r) == 7 and 1 <= r[4] <= 8 for r in m["rects"])
    assert all(len(r) == 5 and isinstance(r[4], list) for r in m["racks"])
    assert m["stations"] and all(len(s) == 5 and 0 <= s[2] <= 3 for s in m["stations"])


def test_replay_schema():
    """50-step replay against the keys of docs/REPLAY_SCHEMA.md."""
    from gigalog.replay import record

    rep = record(None, "hall", 900001, mode=1, ctrl="safety", steps=50)
    json.dumps(rep)
    assert set(rep) >= {"meta", "map", "agents", "frames", "events"}
    meta = rep["meta"]
    assert meta["dt"] == 0.2 and meta["family"] == "hall" and meta["mode"] == "2.5d" and meta["seed"] == 900001
    for k in ("title", "policy", "stats"):
        assert k in meta
    assert set(rep["map"]) == {"width", "height", "zones", "rects", "racks", "stations"}
    na = N_AMR + N_FORK + N_PED
    assert [a["type"] for a in rep["agents"]] == ["amr"] * N_AMR + ["forklift"] * N_FORK + ["ped"] * N_PED
    assert [a["id"] for a in rep["agents"]] == list(range(na))
    assert len(rep["frames"]) == 50
    assert all(len(f) == na and all(len(row) == 13 for row in f) for f in rep["frames"])
    for ev in rep["events"]:
        assert ev["type"] in ("pick", "drop", "collision", "order", "handling_start")
        assert {"t", "agent", "x", "y", "z"} <= set(ev)
        if ev["type"] == "collision":
            assert ev["with"] in ("static", "agent", "ped", "overhead", "rack")
        if ev["type"] == "order":
            assert len(ev["pick"]) == 3 and len(ev["drop"]) == 3
    # the schema doc lists the same top-level keys
    with open(os.path.join(ROOT, "docs", "REPLAY_SCHEMA.md")) as f:
        doc = f.read()
    for k in ("meta", "map", "agents", "frames", "events", "zones", "rects", "racks", "stations"):
        assert f'"{k}"' in doc


def _baseline_stats(ctrl, steps=300, mode=0):
    e = GigaLogEnv(n_envs=2, mode=mode, families=("hall",), seed=900000, ctrl=ctrl, threads=1, caution=(0.5, 0.5))
    for i in range(2):
        e.reset_env(i, 900000 + i, "hall")
    e.stats(clear=True)
    for _ in range(steps):
        e.step()
    st = e.stats()
    e.close()
    return st


@pytest.mark.parametrize("ctrl", ["safety", "dwb", "fleet", "fleet2"])
def test_baselines_deterministic(ctrl):
    a, b = _baseline_stats(ctrl), _baseline_stats(ctrl)
    assert a == b
    assert a["robsteps"] == 300 * 2 * (N_AMR + N_FORK)


# ---------------------------------------------------------------------- argument validation
@pytest.mark.parametrize(
    "kw",
    [dict(n_amr=-1), dict(n_ped=-1), dict(n_amr=40, n_fork=20, n_ped=5), dict(families=()), dict(families=[])],
)
def test_env_rejects_bad_sizes_before_c(kw):
    with pytest.raises(ValueError):
        GigaLogEnv(n_envs=1, threads=1, **kw)


def test_env_null_handle_raises(lib, monkeypatch):
    """If sim_create refuses (returns NULL), the constructor raises instead of keeping a None handle."""
    monkeypatch.setattr(genv, "check_counts", lambda *a: None)  # let 65 agents reach the C core
    with pytest.raises(ValueError, match="could not create"):
        GigaLogEnv(n_envs=1, n_amr=40, n_fork=20, n_ped=5, threads=1)


def test_family_mask_dedupes():
    assert genv.family_mask(["hall", "hall"]) == genv.family_mask(["hall"]) == 1
    assert genv.family_mask(("hall", "yard", "site", "yard")) == 7
    assert genv.family_mask("site") == 4
    with pytest.raises(KeyError):
        genv.family_mask(["warehouse"])


def test_duplicate_families_draw_only_those(lib):
    """'hall,hall' used to add up to the yard bit; now every map is a hall."""
    env = GigaLogEnv(n_envs=4, families=("hall", "hall"), threads=1, seed=3)
    try:
        env.reset()
        assert {env.map_dict(i)["family"] for i in range(4)} == {"hall"}
    finally:
        env.close()


def test_map_index_and_family_checked(env):
    n = env.n_envs
    calls = (
        lambda i: env.reset_env(i, 1, "hall"),
        env.set_record,
        env.env_t,
        env.frame,
        env.events,
        env.map_dict,
    )
    for bad in (-1, n):
        for call in calls:
            with pytest.raises(IndexError, match="map index"):
                call(bad)
    for fam in (-1, 3):
        with pytest.raises(ValueError, match="family id"):
            env.reset_env(0, 1, fam)
    with pytest.raises(KeyError):
        env.reset_env(0, 1, "warehouse")
    env.reset_env(n - 1, 1, 2)  # the last map and the last family id are fine


def test_ctrl_codes_checked(env):
    before = env.ctrl.copy()
    for bad in (-1, 5):
        codes = np.zeros(env.num_agents, np.int8)
        codes[1] = bad
        with pytest.raises(ValueError, match="controller codes"):
            env.set_ctrl(codes)
        assert np.array_equal(env.ctrl, before)
    with pytest.raises(KeyError):
        env.set_ctrl("nav2")
    env.set_ctrl(np.full(env.num_agents, 4))
    assert (env.ctrl == 4).all()


def test_ctrl_codes():
    assert CTRL == {"policy": 0, "safety": 1, "dwb": 2, "fleet": 3, "fleet2": 4}


# ------------------------------------------------------------ legacy env vars -> env setters
_PROBE = r"""
import json, sys
import gigalog.eval as E
from gigalog.env import GigaLogEnv
calls = []
for name in ("set_shield", "set_shield_p", "set_keep_static", "set_dock", "set_dock_pre", "set_assist_lift",
             "set_dispatch", "set_blparams", "set_ped_gov", "set_people", "set_standoff"):
    if hasattr(GigaLogEnv, name):
        orig = getattr(GigaLogEnv, name)
        def rec(self, *a, _n=name, _o=orig, **k):
            calls.append([_n, [x if isinstance(x, (int, float, str, bool)) else repr(x) for x in a]])
            return _o(self, *a, **k)
        setattr(GigaLogEnv, name, rec)
E.EP_STEPS = 2
E.run("safety", "hall", 1, 1, threads=1)
print("CALLS=" + json.dumps(calls))
"""


def _probe(envvars):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIGALOG_")}
    env.update(envvars, PYTHONPATH=ROOT, OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-c", _PROBE], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    line = [x for x in r.stdout.splitlines() if x.startswith("CALLS=")][-1]
    calls = {}
    for n, a in json.loads(line[6:]):
        calls.setdefault(n, []).append(a)
    return calls


def _truthy(args):
    return bool(args[0]) if args else True


def test_legacy_env_defaults():
    c = _probe({})
    assert not _truthy(c["set_shield"][-1])
    assert not _truthy(c["set_assist_lift"][-1])
    for n in ("set_keep_static", "set_dock", "set_dock_pre", "set_blparams", "set_ped_gov"):
        assert not any(_truthy(a) for a in c.get(n, [])), n
    assert not any(a and a[0] for a in c.get("set_dispatch", []))


def test_legacy_env_vars(tmp_path):
    bp = tmp_path / "bp.json"
    bp.write_text(json.dumps({"mode1": {"dwb": {"vscale": 0.9}}}))
    c = _probe(
        {
            "GIGALOG_SHIELD": "1",
            "GIGALOG_ASSIST": "1",
            "GIGALOG_DOCK": "0.35,0.15",
            "GIGALOG_DOCK_PRE": "1",
            "GIGALOG_DISPATCH": "1",
            "GIGALOG_BLPARAMS": str(bp),
            "GIGALOG_PED_GOV": "1",
        }
    )
    assert _truthy(c["set_shield"][0])
    assert _truthy(c["set_assist_lift"][-1])
    assert c["set_dock"][-1][:2] == [pytest.approx(0.35), pytest.approx(0.15)]
    assert _truthy(c["set_dock_pre"][-1])
    assert c["set_dispatch"][-1][0] == 1
    assert c["set_blparams"][-1][0] in ("dwb", 2)
    assert c["set_ped_gov"][-1][0] in (1, True)


def test_legacy_static_only():
    c = _probe({"GIGALOG_STATIC_ONLY": "1"})
    assert _truthy(c["set_shield"][-1])
    assert c["set_shield_p"][-1][0] == pytest.approx(1e-6)
    assert _truthy(c["set_keep_static"][-1])


def test_eval_cli_legacy_flags():
    r = subprocess.run(
        [sys.executable, "-m", "gigalog.eval", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=ROOT),
    )
    assert r.returncode == 0
    for flag in ("--ckpt", "--mode", "--maps", "--episodes", "--families", "--ctrls", "--out", "--threads"):
        assert re.search(re.escape(flag) + r"\b", r.stdout), flag


# ---------------------------------------------------------------------- library loading
_LIB_PROBE = r"""
import os, sys, warnings
import gigalog.env as E
built = []
E.build = lambda force=False: built.append(1)
L = E.lib()
print("BUILT", len(built), "SAME", E.lib() is L)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    E.lib(sys.argv[1])
    print("WARN", len(w), w[0].category.__name__ if w else "")
"""


def _lib_probe(lib_var, other):
    env = {k: v for k, v in os.environ.items() if k != "GIGALOG_LIB"}
    if lib_var:
        env["GIGALOG_LIB"] = lib_var
    env.update(PYTHONPATH=ROOT, OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-c", _LIB_PROBE, other], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_lib_builds_only_the_default_library(lib, tmp_path):
    snap = tmp_path / "snap.so"
    shutil.copy(genv.LIB, snap)
    assert _lib_probe(None, str(snap)) == ["BUILT", "1", "SAME", "True", "WARN", "1", "RuntimeWarning"]
    assert _lib_probe(str(snap), str(snap)) == ["BUILT", "0", "SAME", "True", "WARN", "0"]
    assert _lib_probe(genv.LIB, genv.LIB)[:2] == ["BUILT", "1"]


# ---------------------------------------------------------------------- build flags
def test_cflags_precedence(monkeypatch):
    monkeypatch.delenv("GIGALOG_CFLAGS", raising=False)
    assert genv.cflags() == ["-O3", "-march=native"] == list(genv.DEFAULT_CFLAGS)
    monkeypatch.setenv("GIGALOG_CFLAGS", "  ")
    assert genv.cflags() == ["-O3", "-march=native"]
    monkeypatch.setenv("GIGALOG_CFLAGS", "-O2 -march=x86-64-v2")
    assert genv.cflags() == ["-O2", "-march=x86-64-v2"]
    assert genv.cflags(march="x86-64-v3") == ["-O3", "-march=x86-64-v3"]


def test_build_flags_and_rebuild_on_change(monkeypatch, tmp_path):
    """build() passes the flags to gcc, keeps the default command line, and rebuilds when the flags change."""
    monkeypatch.delenv("GIGALOG_CFLAGS", raising=False)
    lib_path = str(tmp_path / "libgigalog.so")
    monkeypatch.setattr(genv, "LIB", lib_path)
    cmds = []

    def fake_gcc(cmd):
        cmds.append(cmd)
        with open(cmd[cmd.index("-o") + 1], "w") as f:
            f.write("x")

    monkeypatch.setattr(genv.subprocess, "check_call", fake_gcc)
    genv.build()
    assert cmds[-1][:6] == ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC"]
    assert not os.path.exists(lib_path + ".cflags")
    genv.build()
    assert len(cmds) == 1  # up to date
    genv.build(march="x86-64-v2")
    assert cmds[-1][1:3] == ["-O3", "-march=x86-64-v2"] and len(cmds) == 2
    genv.build(march="x86-64-v2")
    assert len(cmds) == 2
    monkeypatch.setenv("GIGALOG_CFLAGS", "-O2")
    genv.build()
    assert cmds[-1][1:3] == ["-O2", "-fopenmp"] and len(cmds) == 3
    monkeypatch.delenv("GIGALOG_CFLAGS")
    genv.build()  # back to the default flags: rebuild, stamp removed
    assert len(cmds) == 4 and not os.path.exists(lib_path + ".cflags")


# ---------------------------------------------------------------------- MultiEnv
@pytest.fixture
def menv(lib):
    from gigalog.env import MultiEnv

    m = MultiEnv([(1, 1, 1, 2), (2, 0, 0, 1)], seed=5, threads=1)
    yield m
    m.close()


def test_multienv_layout_and_step(menv):
    assert menv.n_envs == 3 and menv.num_agents == 2 * 2 + 2 * 1
    obs = menv.reset()
    assert obs.shape == (6, menv.obs_dim)
    o, r, t = menv.step(np.zeros((6, 4), np.int32))
    assert o.shape == (6, menv.obs_dim) and r.shape == (6,) and t.shape == (6,)


def test_multienv_setters(menv, clean_blparams):
    menv.set_dispatch(1)
    menv.set_blparams("dwb", {"vscale": 0.8})
    menv.reset_blparams()
    with pytest.raises(AttributeError, match="enable_fix"):
        _ = menv.fix
    menv.enable_fix()
    assert menv.fix.shape == (6,) and (menv.fix == -1).all()


def test_multienv_reset_env_maps_global_index(menv):
    """Map 2 is the first map of the second sub-env; regenerating it matches a single env seeded the same."""
    menv.reset()
    menv.reset_env(2, 900001, "yard")
    assert menv.envs[1].map_dict(0)["family"] == "yard"
    ref = GigaLogEnv(n_envs=1, n_amr=2, n_fork=0, n_ped=0, families=("yard",), threads=1)
    try:
        ref.reset_env(0, 900001, "yard")
        assert ref.map_dict(0) == menv.envs[1].map_dict(0)
    finally:
        ref.close()
    assert np.array_equal(menv.obs[4:6], menv.envs[1].obs)  # gathered right away
    menv.reset_env(1, 900002, "site")
    assert menv.envs[0].map_dict(1)["family"] == "site"
    for bad in (-1, 3):
        with pytest.raises(IndexError):
            menv.reset_env(bad, 1, "hall")


# ---------------------------------------------------------------------- OpenMP threads
def test_set_threads_optional_symbol(lib, monkeypatch):
    """set_threads uses sim_set_threads when the library has it and reports False otherwise."""
    with pytest.raises(ValueError):
        genv.set_threads(0)
    assert genv.set_threads(1) is hasattr(lib, "sim_set_threads")

    class _Lib:
        def __init__(self):
            self.calls = []

        def sim_set_threads(self, n):
            self.calls.append(n)

    fake = _Lib()
    monkeypatch.setattr(genv, "lib", lambda path=None: fake)
    assert genv.set_threads(3) is True and fake.calls == [3]
    monkeypatch.setattr(genv, "lib", lambda path=None: object())
    assert genv.set_threads(2) is False
