"""gigalog.evaluate / run_baselines / record_replay (gigalog/api.py): result layout, reproducibility,
output files, and the replay schema of docs/REPLAY_SCHEMA.md."""

import json
import math
import os

import numpy as np
import pytest
from conftest import ckpt_path

import gigalog
from gigalog.env import DT, EP_STEPS, STAT_KEYS

RESULT_KEYS = {"mode", "ckpt", "maps", "episodes", "results"}


# ---------------------------------------------------------------------- evaluate / run_baselines
def test_run_baselines_layout_and_out(small_cfg, tmp_path, capsys, clean_blparams):
    out = tmp_path / "sub" / "res.json"
    res = gigalog.run_baselines(
        small_cfg(n_envs=1), controllers=("safety", "fleet2"), families=("hall", "yard"), verbose=True, out=str(out)
    )
    assert set(res) == RESULT_KEYS
    assert res["mode"] == 0 and res["ckpt"] is None and res["maps"] == 1 and res["episodes"] == 1
    assert list(res["results"]) == ["hall/safety", "hall/fleet2", "yard/safety", "yard/fleet2"]
    for r in res["results"].values():
        assert set(r["stats"]) == set(STAT_KEYS)
        assert r["metrics"] == gigalog.metrics(r["stats"])
        assert r["stats"]["robsteps"] == EP_STEPS * 13 and r["stats"]["episodes"] == 1
    assert json.loads(out.read_text()) == json.loads(json.dumps(res))
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4 and lines[0].startswith("hall  safety") and "orders/rh" in lines[0]


def test_run_baselines_deterministic(small_cfg):
    cfg = small_cfg(n_envs=1, mode="2.5d", shield=True, assist_lift=True)
    a = gigalog.run_baselines(cfg, controllers=("dwb",), maps=1)
    b = gigalog.run_baselines(cfg, controllers=("dwb",), maps=1)
    assert a == b


def test_evaluate_accepts_dict_config(small_cfg):
    d = small_cfg(n_envs=1, controller="safety").to_dict()
    res = gigalog.evaluate(None, d)
    assert list(res["results"]) == ["hall/safety"]


def test_evaluate_policy_controller_without_policy():
    """A "policy" controller without a policy drives with all-zero actions (as the old CLI without --ckpt)."""
    cfg = gigalog.SimConfig(n_envs=1, families="hall", threads=1, n_amr=2, n_fork=1)
    res = gigalog.evaluate(None, cfg, episodes=2)
    st = res["results"]["hall/policy"]["stats"]
    assert st["episodes"] == 2 and st["robsteps"] == 2 * EP_STEPS * 3
    assert st["orders"] == 0  # nobody moves


def test_run_baselines_with_tuned_params(small_cfg, clean_blparams):
    """Tuned parameters change the result; resetting them restores it (process-global in C)."""
    base = gigalog.run_baselines(small_cfg(n_envs=1), controllers=("safety",))
    tuned = small_cfg(n_envs=1, baseline_params={"safety": {"vscale": 0.6, "lane": 0.0}})
    res = gigalog.run_baselines(tuned, controllers=("safety",))
    assert res["results"]["hall/safety"]["stats"] != base["results"]["hall/safety"]["stats"]
    # applying a config is absolute: a default config after a tuned one runs the defaults again
    again = gigalog.run_baselines(small_cfg(n_envs=1), controllers=("safety",))
    assert again == base


def test_apply_resets_hand_set_blparams(small_cfg, clean_blparams):
    """SimConfig.apply restores the default baseline parameters before setting its own."""
    cfg = small_cfg(n_envs=1, controller="dwb")
    with gigalog.make_env(cfg) as env:
        env.reset(seed=900000)
        for _ in range(200):
            env.step(None)
        ref = env.stats()
    with gigalog.make_env(cfg) as env:
        env.raw.set_blparams("dwb", {"vscale": 0.6})
        cfg.apply(env.raw)  # discards the hand-set parameters
        env.reset(seed=900000)
        for _ in range(200):
            env.step(None)
        assert env.stats() == ref


@pytest.mark.needs_ckpt
@pytest.mark.slow
def test_evaluate_seed_reproducible(small_cfg, tmp_path):
    pol = gigalog.load_policy(ckpt_path(0))
    cfg = small_cfg(n_envs=1)
    a = gigalog.evaluate(pol, cfg, seed=7)
    b = gigalog.evaluate(ckpt_path(0), cfg, seed=7, out=str(tmp_path / "e.json"))  # a path works too
    assert a["results"] == b["results"]
    assert a["ckpt"] == b["ckpt"] == ckpt_path(0)
    assert json.loads((tmp_path / "e.json").read_text())["results"] == json.loads(json.dumps(b["results"]))


@pytest.mark.needs_ckpt
def test_evaluate_greedy_policy_and_mixed(small_cfg):
    pol = gigalog.load_policy(ckpt_path(0), greedy=True)
    cfg = small_cfg(n_envs=1, n_amr=2, n_fork=2)
    res = gigalog.evaluate(pol, cfg, controllers=("policy+dwb",), seed=0, ckpt="label")
    assert list(res["results"]) == ["hall/policy+dwb"] and res["ckpt"] == "label"
    assert res["results"]["hall/policy+dwb"]["stats"]["robsteps"] == EP_STEPS * 4


# ---------------------------------------------------------------------- record_replay vs docs/REPLAY_SCHEMA.md
def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_replay_schema(rep, n_agents, steps, mode="2d", family="hall"):
    """Assert that ``rep`` follows docs/REPLAY_SCHEMA.md (v2)."""
    assert set(rep) == {"meta", "map", "agents", "frames", "events"}
    meta = rep["meta"]
    assert {"title", "policy", "seed", "dt", "family", "mode", "stats", "rect_kinds", "station_kinds"} <= set(meta)
    assert meta["dt"] == DT and meta["family"] == family and meta["mode"] == mode
    assert set(meta["stats"]) == {
        "orders",
        "picks",
        "coll",
        "coll_static",
        "coll_agent",
        "coll_ped",
        "coll_ovh",
        "coll_rack",
        "pedviol",
    }
    assert meta["rect_kinds"][0] == "rack" and len(meta["rect_kinds"]) == 9 and len(meta["station_kinds"]) == 4

    mp = rep["map"]
    assert set(mp) == {"width", "height", "zones", "rects", "racks", "stations"}
    assert mp["width"] > 0 and mp["height"] > 0
    for z in mp["zones"]:
        assert len(z) == 5 and all(map(_is_num, z)) and z[4] in (0, 1, 2, 3)
    for r in mp["rects"]:
        assert len(r) == 7 and all(map(_is_num, r)) and 1 <= r[4] <= 8 and r[5] <= r[6]
    for r in mp["racks"]:
        assert len(r) == 5 and all(map(_is_num, r[:4])) and all(map(_is_num, r[4]))
    for s in mp["stations"]:
        assert len(s) == 5 and all(map(_is_num, s)) and s[2] in (0, 1, 2, 3)

    assert [a["id"] for a in rep["agents"]] == list(range(n_agents))
    assert {a["type"] for a in rep["agents"]} <= {"amr", "forklift", "ped"}

    assert len(rep["frames"]) == steps
    for fr in rep["frames"]:
        assert len(fr) == n_agents
        for row in fr:
            assert len(row) == 13 and all(map(_is_num, row))
            assert row[4] in (0, 1) and row[8] in (0, 1) and row[10] in (0, 1)

    n_st = len(mp["stations"])
    for ev in rep["events"]:
        assert ev["type"] in ("pick", "drop", "collision", "order", "handling_start")
        assert 0 <= ev["t"] <= steps and 0 <= ev["agent"] < n_agents
        if ev["type"] == "collision":
            assert ev["with"] in ("static", "agent", "ped", "overhead", "rack")
        if ev["type"] in ("pick", "drop", "handling_start"):
            assert 0 <= ev["station"] < n_st
        if ev["type"] == "order":
            assert 0 <= ev["pick_station"] < n_st and 0 <= ev["drop_station"] < n_st
            assert len(ev["pick"]) == 3 and len(ev["drop"]) == 3
            p = mp["stations"][ev["pick_station"]]
            assert ev["pick"] == [p[0], p[1], p[3]]


def test_record_replay_schema(tmp_path):
    cfg = gigalog.SimConfig(n_envs=1, controller="fleet", n_amr=3, n_fork=2, n_ped=2, threads=1)
    out = tmp_path / "a" / "rep.json"
    rep = gigalog.record_replay(None, cfg, family="hall", seed=900007, steps=200, out=str(out), title="T", label="L")
    check_replay_schema(rep, 7, 200)
    assert [a["type"] for a in rep["agents"]] == ["amr"] * 3 + ["forklift"] * 2 + ["ped"] * 2
    assert rep["meta"]["title"] == "T" and rep["meta"]["policy"] == "L" and rep["meta"]["seed"] == 900007
    assert any(ev["type"] == "order" for ev in rep["events"])
    assert json.loads(out.read_text()) == json.loads(json.dumps(rep))
    assert " " not in out.read_text()[:200]  # compact JSON


@pytest.mark.parametrize("family", ["yard", "site"])
def test_record_replay_schema_25d(family):
    cfg = gigalog.SimConfig(mode="2.5d", controller="dwb", shield=True, assist_lift=True, n_amr=2, n_fork=2)
    rep = gigalog.record_replay(None, cfg, family=family, seed=900011, steps=30)
    check_replay_schema(rep, 2 + 2 + 4, 30, mode="2.5d", family=family)
    assert rep["meta"]["policy"] == "dwb" and rep["meta"]["title"] == f"dwb · {family} map"


def test_record_replay_policy_controller_falls_back_to_fleet():
    rep = gigalog.record_replay(None, gigalog.SimConfig(n_amr=1, n_fork=1, n_ped=0), steps=3)
    assert rep["meta"]["policy"] == "fleet" and len(rep["frames"]) == 3


def test_record_replay_deterministic():
    cfg = gigalog.SimConfig(controller="safety", n_amr=2, n_fork=1, n_ped=1, caution=(0.2, 0.8))
    a = gigalog.record_replay(None, cfg, steps=40)
    b = gigalog.record_replay(None, cfg, steps=40)
    assert a == b


def test_record_replay_stops_at_episode_end():
    rep = gigalog.record_replay(None, gigalog.SimConfig(controller="safety", n_amr=1, n_fork=0, n_ped=0), steps=5000)
    assert len(rep["frames"]) == EP_STEPS


@pytest.mark.needs_ckpt
def test_record_replay_policy_torch_seed():
    pol = gigalog.load_policy(ckpt_path(0))
    cfg = gigalog.SimConfig(n_amr=2, n_fork=1, n_ped=1)
    a = gigalog.record_replay(pol, cfg, steps=40, torch_seed=3)
    b = gigalog.record_replay(ckpt_path(0), cfg, steps=40, torch_seed=3)
    check_replay_schema(a, 4, 40)
    assert a["meta"]["policy"] == "policy"
    assert a["frames"] == b["frames"]


# ---------------------------------------------------------------------- make_env helpers
def test_make_env_overrides_and_policy_ped_obs():
    class _P:
        ped_obs = True

    with gigalog.make_env(gigalog.SimConfig(threads=1), n_envs=1, n_amr=1, n_fork=1) as env:
        assert env.num_agents == 2
    with gigalog.make_env({"n_envs": 1, "n_amr": 1, "n_fork": 0, "threads": 1}, policy=_P()) as env:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (1, 220) and np.isfinite(obs).all()
    p = gigalog.make_parallel_env(None, n_envs=1, n_amr=1, n_fork=0, threads=1)
    assert p.possible_agents == ["env0/amr0"]
    p.close()


# ---------------------------------------------------------------------- media helpers on replays
def test_media_best_lift():
    from gigalog.media import best_lift

    agents = [{"id": 0, "type": "amr"}, {"id": 1, "type": "forklift"}, {"id": 2, "type": "forklift"}]
    ev = [
        {"type": "pick", "agent": 0, "t": 1, "z": 3.0},  # an AMR: ignored
        {"type": "drop", "agent": 1, "t": 5, "z": 0.0},
        {"type": "pick", "agent": 2, "t": 9, "z": 2.4},
        {"type": "drop", "agent": 1, "t": 12, "z": 1.2},
        {"type": "collision", "agent": 2, "t": 13, "z": 5.0},
    ]
    assert best_lift({"agents": agents, "events": ev}) == (2, 9, 2.4)
    assert best_lift({"agents": agents, "events": ev}, min_z=3.0) == (1, 5, 0.0)  # first forklift pick/drop
    assert best_lift({"agents": agents, "events": ev[:1]}) is None


@pytest.mark.parametrize("factory", ["make_env", "make_parallel_env"])
@pytest.mark.parametrize("as_path", [str, lambda p: p])
def test_make_env_resolves_checkpoint_path(tmp_path, monkeypatch, factory, as_path):
    """A checkpoint path as policy is loaded, so its ped_obs training flag switches the observation on."""
    import torch

    from gigalog.env import GigaLogEnv
    from gigalog.policy import Policy

    path = tmp_path / "ped_obs.pt"
    torch.manual_seed(0)
    torch.save({"model": Policy().state_dict(), "step": 0, "args": {"ped_obs": 1}, "dock_u": 0.0}, path)
    calls = []
    orig = GigaLogEnv.set_people
    monkeypatch.setattr(GigaLogEnv, "set_people", lambda self, *a: calls.append(a) or orig(self, *a))
    env = getattr(gigalog, factory)(gigalog.SimConfig(n_envs=1, n_amr=1, n_fork=0, threads=1), policy=as_path(path))
    env.close()
    assert calls == [(0.0, True)]


@pytest.mark.parametrize("extra", [[], ["--videos", "--mode", "2.5d"]])
def test_media_main_with_mocked_tools(tmp_path, monkeypatch, extra):
    """media.main records the policy and the baseline per family and asks the renderer for each shot."""
    import torch

    from gigalog import media
    from gigalog.policy import Policy

    ck = tmp_path / "m.pt"
    torch.save({"model": Policy().state_dict(), "args": {}}, ck)
    rec, shots, built = [], [], []

    def fake_record(fn, fam, seed, **kw):
        rec.append((fn is None, fam, seed, kw["label"]))
        events = [{"type": "pick", "agent": 9, "t": 100, "z": 2.0}]
        agents = [{"type": "amr"}] * 8 + [{"type": "forklift"}] * 5
        return {"meta": {"stats": {"orders": 1}, "dt": 0.2}, "agents": agents, "events": events}

    def fake_build(cmd):
        built.append(cmd)
        open(cmd[cmd.index("-o") + 1], "w").close()

    monkeypatch.setattr(media, "record", fake_record)
    monkeypatch.setattr(media, "node", lambda *a: shots.append([str(x) for x in a]))
    monkeypatch.setattr(media.subprocess, "check_call", fake_build)
    out = tmp_path / "o"
    media.main(["--ckpt", str(ck), "--out", str(out), "--families", "hall", "--steps", "100", *extra])
    assert rec == [(False, "hall", 900007, "ppo"), (True, "hall", 900007, "fleet")]
    assert len(built) == 1 and (out / "hall.json").exists()
    names = [os.path.basename(s[s.index("--still" if "--still" in s else "--out") + 1]) for s in shots]
    summary = json.loads((out / "summary.json").read_text())["hall"]
    assert summary["lift"] == {"agent": 9, "t": 20.0, "z": 2.0}
    if extra:
        assert names == [
            "hall_overview.jpg", "hall_lift.jpg", "hall_versus.mp4", "hall_lift.mp4",
            "hall_lift_fleet.jpg", "hall_lift_fleet.mp4",
        ]  # fmt: skip
        assert "lift_fleet" in summary
    else:
        assert names == ["hall_overview.jpg", "hall_lift.jpg"] and "lift_fleet" not in summary
