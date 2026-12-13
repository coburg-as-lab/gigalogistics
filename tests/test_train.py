"""PPO training (gigalog/train.py) on tiny settings: argument handling, the run folder layout, checkpoint
format, resuming from --init, determinism, and the training-curve plot (gigalog/plots.py) of the log."""

import argparse
import csv
import importlib
import json
import math
import os
import shutil

import pytest
import torch

import gigalog
from gigalog import cli, plots
from gigalog.api import train
from gigalog.env import LIB

# `from gigalog import train` gives the function or the (callable) module depending on import order
T = importlib.import_module("gigalog.train")

# 1 map x 3 robots x 16 steps = 48 robot-steps per update; 5 updates = one log row and one checkpoint
TINY = {"envs": 1, "amr": 2, "fork": 1, "ped": 1, "horizon": 16, "minibatch": 32, "epochs": 1, "threads": 1}
TINY_STEPS = 48 * 5


@pytest.fixture(autouse=True)
def _restore_lib_var(monkeypatch):
    """train() points GIGALOG_LIB at the run's library snapshot; undo that after the test."""
    monkeypatch.setenv("GIGALOG_LIB", LIB)


def tiny(run, **kw):
    d = dict(TINY, run=str(run), steps=TINY_STEPS, save_every=5)
    d.update(kw)
    return d


def _state(path):
    return torch.load(path)["model"]


def _log_rows(run, skip=("time", "sps")):
    """log.csv rows without the wall-clock columns."""
    with open(run / "log.csv") as f:
        return [{k: v for k, v in r.items() if k not in skip} for r in csv.DictReader(f)]


def _same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------------- arguments
def test_gigalog_train_stays_callable(tmp_path, monkeypatch):
    """Importing the gigalog.train submodule replaces the package attribute; the module itself is callable."""
    importlib.import_module("gigalog.train")
    assert callable(gigalog.train)
    seen = []
    monkeypatch.setattr(T, "train", lambda args=None: seen.append(args) or "run-dir")
    assert gigalog.train({"steps": 0}) == "run-dir" and seen == [{"steps": 0}]
    assert gigalog.train() == "run-dir" and seen[-1] is None


def test_parse_args_forms():
    ns = argparse.Namespace(x=1)
    assert T.parse_args(ns) is ns
    a = T.parse_args({"steps": 1000, "dock-pre": 1, "init": None, "mode": "1"})
    assert a.steps == 1000.0 and isinstance(a.steps, float) and a.dock_pre == 1 and a.mode == 1
    assert a.init is None and a.envs == 96  # defaults kept
    b = T.parse_args(["--mode", "1", "--dock_pre", "1"])
    assert b.mode == 1 and b.dock_pre == 1


@pytest.mark.parametrize("mode,expected", [("0", 0), ("1", 1), ("2d", 0), ("2.5D", 1)])
def test_train_mode_accepts_names(mode, expected):
    assert T.parse_args(["--mode", mode]).mode == expected
    assert T.parse_args({"mode": mode}).mode == expected


def test_train_mode_rejects_bad_value(capsys):
    with pytest.raises(SystemExit):
        T.parse_args(["--mode", "3d"])
    assert "invalid mode value" in capsys.readouterr().err
    with pytest.raises(ValueError):
        T.parse_args({"mode": 2})


def test_train_dash_aliases_keep_dest():
    """Every underscore flag also takes the hyphenated spelling; the stored names (dest) do not change."""
    p = T.build_parser()
    under = [o for act in p._actions for o in act.option_strings if "_" in o]
    assert "--dock_pre" in under and "--save_every" in under
    for act in p._actions:
        for o in act.option_strings:
            if "_" in o:
                assert o.replace("_", "-") in act.option_strings and act.dest == o[2:]
    a = T.parse_args(["--dock-pre", "1", "--save-every", "7", "--fleet-mix", "1:1:1:1", "--shield_p0", "0.5"])
    assert (a.dock_pre, a.save_every, a.fleet_mix, a.shield_p0) == (1, 7, "1:1:1:1", 0.5)
    assert vars(a).keys() == vars(T.parse_args([])).keys()


def test_parse_args_unknown_key():
    with pytest.raises(KeyError, match="bogus"):
        T.parse_args({"bogus": 1})


def test_parse_args_bad_value():
    with pytest.raises(ValueError):
        T.parse_args({"envs": "many"})


def test_parse_fleet_mix():
    assert T.parse_fleet_mix("8:5:4:2,4:2:0:1") == [(8, 5, 4, 2), (4, 2, 0, 1)]


def test_ramp_and_learning_rate():
    assert T._ramp(0.3, 0.6) == pytest.approx(0.5) and T._ramp(0.9, 0.6) == 1.0
    a = T.parse_args({"lr": 1e-3})
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    T.set_learning_rate(opt, a, 0, 100)
    lr0 = opt.param_groups[0]["lr"]
    T.set_learning_rate(opt, a, 100, 100)
    assert lr0 == pytest.approx(1e-3) and opt.param_groups[0]["lr"] == pytest.approx(1e-4)


def test_compute_gae_simple():
    rew = torch.ones(3, 2)
    val = torch.zeros(3, 2)
    done = torch.zeros(3, 2)
    done[1, 1] = 1.0
    adv, ret = T.compute_gae(rew, val, done, torch.zeros(2), gamma=1.0, lam=1.0)
    assert adv.shape == (3, 2) and torch.equal(ret, adv)  # zero values: returns = advantages
    assert adv[:, 0].tolist() == [3.0, 2.0, 1.0]
    assert adv[0, 1] == 2.0 and adv[1, 1] == 1.0  # the episode end cuts the sum


# ---------------------------------------------------------------------- tiny runs
@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    """One tiny training run shared by the tests that only read its outputs."""
    run = tmp_path_factory.mktemp("train") / "run"
    old = os.environ.get("GIGALOG_LIB")
    try:
        assert train(tiny(run)) == str(run)
    finally:
        if old is None:
            os.environ.pop("GIGALOG_LIB", None)
        else:
            os.environ["GIGALOG_LIB"] = old
    return run


def test_train_run_folder(tiny_run):
    files = set(os.listdir(tiny_run))
    assert {"args.json", "log.csv", "model.pt", "model_0000M_u000005.pt", "libgigalog.so"} <= files
    assert "train_state.pt" not in files  # only with --resume
    args = json.loads((tiny_run / "args.json").read_text())
    assert args["envs"] == 1 and args["run"] == str(tiny_run) and args["steps"] == TINY_STEPS
    rows = _log_rows(tiny_run, skip=())
    assert len(rows) == 1
    assert int(rows[0]["step"]) == TINY_STEPS
    for k in ("loss_pi", "loss_v", "entropy", "orders_per_rh", "coll_per_rh", "reward_per_step", "sps"):
        assert k in rows[0], k


def test_train_checkpoint_format(tiny_run):
    ck = torch.load(tiny_run / "model.pt")
    assert set(ck) == {"model", "step", "args", "dock_u", "lagm"}
    assert ck["step"] == TINY_STEPS and ck["dock_u"] == 0.0 and ck["lagm"] == 1.0
    assert ck["args"] == json.loads((tiny_run / "args.json").read_text())
    pol = gigalog.load_policy(str(tiny_run / "model.pt"))
    assert pol.ped_obs is False and pol.args["amr"] == 2


def test_train_deterministic(tiny_run, tmp_path):
    """Same seed and thread count: bit-identical weights and log (the module docstring's promise)."""
    train(tiny(tmp_path / "again"))
    assert _same_state(_state(tiny_run / "model.pt"), _state(tmp_path / "again" / "model.pt"))
    assert _log_rows(tiny_run) == _log_rows(tmp_path / "again")


def test_train_init_zero_steps_copies_weights(tiny_run, tmp_path):
    run = tmp_path / "init"
    train(tiny(run, init=str(tiny_run / "model.pt"), steps=0))
    assert _same_state(_state(tiny_run / "model.pt"), _state(run / "model.pt"))
    assert torch.load(run / "model.pt")["step"] == 0
    assert (run / "log.csv").read_text() == ""


def test_train_resume_from_init_via_cli(tiny_run, tmp_path, capsys):
    run = tmp_path / "resume"
    argv = ["--run", str(run), "--init", str(tiny_run / "model.pt"), "--steps", str(TINY_STEPS), "--save_every", "5"]
    argv += [x for k, v in TINY.items() for x in (f"--{k}", str(v))]
    assert cli.main(["train", *argv, "--anchor", "0.1", "--seed", "2"]) == 0
    assert "done" in capsys.readouterr().out
    ck = torch.load(run / "model.pt")
    assert ck["args"]["init"] == str(tiny_run / "model.pt") and ck["step"] == TINY_STEPS
    assert not _same_state(ck["model"], _state(tiny_run / "model.pt"))  # it trained on


def test_train_options_smoke(tmp_path):
    """Every optional training feature switched on at once (fleet mix, curricula, people stream, aux loss)."""
    run = tmp_path / "opts"
    train(
        tiny(
            run,
            mode=1,
            fleet_mix="1:1:1:1,1:0:0:1",
            steps=5 * 16 * 3,
            assist_lift=1,
            shield=1,
            shield_p0=0.5,
            wshield1=0.1,
            dock_r0=1.0,
            dock_r1=0.4,
            dock_h0=3.2,
            dock_h1=0.3,
            dock_auto=0.001,
            dock_shape=0.1,
            dock_pre=1,
            dock_spawn=0.5,
            keep_static=1,
            aux=0.1,
            widle=0.01,
            vwarm=2,
            wpv=0.1,
            wpv_ramp=100,
            ped_obs=1,
            ped_gov=1,
            ped_gov_p0=0.5,
            pv_stop=0.1,
            mixed=0.3,
            fault_split=1,
            lag_target=0.5,
        )
    )
    ck = torch.load(run / "model.pt")
    assert ck["args"]["ped_obs"] == 1 and gigalog.load_policy(str(run / "model.pt")).ped_obs is True
    rows = _log_rows(run)
    assert rows and "dock_u" in rows[0] and "fork_ema" in rows[0]
    assert "lagm" in rows[0] and float(rows[0]["lagm"]) == ck["lagm"] >= 1.0


def test_safety_flags_and_aliases():
    """1605 flags: defaults keep the old behaviour; hyphenated spellings store the underscore names."""
    a = T.parse_args([])
    assert (a.fault_split, a.lag_target, a.lag_eta, a.lag_max) == (0, 0.0, 0.15, 6.0)
    a = T.parse_args(["--fault-split", "1", "--lag-target", "0.5", "--lag-eta", "0.2", "--lag_max", "4"])
    assert (a.fault_split, a.lag_target, a.lag_eta, a.lag_max) == (1, 0.5, 0.2, 4.0)


def test_update_lagrange():
    a = T.parse_args({"lag_target": 0.5, "lag_eta": 0.15, "lag_max": 6.0})
    assert T.update_lagrange(a, 0.5, 2.0) == pytest.approx(2.0)  # on target: unchanged
    assert T.update_lagrange(a, 1.5, 2.0) == pytest.approx(2.0 * math.exp(0.15 * 2.0))
    assert T.update_lagrange(a, 0.0, 1.05) == 1.0  # never below 1
    assert T.update_lagrange(a, 100.0, 5.0) == 6.0  # never above lag_max


class _RecEnv:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append((name, *a))


def test_apply_curriculum_multiplier():
    """--lag_target scales the collision weight and the shield cost; without it nothing new is called."""
    env = _RecEnv()
    a = T.parse_args({"coll0": 2.0, "coll1": 2.0, "shield": 1, "wshield": 0.1})
    assert T.apply_curriculum(env, a, 0, 100, 0.0) == 2.0
    assert "set_shield" not in [c[0] for c in env.calls]
    env = _RecEnv()
    a = T.parse_args({"coll0": 2.0, "coll1": 2.0, "shield": 1, "wshield": 0.1, "lag_target": 0.5})
    assert T.apply_curriculum(env, a, 0, 100, 0.0, lagm=3.0) == 6.0
    assert ("set_shield", True, pytest.approx(0.3)) in env.calls


def test_train_lagm_from_init(tiny_run, tmp_path):
    """--init with --lag_target continues the multiplier stored in the init checkpoint."""
    init = tmp_path / "init.pt"
    ck = torch.load(tiny_run / "model.pt")
    ck["lagm"] = 2.5
    torch.save(ck, init)
    run = tmp_path / "lag"
    train(tiny(run, init=str(init), steps=0, lag_target=0.5))
    assert torch.load(run / "model.pt")["lagm"] == 2.5
    train(tiny(run, init=str(init), steps=0))  # without --lag_target the multiplier stays 1
    assert torch.load(run / "model.pt")["lagm"] == 1.0


def test_periodic_checkpoint_names():
    # saves >= 1M robot-steps apart keep the historical names, which are then unique
    assert T.periodic_checkpoint_name(4_000_000, 50, 4_000_000) == "model_0004M.pt"
    assert T.periodic_checkpoint_name(1_000_000, 1, 1_000_000) == "model_0001M.pt"
    # closer saves would overwrite each other: the update count makes them unique
    names = {T.periodic_checkpoint_name(48 * u, u, 48) for u in range(1, 30)}
    assert len(names) == 29 and "model_0000M_u000003.pt" in names


def test_csv_log_header_check(tmp_path):
    path = str(tmp_path / "log.csv")
    with T.CsvLog(path) as log:
        log.write({"step": 1, "a": 2})
    with T.CsvLog(path) as log:  # same columns: appended
        log.write({"step": 2, "a": 3})
    assert (tmp_path / "log.csv").read_text().splitlines() == ["step,a", "1,2", "2,3"]
    with pytest.warns(RuntimeWarning, match="moved it to"), T.CsvLog(path) as log:
        log.write({"step": 3, "b": 4})
    assert (tmp_path / "log.1.csv").read_text().splitlines() == ["step,a", "1,2", "2,3"]
    assert (tmp_path / "log.csv").read_text().splitlines() == ["step,b", "3,4"]
    with pytest.warns(RuntimeWarning, match="log.2.csv"), T.CsvLog(path) as log:
        log.write({"x": 0})
    with T.CsvLog(str(tmp_path / "empty.csv")):
        pass
    assert (tmp_path / "empty.csv").read_text() == ""


def test_train_closes_env_on_error(tmp_path, monkeypatch):
    closed = []
    make = T.make_training_env

    def make_and_spy(a):
        env = make(a)
        orig = env.close

        def close():
            # count only the first close: __del__ calls close() again whenever the env is collected,
            # and when that happens differs between Python versions
            if not getattr(env, "_spy_closed", False):
                env._spy_closed = True
                closed.append(1)
            orig()

        env.close = close
        return env

    def boom(a, env):
        raise RuntimeError("boom")

    monkeypatch.setattr(T, "make_training_env", make_and_spy)
    monkeypatch.setattr(T, "_train_loop", boom)
    with pytest.raises(RuntimeError, match="boom"):
        train(tiny(tmp_path / "err"))
    assert closed == [1]
    monkeypatch.setattr(T, "_train_loop", lambda a, env: None)
    train(tiny(tmp_path / "ok"))
    assert closed == [1, 1]


def test_train_resume_continues(tmp_path, capsys):
    run = tmp_path / "res"
    train(tiny(run, resume=1))
    assert (run / "train_state.pt").exists()
    first = _state(run / "model.pt")
    train(tiny(run, resume=1, steps=2 * TINY_STEPS))
    assert "resuming" in capsys.readouterr().out
    ck = torch.load(run / "model.pt")
    assert ck["step"] == 2 * TINY_STEPS and ck["args"]["resume"] == 1
    assert not _same_state(ck["model"], first)
    assert [int(r["step"]) for r in _log_rows(run)] == [TINY_STEPS, 2 * TINY_STEPS]  # one log, steps continue
    assert (run / "model_0000M_u000010.pt").exists()  # update count continued too
    train(tiny(run, resume=1, steps=2 * TINY_STEPS))  # budget already reached: nothing more to do
    assert torch.load(run / "model.pt")["step"] == 2 * TINY_STEPS


def test_train_resume_without_state_file(tiny_run, tmp_path):
    """Resuming a run that was not started with --resume: weights and steps continue, fresh optimiser."""
    run = tmp_path / "old"
    shutil.copytree(tiny_run, run)
    with pytest.warns(RuntimeWarning, match="fresh optimiser"):
        train(tiny(run, resume=1, steps=2 * TINY_STEPS))
    assert torch.load(run / "model.pt")["step"] == 2 * TINY_STEPS
    assert (run / "model_0000M_u000010.pt").exists()


def test_train_resume_empty_folder_starts_from_scratch(tiny_run, tmp_path):
    """--resume on a new run folder is a normal run (same weights as without it)."""
    run = tmp_path / "fresh"
    train(tiny(run, resume=1))
    assert _same_state(_state(run / "model.pt"), _state(tiny_run / "model.pt"))


# ---------------------------------------------------------------------- plots of the log
def test_plots_from_log(tiny_run, tmp_path, capsys):
    rows = plots.load([str(tiny_run), str(tiny_run)])
    assert len(rows) == 2 and rows[1]["step"] == 2 * rows[0]["step"]  # second run continues the first
    bl = tmp_path / "bl.json"
    m = dict(orders_per_rh=5.0, coll_per_rh=0.5, ped_viol_per_rh=1.0, coll_rack_per_rh=0.1, coll_overhead_per_rh=0.0)
    bl.write_text(json.dumps({"results": {"hall/fleet": {"metrics": m}, "hall/dwb": {"metrics": {}}}}))
    out = tmp_path / "curves.png"
    plots.main(["--runs", f"{tiny_run},{tiny_run}", "--out", str(out), "--title", "t", "--baseline", str(bl)])
    assert out.stat().st_size > 1000


def test_plots_smooth():
    assert plots.smooth([1.0, 2.0], k=9).tolist() == [1.0, 2.0]
    y = plots.smooth([0.0] * 5 + [9.0] * 5, k=3)
    assert len(y) == 10 and y[0] == 0.0 and y[-1] == 9.0 and y[5] == pytest.approx(6.0)
