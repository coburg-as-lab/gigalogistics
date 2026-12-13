"""The `gigalog` command line (gigalog/cli.py) and the eval / replay commands, run in-process through
cli.main(argv) (so they count towards coverage) and, for the module entry points, as subprocesses."""

import json
import os
import subprocess
import sys

import pytest
from conftest import ROOT, ckpt_path

import gigalog
import gigalog.eval as geval
from gigalog import cli
from gigalog.env import LIB


def _run_module(*args, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("GIGALOG_") or k == "GIGALOG_CKPT_DIR"}
    e.update(env or {}, PYTHONPATH=ROOT)
    return subprocess.run(
        [sys.executable, "-m", *args], cwd=ROOT, env=e, capture_output=True, text=True, timeout=120, check=False
    )


# ---------------------------------------------------------------------- dispatcher
def test_main_no_args_prints_help(capsys):
    assert cli.main([]) == 2
    out = capsys.readouterr().out
    for cmd in cli.COMMANDS:
        assert cmd in out


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_main_help(capsys, flag):
    assert cli.main([flag]) == 0
    assert "gigalog <command> --help" in capsys.readouterr().out


def test_main_unknown_command(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["frobnicate"])
    assert e.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", list(cli.COMMANDS))
def test_subcommand_help(capsys, cmd):
    with pytest.raises(SystemExit) as e:
        cli.main([cmd, "--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert f"usage: gigalog {cmd}" in out


def test_build_command(capsys):
    assert cli.main(["build"]) == 0  # up to date: no compiler run
    assert capsys.readouterr().out.strip() == LIB


def test_python_m_gigalog_no_args():
    r = _run_module("gigalog")
    assert r.returncode == 2 and "commands:" in r.stdout


@pytest.mark.parametrize("module", ["gigalog.eval", "gigalog.replay", "gigalog.train", "gigalog.tune"])
def test_legacy_module_entry_points(module):
    r = _run_module(module, "--help")
    assert r.returncode == 0, r.stderr
    assert "usage:" in r.stdout


# ---------------------------------------------------------------------- eval
def test_eval_end_to_end(tmp_path, capsys):
    out = tmp_path / "e" / "eval.json"
    args = ["--maps", "1", "--families", "hall", "--ctrls", "safety,dwb", "--threads", "1", "--out", str(out)]
    assert cli.main(["eval", *args, "--n-amr", "3", "--n-fork", "2"]) == 0
    res = json.loads(out.read_text())
    assert res["mode"] == 0 and res["ckpt"] is None and res["maps"] == 1
    assert list(res["results"]) == ["hall/safety", "hall/dwb"]
    ref = gigalog.run_baselines(
        gigalog.SimConfig(families="hall", threads=1, n_amr=3, n_fork=2), controllers=("safety", "dwb"), maps=1
    )
    assert res["results"] == json.loads(json.dumps(ref["results"]))
    assert capsys.readouterr().out.count("orders/rh") == 2


@pytest.fixture
def eval_spy(monkeypatch):
    """Replace gigalog.api.evaluate and capture the config the eval command builds."""
    import torch

    seen = {}
    threads = torch.get_num_threads()  # eval's main() sets the torch thread count (default 4)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: seen.update(torch_threads=n))

    def fake(policy, cfg, **kw):
        seen.update(policy=policy, cfg=cfg, **kw)
        return {"fake": True}

    monkeypatch.setattr(gigalog.api, "evaluate", fake)
    yield seen
    assert torch.get_num_threads() == threads


def test_eval_flags_reach_config(eval_spy, tmp_path):
    geval.main(
        [
            "--mode",
            "2.5d",
            "--maps",
            "3",
            "--episodes",
            "2",
            "--families",
            "yard,site",
            "--ctrls",
            "fleet,policy+dwb",
            "--seed",
            "4",
            "--threads",
            "1",
            "--static-only",
            "--assist",
            "--dock",
            "0.35,0.15",
            "--dock-pre",
            "--dispatch",
            "1",
            "--out",
            str(tmp_path / "x.json"),
        ]
    )
    cfg = eval_spy["cfg"]
    assert (cfg.mode, cfg.threads, cfg.static_only, cfg.assist_lift) == ("2.5d", 1, True, True)
    assert cfg.dock == (0.35, 0.15) and cfg.dock_pre and cfg.dispatch == 1
    assert eval_spy["maps"] == 3 and eval_spy["episodes"] == 2 and eval_spy["seed"] == 4
    assert eval_spy["families"] == ["yard", "site"] and eval_spy["controllers"] == ["fleet", "policy+dwb"]
    assert eval_spy["policy"] is None and eval_spy["ckpt"] is None
    assert json.loads((tmp_path / "x.json").read_text()) == {"fake": True}


def test_eval_default_mode_is_2d(eval_spy, tmp_path):
    geval.main(["--out", str(tmp_path / "x.json")])
    assert eval_spy["cfg"].mode == "2d" and eval_spy["cfg"].threads == 4 and eval_spy["torch_threads"] == 4


def test_eval_legacy_env_vars_and_precedence(eval_spy, monkeypatch, tmp_path):
    """GIGALOG_* variables are defaults; a flag overrides them. All are read at call time."""
    monkeypatch.setenv("GIGALOG_DOCK", "0.4,0.2")
    monkeypatch.setenv("GIGALOG_DISPATCH", "2")
    monkeypatch.setenv("GIGALOG_ASSIST", "1")
    monkeypatch.setenv("GIGALOG_SHIELD", "1")
    monkeypatch.setenv("GIGALOG_GREEDY", "1")
    out = str(tmp_path / "x.json")
    geval.main(["--dispatch", "1", "--out", out])
    cfg = eval_spy["cfg"]
    assert cfg.dock == (0.4, 0.2) and cfg.assist_lift and cfg.shield and cfg.greedy
    assert cfg.dispatch == 1  # the flag wins
    geval.main(["--no-shield", "--no-greedy", "--no-assist", "--out", out])
    cfg = eval_spy["cfg"]
    assert not cfg.shield and not cfg.greedy and not cfg.assist_lift


def test_eval_shield_and_greedy_vars_read_at_call_time(eval_spy, monkeypatch, tmp_path):
    """GIGALOG_SHIELD / GIGALOG_GREEDY were frozen at import; now they are read like every other variable."""
    geval.main(["--out", str(tmp_path / "x.json")])
    assert not eval_spy["cfg"].shield and not eval_spy["cfg"].greedy
    assert geval.SHIELD is False and geval.GREEDY is False  # old module names still work
    monkeypatch.setenv("GIGALOG_SHIELD", "1")
    monkeypatch.setenv("GIGALOG_GREEDY", "1")
    geval.main(["--out", str(tmp_path / "x.json")])
    assert eval_spy["cfg"].shield and eval_spy["cfg"].greedy
    assert geval.SHIELD is True and geval.GREEDY is True
    with pytest.raises(AttributeError):
        geval.NOT_A_NAME  # noqa: B018


def test_eval_legacy_env_var_subprocess(tmp_path):
    out = tmp_path / "e.json"
    args = ["--maps", "1", "--families", "hall", "--ctrls", "safety", "--threads", "1", "--out", str(out)]
    r = _run_module("gigalog", "eval", *args, "--n-amr", "2", "--n-fork", "1", env={"GIGALOG_SHIELD": "1"})
    assert r.returncode == 0, r.stderr
    shielded = json.loads(out.read_text())["results"]["hall/safety"]["stats"]
    ref = gigalog.run_baselines(
        gigalog.SimConfig(families="hall", threads=1, n_amr=2, n_fork=1, shield=True), controllers=("safety",), maps=1
    )
    assert shielded == ref["results"]["hall/safety"]["stats"]


@pytest.mark.needs_ckpt
@pytest.mark.slow
def test_eval_with_checkpoint(tmp_path):
    out = tmp_path / "e.json"
    args = ["--ckpt", ckpt_path(0), "--maps", "1", "--families", "hall", "--ctrls", "policy", "--seed", "1"]
    cli.main(["eval", *args, "--threads", "1", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["ckpt"] == ckpt_path(0)
    pol = gigalog.load_policy(ckpt_path(0))
    ref = gigalog.evaluate(pol, gigalog.SimConfig(families="hall", threads=1), maps=1, seed=1)
    assert res["results"] == json.loads(json.dumps(ref["results"]))


# ---------------------------------------------------------------------- replay
def test_replay_end_to_end(tmp_path, capsys):
    out = tmp_path / "r" / "rep.json"
    argv = ["--family", "yard", "--seed", "900011", "--ctrl", "dwb", "--steps", "15", "--title", "t", "--label", "l"]
    assert cli.main(["replay", *argv, "--n-amr", "2", "--n-fork", "1", "--n-ped", "1", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["meta"]["family"] == "yard" and rep["meta"]["seed"] == 900011
    assert rep["meta"]["title"] == "t" and rep["meta"]["policy"] == "l"
    assert len(rep["frames"]) == 15 and len(rep["agents"]) == 4
    assert "wrote" in capsys.readouterr().out


@pytest.fixture
def replay_spy(monkeypatch):
    seen = {}

    def fake(policy, cfg, **kw):
        seen.update(policy=policy, cfg=cfg, **kw)
        return {}

    monkeypatch.setattr(gigalog.api, "record_replay", fake)
    return seen


def test_replay_default_controller_is_fleet(replay_spy, tmp_path):
    cli.main(["replay", "--out", str(tmp_path / "r.json")])
    assert replay_spy["policy"] is None and replay_spy["cfg"].controller == "fleet"
    assert replay_spy["family"] == "hall" and replay_spy["seed"] == 900007 and replay_spy["steps"] == 1200


def test_replay_policy_needs_ckpt(tmp_path):
    with pytest.raises(SystemExit, match="needs --ckpt"):
        cli.main(["replay", "--ctrl", "policy", "--out", str(tmp_path / "r.json")])


def test_replay_bad_family(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["replay", "--family", "moon", "--out", str(tmp_path / "r.json")])


def test_replay_legacy_env_and_flags(replay_spy, monkeypatch, tmp_path):
    monkeypatch.setenv("GIGALOG_ASSIST", "1")
    monkeypatch.setenv("GIGALOG_SHIELD", "1")
    cli.main(["replay", "--mode", "2.5d", "--no-shield", "--torch-seed", "3", "--out", str(tmp_path / "r.json")])
    cfg = replay_spy["cfg"]
    assert cfg.mode == "2.5d" and cfg.assist_lift and not cfg.shield and replay_spy["torch_seed"] == 3


@pytest.mark.needs_ckpt
def test_replay_ckpt_with_baseline_ctrl_does_not_load(replay_spy, tmp_path, monkeypatch):
    monkeypatch.setattr(gigalog.api, "load_policy", lambda *a, **k: pytest.fail("policy loaded"))
    cli.main(["replay", "--ckpt", ckpt_path(0), "--ctrl", "safety", "--out", str(tmp_path / "r.json")])
    assert replay_spy["policy"] is None and replay_spy["cfg"].controller == "safety"


@pytest.mark.needs_ckpt
def test_replay_with_checkpoint(tmp_path):
    out = tmp_path / "r.json"
    cli.main(["replay", "--ckpt", ckpt_path(0), "--steps", "10", "--torch-seed", "0", "--out", str(out)])
    rep = json.loads(out.read_text())
    assert rep["meta"]["policy"] == "policy" and len(rep["frames"]) == 10
