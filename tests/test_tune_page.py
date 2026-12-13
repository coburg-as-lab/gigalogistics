"""Baseline auto-tuning (gigalog/tune.py) on one map per candidate, and the results page (gigalog/page.py).

Tuning sets baseline parameters process-wide in the C core; ``clean_blparams`` restores the defaults.
"""

import json

import pytest

from gigalog import cli, page, tune
from gigalog.env import EP_STEPS, metrics

TINY = ["--ctrl", "safety", "--mode", "0", "--families", "hall", "--maps", "1", "--val_maps", "1"]
TINY += ["--pop", "2", "--elite", "1", "--gens", "1", "--topk", "2", "--seed", "0"]


def test_objective():
    m = {"orders_per_rh": 20.0, "coll_per_rh": 0.5, "coll_ped_per_rh": 0.1, "ped_viol_per_rh": 2.0}
    assert tune.objective(m) == pytest.approx(20 - 5 - 1 - 4)


def test_run_ctrl_defaults_match_explicit(clean_blparams):
    a = tune.run_ctrl("safety", 0, None, ["hall"], 1, tune.TRAIN_SEED0)
    b = tune.run_ctrl("safety", 0, {}, ["hall"], 1, tune.TRAIN_SEED0)
    assert a == b and a["robsteps"] == EP_STEPS * 13 and a["episodes"] == 1


def test_run_ctrl_params_matter(clean_blparams):
    a = tune.run_ctrl("dwb", 0, None, ["hall"], 1, tune.TRAIN_SEED0, dispatch=1, assist=False)
    b = tune.run_ctrl("dwb", 0, {"vscale": 0.6, "dwb_stop": 1.5}, ["hall"], 1, tune.TRAIN_SEED0, dispatch=1)
    assert a != b


@pytest.mark.slow
def test_tune_tiny_run_and_resume(tmp_path, capsys, clean_blparams):
    out = tmp_path / "t" / "log.json"
    assert cli.main(["tune", *TINY, "--out", str(out)]) == 0
    log = json.loads(out.read_text())
    assert log["ctrl"] == "safety" and log["mode"] == 0 and log["names"] == tune.B.USED["safety"]
    assert [e["tag"] for e in log["evals"]] == ["default", "g0.0", "g0.1"]
    assert 2 <= len(log["validation"]) <= 3 and log["validation"][0]["is_default"]
    assert set(log["best"]) == set(log["names"])
    for n, v in log["best"].items():
        lo, hi = tune.B.BOUNDS[n]
        assert lo - 1e-9 <= v <= hi + 1e-9
    best_val = max(v["val_J"] for v in log["validation"])
    assert log["best_is_default"] == (log["validation"][0]["val_J"] == best_val)
    assert "best" in capsys.readouterr().out

    # a rerun with the same seed resumes from the log and re-scores nothing on the training maps
    tune.main([*TINY, "--out", str(out)])
    assert "resuming with 3 cached evaluations" in capsys.readouterr().out
    assert json.loads(out.read_text())["evals"] == log["evals"]

    # round 2 starts from the validated best of round 1
    out2 = tmp_path / "t2.json"
    tune.main([*TINY[:-6], "--gens", "0", "--topk", "1", "--init", str(out), "--out", str(out2)])
    log2 = json.loads(out2.read_text())
    assert [e["tag"] for e in log2["evals"]] == ["init"]
    assert log2["evals"][0]["params"] == pytest.approx(log["best"])


def test_tune_unreadable_log_starts_over(tmp_path, capsys, clean_blparams):
    out = tmp_path / "log.json"
    out.write_text("{not json")
    tune.main([*TINY[:-6], "--gens", "0", "--topk", "1", "--out", str(out)])
    assert "resuming" not in capsys.readouterr().out
    assert [e["tag"] for e in json.loads(out.read_text())["evals"]] == ["default"]


def test_tune_requires_ctrl_and_out():
    with pytest.raises(SystemExit):
        tune.main(["--out", "x.json"])
    with pytest.raises(SystemExit):
        tune.main(["--ctrl", "dwb"])


# ---------------------------------------------------------------------- results page
def _res(orders):
    st = dict.fromkeys(["robsteps", "orders", "coll", "coll_static", "coll_agent", "coll_ped", "coll_ovh"], 0.0)
    st.update(coll_rack=0.0, pedviol=0.0, stuck=0.0, highload=0.0, mindped_sum=0.0, mindped_n=0.0)
    st.update(robsteps=18000.0, orders=orders)
    return {"stats": st, "metrics": metrics(st)}


def test_page_table():
    res = {"hall/policy": _res(30.0), "hall/fleet": _res(20.0), "yard/dwb": _res(5.0)}
    html_2d = page.table(res)
    assert html_2d.count("<tr><td") == 3
    assert "<b>30.0</b>" in html_2d and "<b>5.0</b>" in html_2d and "<b>20.0</b>" not in html_2d
    assert "Hall · PPO self-play" in html_2d and "class='fam'" in html_2d
    assert "Rack + overhead" not in html_2d and "Rack + overhead" in page.table(res, height=True)
    assert page.table({}).count("<tr>") == 1  # header only


def test_page_main(tmp_path, capsys):
    tpl = tmp_path / "tpl.html"
    tpl.write_text("<h1>{{TITLE}}</h1>{{LEDE}}{{TABLE_P1}}{{TABLE_P3}}")
    (tmp_path / "numbers.json").write_text(json.dumps({"TITLE": "a < b", "LEDE": "<p>raw</p>"}))
    page.main(["--site", str(tmp_path), "--template", str(tpl)])
    out = (tmp_path / "index.html").read_text()
    assert "<h1>a &lt; b</h1>" in out and "<p>raw</p>" in out and out.count("<table") == 2
    assert "wrote" in capsys.readouterr().out
