"""Custom YAML layouts (gigalog/layout.py, csrc/core/layout.h): parsing and validation errors, the
procedural -> YAML -> map round trip, the shipped examples in both modes, spawning from spawn zones /
points, people goals, round-robin layout lists, SimConfig fleet resolution, the CLI and a tiny training run."""

import json
import os

import numpy as np
import pytest
import yaml

import gigalog
from gigalog import SimConfig, cli, make_env
from gigalog.env import ACT_NVEC, LIB, GigaLogEnv, ptr
from gigalog.layout import (
    LayoutError,
    build_report,
    decode_buffer,
    export_procedural,
    load_layout,
    parse_layout,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUTS = os.path.join(ROOT, "layouts")
EXAMPLES = ["minimal", "demo_hall", "demo_yard", "demo_site"]


def example(name):
    return os.path.join(LAYOUTS, name + ".yaml")


def small_doc(**extra):
    """A valid 20 x 14 m hall as a dict (one rack, four floor stations)."""
    d = {
        "family": "hall",
        "size": [20, 14],
        "fleet": {"amr": 1, "forklift": 1, "person": 1},
        "zones": [{"type": "indoor", "rect": [0, 0, 20, 14]}, {"type": "walkway", "rect": [0.3, 0.3, 1.5, 13.7]}],
        "walls": [{"from": [0, 0], "to": [20, 0]}, {"from": [0, 13.7], "to": [20, 13.7]}],
        "racks": [{"rect": [4, 5, 16, 7.4], "levels": [0, 1.5], "faces": ["top", "bottom"]}],
        "stations": [{"at": [x, 12.7], "heading": "down"} for x in (5, 9, 13, 17)],
    }
    d.update(extra)
    return d


# ---------------------------------------------------------------------- parsing and validation
def test_small_doc_parses():
    lay = parse_layout(small_doc(), "t.yaml", "t")
    c = lay.counts()
    assert lay.name == "t" and lay.family == "hall" and lay.fleet == {"amr": 1, "forklift": 1, "person": 1}
    assert c["zones"] == 2 and c["racks"] == 1 and c["stations"] == 4 + 2 * 4  # 4 bays x 2 faces
    assert c["rects"] == 2 + 1  # two walls + the rack box
    d = lay.decode()
    assert d["racks"][0][4:6] == [0, 2] and d["rects"][2][6] == pytest.approx(1.5 + 1.4)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"racks": [{"rect": [4, 5, 16, 7.4], "leves": [0, 1.5]}]}, "unknown key 'leves' (did you mean 'levels'?)"),
        ({"family": "warehouse"}, "unknown value 'warehouse'"),
        ({"size": [120, 14]}, "above the maximum 96"),
        ({"zones": [{"type": "indoor", "rect": [0, 0, 25, 14]}]}, "lies outside the map"),
        ({"zones": [{"type": "indoor", "rect": [5, 0, 2, 14]}]}, "empty rectangle"),
        ({"racks": [{"rect": [4, 5, 16, 6.2], "levels": [0, 1.5], "faces": ["top", "bottom"]}]}, "single-deep"),
        ({"racks": [{"rect": [4, 5, 16, 7.4], "levels": [1.5, 0]}]}, "must increase"),
        ({"racks": [{"rect": [4, 5, 16, 7.4], "levels": [0, 1, 2, 3, 4, 5, 6]}]}, "1..6 level heights"),
        (
            {"racks": [{"rect": [4, 5, 16, 7.4], "levels": [0]}, {"rect": [10, 6, 18, 9], "levels": [0]}]},
            "overlaps racks[0]",
        ),
        ({"stations": [{"at": [8, 6], "heading": "up"}, {"at": [5, 12.7], "heading": "down"}]}, "lies inside racks[0]"),
        ({"stations": [{"at": [5, 12.7], "heading": "sideways"}]}, "unknown value 'sideways'"),
        ({"stations": [{"at": [5, 12.7], "heading": "down"}]}, "AMRs serve floor stations only and need at least 2"),
        ({"fleet": {"amr": 40, "forklift": 30}}, "at most 64 agents"),
        ({"fleet": {"robots": 3}}, "unknown key 'robots'"),
        ({"obstacles": [{"rect": [2, 2, 3, 3], "height": 1}] * 161}, "too many boxes"),
        ({"overhead": [{"rect": [2, 2, 3, 3], "bottom": 3, "top": 2}]}, "must be above bottom"),
        ({"walls": [{"from": [0, 0], "to": [5, 5]}]}, "runs along x"),
        ({"walls": [{"from": [0, 0], "to": [20, 0], "gates": [{"at": 19, "width": 4}]}]}, "does not fit on the wall"),
        ({"spawn_zones": [{"rect": [1, 1, 3, 3], "types": ["robot"]}]}, "unknown value 'robot'"),
        ({"racks": [], "stations": []}, "no stations"),
        ({"bogus": 1}, "unknown key 'bogus'"),
    ],
)
def test_validation_errors(change, message):
    with pytest.raises(LayoutError) as ei:
        parse_layout(small_doc(**change), "t.yaml")
    assert message in str(ei.value) and str(ei.value).startswith("t.yaml: ")


def test_file_errors(tmp_path):
    with pytest.raises(LayoutError, match="not found"):
        load_layout(tmp_path / "missing.yaml")
    p = tmp_path / "bad.yaml"
    p.write_text("family: hall\nsize: [10, 10\n")
    with pytest.raises(LayoutError, match="not valid YAML"):
        load_layout(p)
    p.write_text("")
    with pytest.raises(LayoutError, match="empty"):
        load_layout(p)


def test_storage_and_wall_elements():
    doc = small_doc(
        racks=[],
        walls=[{"from": [0, 0], "to": [20, 0], "gates": [{"at": 10, "width": 4, "lintel": 3.5}]}],
        trailers=[{"door": [3, 9], "face": "bottom", "length": 6, "bed": 1.1}],
        block_stacks=[{"at": [8, 3], "size": [2.6, 2.4], "layers": 3, "face": "bottom"}],
        overhead=[{"kind": "mezzanine", "rect": [12, 2, 18, 6], "bottom": 2.7}],
    )
    d = parse_layout(doc).decode()
    walls = [r for r in d["rects"] if r[4] == 1]
    assert [r[:4] for r in walls] == [[0, 0, 8, pytest.approx(0.3)], [12, 0, 20, pytest.approx(0.3)]]
    lintel = next(r for r in d["rects"] if r[4] == 6)
    assert lintel[:4] == [8, 0, 12, pytest.approx(0.3)] and lintel[5:] == [3.5, 8]
    trailer, block = d["racks"]
    assert trailer[:6] == [pytest.approx(1.75), 3, pytest.approx(4.25), 9, 2, 1] and trailer[6] == pytest.approx(1.1)
    assert block[4:9] == [3, 3, 0, 1.25, 2.5]
    st_trailer, st_block = d["stations"][4:6]  # after the 4 floor stations: sections are built in document order
    assert st_trailer[:4] == [3, pytest.approx(8.35), 2, pytest.approx(1.1)] and st_trailer[5] == 0
    assert st_block[2:4] == [3, 2.5] and st_block[5] == 1
    mezz = next(r for r in d["rects"] if r[4] == 7)
    assert mezz[5:] == [pytest.approx(2.7), pytest.approx(3.1)]


def test_c_rejects_invalid_buffers(lib):
    env = GigaLogEnv(n_envs=1, n_amr=1, n_fork=1, n_ped=0)
    try:
        good = parse_layout(small_doc()).buffer.copy()
        assert lib.sim_set_layout(env.handle, 0, ptr(good), len(good)) == 0
        assert lib.sim_set_layout(env.handle, 0, ptr(good), len(good) - 1) == -4
        bad = good.copy()
        bad[0] = 7
        assert lib.sim_set_layout(env.handle, 0, ptr(bad), len(bad)) == -1
        bad = good.copy()
        bad[5] = 999  # nrects above MAX_RECTS
        assert lib.sim_set_layout(env.handle, 0, ptr(bad), len(bad)) == -3
        assert lib.sim_set_layout(env.handle, 3, ptr(good), len(good)) == -8
        assert lib.sim_set_layout(env.handle, -1, None, 0) == 0  # clear
    finally:
        env.close()


# ---------------------------------------------------------------------- round trip
def _canonical(buf):
    d = decode_buffer(buf)
    d["rects"] = sorted(d["rects"])  # boxes are rasterised with max / min: their order has no effect
    return d


@pytest.mark.parametrize("family", ["hall", "yard", "site"])
def test_export_roundtrip_same_map(family, tmp_path):
    seed = 900000
    p = tmp_path / f"{family}.yaml"
    p.write_text(export_procedural(family, seed))
    lay = load_layout(p)
    assert lay.family == family and lay.name == f"{family}_{seed}"
    env = GigaLogEnv(n_envs=2, families=(family,), seed=1, n_amr=8, n_fork=5, n_ped=4)
    try:
        env.reset_env(0, seed, family)
        env.set_layout(lay, 1)
        env.reset_env(1, 12345, family)
        a, b = env.map_layout(0), env.map_layout(1)
        da, db = _canonical(a), _canonical(b)
        for k in ("family", "width", "height", "zones", "racks", "stations"):
            assert da[k] == db[k], k  # bit-identical float32 values, same order
        assert da["rects"] == db["rects"]
        ma, mb = env.map_dict(0), env.map_dict(1)
        ma["rects"].sort()
        mb["rects"].sort()
        assert ma == mb
        assert env.station_lists(0) == env.station_lists(1)
    finally:
        env.close()


def test_export_cli_and_loaded_map_is_reproducible(tmp_path):
    out = tmp_path / "x.yaml"
    assert cli.main(["layout", "export", "--family", "yard", "--seed", "900001", "--amr", "3", "-o", str(out)]) == 0
    doc = yaml.safe_load(out.read_text())
    assert doc["fleet"] == {"amr": 3, "forklift": 5, "person": 4} and doc["family"] == "yard"
    lay = load_layout(out)
    # a layout draws no random numbers for the map: every reset gives the same map
    env = GigaLogEnv(n_envs=1, n_amr=3, n_fork=5, n_ped=4)
    try:
        env.set_layout(lay)
        env.reset_env(0, 1, "hall")
        m1 = env.map_layout(0)
        env.reset_env(0, 2, "hall")
        assert np.array_equal(m1, env.map_layout(0))
        assert env.map_dict(0)["family"] == "yard"
    finally:
        env.close()


# ---------------------------------------------------------------------- shipped examples
@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_build_with_every_station_usable(name):
    lay = load_layout(example(name))
    assert not lay.warnings
    for mode, rep in build_report(lay).items():
        assert rep["dropped"] == [], (mode, rep)
        assert rep["amr"] >= 2 and rep["forklift"] >= 2


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["2d", "2.5d"])
@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_run_baselines_and_random_policy(name, mode):
    for ctrl in ("fleet", "dwb", "policy"):
        env = make_env(SimConfig(mode=mode, layout=example(name), n_envs=2, threads=1, controller=ctrl))
        try:
            env.reset(seed=3)
            rng = np.random.default_rng(0)
            for _ in range(200):
                act = None
                if ctrl == "policy":
                    act = np.stack([rng.integers(0, n, env.num_agents) for n in ACT_NVEC], 1)
                env.step(act)
            st = env.stats()
            assert st["robsteps"] == 200 * env.num_agents
            if ctrl != "policy":
                assert st["picks"] > 0  # baselines get work done on the layout
        finally:
            env.close()


# ---------------------------------------------------------------------- spawning and people
def _positions(env, i=0):
    return env.raw.frame(i)[:, :2].copy()


def test_spawn_zones_and_variety():
    cfg = SimConfig(layout=example("minimal"), n_envs=1, threads=1, controller="fleet")
    env = make_env(cfg)
    try:
        seen = []
        for seed in range(6):
            env.reset(seed=seed)
            pos = _positions(env)
            robots, person = pos[:4], pos[4]
            assert ((robots[:, 0] >= 3) & (robots[:, 0] <= 27) & (robots[:, 1] >= 2) & (robots[:, 1] <= 6)).all()
            assert 0.3 <= person[0] <= 1.5  # people spawn on the walkway
            seen.append(pos.round(2).tobytes())
        assert len(set(seen)) == 6  # a fixed layout still gives different episodes
        env.reset(seed=0)
        a = _positions(env)
        env.reset(seed=0)
        assert np.array_equal(a, _positions(env))  # and the same seed gives the same episode
    finally:
        env.close()


def test_spawn_points_and_person_goals():
    doc = small_doc(
        fleet={"amr": 1, "forklift": 2, "person": 2},
        spawn_points=[
            {"at": [3, 3], "heading": "right", "types": ["forklift"]},
            {"at": [17, 3], "heading": "left", "types": ["forklift"]},
        ],
        spawn_zones=[{"rect": [2, 9, 18, 11], "types": ["amr", "person"]}],
        person_goals=[{"rect": [2, 9, 18, 11]}],
    )
    lay = parse_layout(doc)
    env = GigaLogEnv(n_envs=1, n_amr=1, n_fork=2, n_ped=2, ctrl="fleet")
    try:
        env.set_layout(lay)
        points = set()
        for seed in range(8):
            env.reset_env(0, seed, "hall")
            fr = env.frame(0)
            forks = {(round(float(x), 2), round(float(y), 2), round(float(h), 2)) for x, y, h in fr[1:3, :3]}
            assert forks == {(3.0, 3.0, 0.0), (17.0, 3.0, 3.14)}
            points.add(tuple(fr[1, :2].round(2)))
            for row in (fr[0], fr[3], fr[4]):  # AMR and people in their zone
                assert 2 <= row[0] <= 18 and 9 <= row[1] <= 11
            for row in fr[3:5]:  # people walk toward goals in the goal zone
                assert 2 <= row[6] <= 18 and 9 <= row[7] <= 11
        assert len(points) == 2  # which forklift takes which point varies
        for _ in range(300):
            env.step()
        for row in env.frame(0)[3:5]:
            assert 2 <= row[6] <= 18 and 9 <= row[7] <= 11
    finally:
        env.close()


# ---------------------------------------------------------------------- lists, config, eval, train
def test_round_robin_mixed_list():
    cfg = SimConfig(layout=[example("demo_hall"), "procedural:site"], n_envs=4, threads=1, controller="fleet")
    assert cfg.layout == (example("demo_hall"), "procedural:site")
    assert (cfg.n_amr, cfg.n_fork, cfg.n_ped) == (6, 4, 3)  # from the layout's fleet
    env = make_env(cfg)
    try:
        env.reset()
        fams = [env.raw.map_dict(i)["family"] for i in range(4)]
        assert fams == ["hall", "site", "hall", "site"]
        assert env.raw.map_dict(0)["width"] == 46 and env.raw.map_dict(2)["width"] == 46
        assert env.raw.map_dict(1)["width"] != env.raw.map_dict(3)["width"]  # procedural sites differ
        env.reset(seed=900000)
        for _ in range(10):
            env.step()
        assert env.raw.env_t(0) == 10
    finally:
        env.close()


def test_config_fleet_resolution():
    path = example("minimal")
    cfg = SimConfig(layout=path)
    assert (cfg.n_amr, cfg.n_fork, cfg.n_ped) == (2, 2, 1)
    assert SimConfig(layout=path, n_amr=2).n_fork == 2
    with pytest.raises(ValueError, match=r"n_amr=3 conflicts with fleet\.amr=2"):
        SimConfig(layout=path, n_amr=3)
    back = cfg.replace(layout=None)
    assert (back.n_amr, back.n_fork, back.n_ped) == (8, 5, 4) and back.layout is None
    hall = cfg.replace(layout=example("demo_hall"))
    assert (hall.n_amr, hall.n_fork, hall.n_ped) == (6, 4, 3)
    assert SimConfig.from_dict(json.loads(cfg.to_json())) == cfg
    assert SimConfig(layout=f"{path}, procedural:yard").layout == (path, "procedural:yard")
    single = SimConfig(layout="procedural:yard")
    assert single.layout is None and single.families == ("yard",)
    with pytest.raises(LayoutError, match="different fleets"):
        SimConfig(layout=[path, example("demo_hall")])
    with pytest.raises(LayoutError, match="unknown family"):
        SimConfig(layout="procedural:garden")


def test_procedural_entry_alone_is_bit_identical_to_families():
    def run(cfg):
        env = make_env(cfg)
        try:
            env.reset(seed=900002)
            for _ in range(60):
                env.step()
            return env.stats(), env.raw.map_dict(0)
        finally:
            env.close()

    base = SimConfig(families=("yard",), n_envs=1, threads=1, controller="dwb")
    assert run(base) == run(base.replace(layout="procedural:yard"))


def test_layout_cli_flag_and_eval_keys(tmp_path):
    from gigalog.eval import build_parser

    a = build_parser().parse_args(["--layout", example("minimal"), "--layout", "procedural:hall"])
    cfg = gigalog.config.config_from_args(a, base=SimConfig())
    assert cfg.layout == (example("minimal"), "procedural:hall") and cfg.n_amr == 2
    res = gigalog.run_baselines(cfg.replace(threads=1), controllers=("fleet",), maps=1)
    assert set(res["results"]) == {"minimal/fleet", "hall/fleet"}
    assert res["results"]["minimal/fleet"]["stats"]["robsteps"] == 1200 * 4


def test_layout_check_and_render_cli(tmp_path, capsys):
    assert cli.main(["layout", "check", example("minimal")]) == 0
    out = capsys.readouterr().out
    assert "layout 'minimal'" in out and "stations usable by AMRs 4, by forklifts 18 of 18" in out
    bad = tmp_path / "bad.yaml"
    bad.write_text("family: hall\nsize: [10, 10]\nracks: [{rect: [1, 1, 3, 3], levels: [0], wrong: 1}]\n")
    with pytest.raises(SystemExit):
        cli.main(["layout", "check", str(bad)])
    assert "unknown key 'wrong'" in capsys.readouterr().out
    assert cli.main(["eval", "--layout", str(bad), "--ctrls", "fleet"]) == 2
    assert "unknown key 'wrong'" in capsys.readouterr().err
    png = tmp_path / "m.png"
    assert cli.main(["layout", "render", example("minimal"), "-o", str(png)]) == 0
    assert png.stat().st_size > 1000


def test_replay_on_layout(tmp_path):
    rep = gigalog.record_replay(None, SimConfig(layout=example("demo_yard"), controller="fleet"), steps=20)
    assert rep["meta"]["layout"] == "demo_yard" and rep["meta"]["family"] == "yard"
    assert len(rep["agents"]) == 13 and len(rep["frames"]) == 20


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:gigalog. the C library .* is already loaded")
def test_train_tiny_on_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGALOG_LIB", LIB)
    from gigalog.api import train

    run = tmp_path / "run"
    args = {"envs": 2, "horizon": 16, "minibatch": 32, "epochs": 1, "threads": 1, "steps": 16 * 8 * 5}
    assert train(dict(args, run=str(run), layout=example("minimal"), save_every=5)) == str(run)
    saved = json.loads((run / "args.json").read_text())
    assert saved["layout"] == [example("minimal")] and (saved["amr"], saved["fork"], saved["ped"]) == (2, 2, 1)
    assert (run / "model.pt").exists()
    with pytest.raises(ValueError, match=r"--amr 5 conflicts"):
        train(dict(args, run=str(tmp_path / "bad"), layout=example("minimal"), amr=5))
