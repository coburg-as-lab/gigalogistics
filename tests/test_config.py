"""SimConfig (gigalog/config.py): field validation, legacy GIGALOG_* parsing, serialisation, the setter
calls made by apply(), and the command-line flags.

apply() is checked against a fake env that records every setter call, so these tests need no C library.
"""

import argparse
import json

import numpy as np
import pytest

from gigalog.config import (
    CONFIG_ARG_NAMES,
    CONTROLLERS,
    FAMILY_NAMES,
    SimConfig,
    _atoi,
    add_config_args,
    config_from_args,
    parse_dock,
    parse_mode,
)


# ---------------------------------------------------------------------- fake env
class _Clib:
    """Stands in for the ctypes library; ``standoff`` decides whether it has sim_set_standoff."""

    def __init__(self, standoff=True):
        self.refreshed = 0
        if standoff:
            self.sim_set_standoff = lambda *a: None

    def sim_set_ctrl_refresh(self, handle):
        self.refreshed += 1


class FakeEnv:
    """Records the GigaLogEnv setter calls SimConfig.apply / apply_controllers make, in order."""

    SETTERS = (
        "set_shield",
        "set_people",
        "set_ped_gov",
        "set_shield_p",
        "set_keep_static",
        "set_dock",
        "set_dock_pre",
        "set_assist_lift",
        "set_dispatch",
        "reset_blparams",
        "set_blparams",
        "set_standoff",
        "set_fault_split",
        "set_ctrl",
    )

    def __init__(self, num_agents=26, standoff=True):
        self.calls = []
        self.clib = _Clib(standoff)
        self.handle = object()
        self.num_agents = num_agents
        self.caution = np.zeros(num_agents, np.float32)
        self.caution_range = None
        self.sampled = 0

    def __getattr__(self, name):
        if name in FakeEnv.SETTERS:
            return lambda *a: self.calls.append((name, *a))
        raise AttributeError(name)

    def sample_caution(self):
        self.sampled += 1

    def names(self):
        return [c[0] for c in self.calls]


# ---------------------------------------------------------------------- parse helpers
@pytest.mark.parametrize(
    "value,expected",
    [("2d", 0), ("2.5d", 1), ("2D", 0), (" 2.5D ", 1), ("0", 0), ("1", 1), (0, 0), (1, 1)],
)
def test_parse_mode_accepts(value, expected):
    assert parse_mode(value) == expected


@pytest.mark.parametrize("value", [True, False, 2, -1, "3d", "", "two", 0.0, None])
def test_parse_mode_rejects(value):
    with pytest.raises(ValueError):
        parse_mode(value)


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("0.35", (0.35,)),
        ("0.35,0.15", (0.35, 0.15)),
        ((0.3, 0.1), (0.3, 0.1)),
        ([1], (1.0,)),
    ],
)
def test_parse_dock(value, expected):
    assert parse_dock(value) == expected


@pytest.mark.parametrize("value", ["1,2,3", "a,b", "0.3,", (), [1, 2, 3]])
def test_parse_dock_rejects(value):
    with pytest.raises(ValueError):
        parse_dock(value)


@pytest.mark.parametrize(
    "s,expected", [("1", 1), ("0", 0), (" 12abc", 12), ("-3", -3), ("+4", 4), ("", 0), ("abc", 0), ("+", 0)]
)
def test_atoi_matches_c(s, expected):
    assert _atoi(s) == expected


# ---------------------------------------------------------------------- field validation
@pytest.mark.parametrize("mode,name,mid", [(0, "2d", 0), ("0", "2d", 0), (1, "2.5d", 1), ("2.5D", "2.5d", 1)])
def test_mode_normalised(mode, name, mid):
    c = SimConfig(mode=mode)
    assert c.mode == name and c.mode_id == mid


@pytest.mark.parametrize("mode", ["3d", 2, True])
def test_mode_invalid(mode):
    with pytest.raises(ValueError):
        SimConfig(mode=mode)


def test_families_normalised():
    assert SimConfig(families="hall,site").families == ("hall", "site")
    assert SimConfig(families=["yard"]).families == ("yard",)
    assert SimConfig(families="hall,,yard,").families == ("hall", "yard")
    assert SimConfig().families == FAMILY_NAMES


def test_families_invalid():
    with pytest.raises(ValueError, match="unknown family"):
        SimConfig(families=("hall", "warehouse"))


@pytest.mark.parametrize("families", ["", (), ","])
def test_families_empty_rejected(families):
    with pytest.raises(ValueError):
        SimConfig(families=families)


@pytest.mark.parametrize("ctrl", CONTROLLERS)
def test_controller_valid(ctrl):
    assert SimConfig(controller=ctrl).controller == ctrl


@pytest.mark.parametrize("ctrl", ["Policy", "nav2", "", "policy+dwb"])
def test_controller_invalid(ctrl):
    with pytest.raises(ValueError, match="unknown controller"):
        SimConfig(controller=ctrl)


def test_dock_normalised():
    assert SimConfig(dock="0.35,0.15").dock == (0.35, 0.15)
    assert SimConfig(dock=[0.4]).dock == (0.4,)
    assert SimConfig(dock="").dock is None
    with pytest.raises(ValueError):
        SimConfig(dock="1,2,3")


def test_int_fields_coerced():
    c = SimConfig(dispatch="2", ped_gov=True)
    assert c.dispatch == 2 and type(c.dispatch) is int
    assert c.ped_gov == 1 and type(c.ped_gov) is int
    with pytest.raises(ValueError):
        SimConfig(dispatch="greedy")


@pytest.mark.parametrize("dispatch", [3, -1])
def test_dispatch_out_of_range_rejected(dispatch):
    with pytest.raises(ValueError, match="dispatch"):
        SimConfig(dispatch=dispatch)
    with pytest.raises(ValueError, match="dispatch"):
        SimConfig.from_environ({"GIGALOG_DISPATCH": str(dispatch)})


@pytest.mark.parametrize(
    "counts",
    [dict(n_amr=-1), dict(n_fork=-2), dict(n_ped=-1), dict(n_amr=40, n_fork=20, n_ped=5), dict(n_ped=65, n_amr=0)],
)
def test_fleet_sizes_rejected(counts):
    with pytest.raises(ValueError, match=r"n_amr|n_fork|n_ped|agents per map"):
        SimConfig(**counts)


def test_fleet_size_limit_inclusive():
    assert SimConfig(n_amr=40, n_fork=20, n_ped=4).n_ped == 4  # exactly 64 agents is allowed
    assert SimConfig(n_amr=0, n_fork=0, n_ped=0).n_amr == 0


def test_caution_normalised():
    assert SimConfig(caution=1).caution == 1.0 and isinstance(SimConfig(caution=1).caution, float)
    assert SimConfig(caution=[0, 1]).caution == (0.0, 1.0)
    assert SimConfig(caution=(0.2, 0.8)).caution == (0.2, 0.8)


def test_mode_id_and_replace():
    c = SimConfig()
    d = c.replace(mode=1, families="yard", dock="0.3,0.1")
    assert (d.mode, d.mode_id, d.families, d.dock) == ("2.5d", 1, ("yard",), (0.3, 0.1))
    assert c.mode == "2d" and c.families == FAMILY_NAMES  # original untouched
    with pytest.raises(ValueError):
        c.replace(controller="bogus")  # replace() re-runs the validation
    with pytest.raises(TypeError):
        c.replace(not_a_field=1)


# ---------------------------------------------------------------------- serialisation
def test_to_dict_is_json_friendly():
    d = SimConfig(dock=(0.3, 0.1), caution=(0.2, 0.8)).to_dict()
    assert d["families"] == list(FAMILY_NAMES) and d["dock"] == [0.3, 0.1] and d["caution"] == [0.2, 0.8]
    assert json.loads(json.dumps(d)) == d


def test_from_dict_unknown_key():
    d = SimConfig().to_dict()
    d["bogus"] = 1
    with pytest.raises(KeyError, match="bogus"):
        SimConfig.from_dict(d)


def test_from_dict_partial_keeps_defaults():
    c = SimConfig.from_dict({"mode": 1, "shield": True})
    assert c == SimConfig(mode="2.5d", shield=True)


def test_json_roundtrip_file(tmp_path):
    c = SimConfig(mode="2.5d", families="site", dock="0.35,0.15", caution=(0.1, 0.9), baseline_params={"dwb": {}})
    path = tmp_path / "cfg.json"
    s = c.to_json(str(path))
    assert path.read_text() == s
    assert SimConfig.from_json(str(path)) == c
    assert SimConfig.from_json(s) == c
    assert json.loads(c.to_json(indent=None)) == c.to_dict()


@pytest.mark.parametrize(
    "c",
    [
        SimConfig(),
        SimConfig(mode=1, shield=True, static_only=True, assist_lift=True, dock_pre=True, dispatch=2),
        SimConfig(ped_gov=1, ped_obs=False, standoff=False, greedy=True, n_amr=3, n_fork=0, n_ped=0, seed=7),
    ],
)
def test_dict_roundtrip(c):
    assert SimConfig.from_dict(c.to_dict()) == c


def test_load_baseline_params(tmp_path):
    assert SimConfig().load_baseline_params() is None
    flat = {"dwb": {"vscale": 0.9}}
    assert SimConfig(baseline_params=flat).load_baseline_params() == flat
    by_mode = {"mode0": {"safety": {"lane": 0.5}}, "mode1": {"dwb": {"vscale": 0.8}}}
    path = tmp_path / "bp.json"
    path.write_text(json.dumps(by_mode))
    assert SimConfig(baseline_params=str(path)).load_baseline_params() == by_mode["mode0"]
    assert SimConfig(mode=1, baseline_params=str(path)).load_baseline_params() == by_mode["mode1"]


# ---------------------------------------------------------------------- from_environ
ENV_CASES = [
    ("GIGALOG_SHIELD", "1", "shield", True),
    ("GIGALOG_SHIELD", "0", "shield", False),
    ("GIGALOG_SHIELD", "true", "shield", False),  # only "1" switches a flag on
    ("GIGALOG_STATIC_ONLY", "1", "static_only", True),
    ("GIGALOG_STATIC_ONLY", "yes", "static_only", False),
    ("GIGALOG_ASSIST", "1", "assist_lift", True),
    ("GIGALOG_ASSIST", "2", "assist_lift", False),
    ("GIGALOG_DOCK", "0.35,0.15", "dock", (0.35, 0.15)),
    ("GIGALOG_DOCK", "0.5", "dock", (0.5,)),
    ("GIGALOG_DOCK", "", "dock", None),
    ("GIGALOG_DOCK_PRE", "1", "dock_pre", True),
    ("GIGALOG_DOCK_PRE", "0", "dock_pre", False),
    ("GIGALOG_DISPATCH", "2", "dispatch", 2),
    ("GIGALOG_DISPATCH", "0", "dispatch", 0),
    ("GIGALOG_BLPARAMS", "x.json", "baseline_params", "x.json"),
    ("GIGALOG_BLPARAMS", "", "baseline_params", None),
    ("GIGALOG_PED_GOV", "1", "ped_gov", 1),
    ("GIGALOG_PED_GOV", "0", "ped_gov", 0),
    ("GIGALOG_PED_OBS", "1", "ped_obs", True),
    ("GIGALOG_PED_OBS", "0", "ped_obs", False),  # forced off (it used to mean "from the checkpoint")
    ("GIGALOG_PED_OBS", "", "ped_obs", None),
    ("GIGALOG_PED_OBS", "yes", "ped_obs", None),
    ("GIGALOG_DISPATCH", "", "dispatch", 0),  # empty = unset, like GIGALOG_DOCK=""
    ("GIGALOG_DISPATCH", " 1 ", "dispatch", 1),
    ("GIGALOG_PED_GOV", "", "ped_gov", 0),
    ("GIGALOG_PED_GOV", "2", "ped_gov", 2),
    ("GIGALOG_GREEDY", "1", "greedy", True),
    ("GIGALOG_GREEDY", "0", "greedy", False),
    ("GIGALOG_STANDOFF", "0", "standoff", False),
    ("GIGALOG_STANDOFF", "1", "standoff", True),
    ("GIGALOG_STANDOFF", "  7x", "standoff", True),  # atoi semantics, as the C core reads it
    ("GIGALOG_STANDOFF", "off", "standoff", False),  # atoi("off") == 0
    ("GIGALOG_STANDOFF", "", "standoff", False),
    ("GIGALOG_TEMP", "0.7", "temperature", 0.7),
    ("GIGALOG_TEMP", "", "temperature", 1.0),  # empty = unset
    ("GIGALOG_CAUTION", "0.3", "caution", 0.3),
    ("GIGALOG_CAUTION", " 0.1,0.9 ", "caution", (0.1, 0.9)),
    ("GIGALOG_CAUTION", "", "caution", 0.5),
]


@pytest.mark.parametrize("var,value,field,expected", ENV_CASES)
def test_from_environ_each_var(var, value, field, expected):
    c = SimConfig.from_environ({var: value})
    assert getattr(c, field) == expected
    # every other field keeps its default
    d, ref = c.to_dict(), SimConfig().to_dict()
    assert {k for k in d if d[k] != ref[k]} <= {field}


def test_from_environ_reads_os_environ(monkeypatch):
    monkeypatch.setenv("GIGALOG_SHIELD", "1")
    monkeypatch.setenv("GIGALOG_DISPATCH", "1")
    c = SimConfig.from_environ()
    assert c.shield is True and c.dispatch == 1


def test_from_environ_overrides_win():
    c = SimConfig.from_environ({"GIGALOG_SHIELD": "1", "GIGALOG_DISPATCH": "2"}, shield=False, mode="2.5d")
    assert c.shield is False and c.dispatch == 2 and c.mode == "2.5d"


@pytest.mark.parametrize(
    "var,value",
    [
        ("GIGALOG_DISPATCH", "greedy"),
        ("GIGALOG_DISPATCH", "1.5"),
        ("GIGALOG_DISPATCH", "5"),
        ("GIGALOG_PED_GOV", "on"),
        ("GIGALOG_DOCK", "a,b"),
        ("GIGALOG_DOCK", "1,2,3"),
        ("GIGALOG_TEMP", "hot"),
        ("GIGALOG_TEMP", "0"),  # temperature must be > 0
        ("GIGALOG_CAUTION", "high"),
        ("GIGALOG_CAUTION", "0.1,0.5,0.9"),
    ],
)
def test_from_environ_malformed_raises(var, value):
    with pytest.raises(ValueError):
        SimConfig.from_environ({var: value})


def test_from_environ_ignores_unrelated():
    assert SimConfig.from_environ({"GIGALOG_UNKNOWN": "1", "PATH": "/bin"}) == SimConfig()


# ---------------------------------------------------------------------- apply()
def test_apply_defaults_calls():
    env = FakeEnv()
    SimConfig().apply(env)
    assert env.calls == [
        ("set_shield", False),
        ("set_assist_lift", False),
        ("reset_blparams",),
        ("set_standoff", True),
    ]


def test_apply_defaults_old_library_skips_standoff():
    env = FakeEnv(standoff=False)
    SimConfig().apply(env)
    assert env.names() == ["set_shield", "set_assist_lift", "reset_blparams"]


def test_apply_standoff_off_on_old_library_still_calls():
    env = FakeEnv(standoff=False)
    SimConfig(standoff=False).apply(env)
    assert env.calls[-1] == ("set_standoff", False)


def test_apply_standoff_follows_c_default(monkeypatch):
    """GIGALOG_STANDOFF=0 makes "off" the C default, so an old library is not asked to change it."""
    monkeypatch.setenv("GIGALOG_STANDOFF", "0")
    env = FakeEnv(standoff=False)
    SimConfig(standoff=False).apply(env)
    assert "set_standoff" not in env.names()
    env = FakeEnv(standoff=False)
    SimConfig(standoff=True).apply(env)
    assert env.calls[-1] == ("set_standoff", True)


def test_apply_everything_in_order():
    bp = {"mode0": {"dwb": {"vscale": 0.9}, "policy": {"x": 1}, "nonsense": {}, "fleet": [1.0]}}
    cfg = SimConfig(
        shield=True,
        static_only=True,
        assist_lift=True,
        dock=(0.35, 0.15),
        dock_pre=True,
        dispatch=1,
        baseline_params=bp,
        ped_gov=2,
        ped_obs=True,
        standoff=False,
    )
    env = FakeEnv()
    cfg.apply(env)
    assert env.calls == [
        ("set_shield", True),
        ("set_people", 0.0, True),
        ("set_ped_gov", 2),
        ("set_shield", True),
        ("set_shield_p", 1e-6),
        ("set_keep_static", True),
        ("set_dock", 0.35, 0.15),
        ("set_dock_pre", True),
        ("set_assist_lift", True),
        ("set_dispatch", 1),
        ("reset_blparams",),
        ("set_blparams", "dwb", {"vscale": 0.9}),
        ("set_blparams", "fleet", [1.0]),
        ("set_standoff", False),
    ]


def test_apply_fault_split_appended_last():
    """A new option is applied after every existing setter, and only when it is on."""
    env = FakeEnv()
    SimConfig(fault_split=True).apply(env)
    assert env.calls[-2:] == [("set_standoff", True), ("set_fault_split", True)]
    env = FakeEnv()
    SimConfig(fault_split=False, temperature=0.5, caution=0.2).apply(env)
    assert "set_fault_split" not in env.names()


def test_temperature_validated():
    assert SimConfig(temperature=2).temperature == 2.0
    for bad in (0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            SimConfig(temperature=bad)


def test_apply_controllers_caution_from_environ():
    env = FakeEnv()
    SimConfig.from_environ({"GIGALOG_CAUTION": "0.25"}).apply_controllers(env)
    assert np.allclose(env.caution, 0.25)


def test_apply_single_value_dock():
    env = FakeEnv()
    SimConfig(dock="0.4").apply(env)
    assert ("set_dock", 0.4) in env.calls


class _Model:
    def __init__(self, ped_obs):
        self.ped_obs = ped_obs


@pytest.mark.parametrize(
    "cfg_ped_obs,model,arg,controller,expected",
    [
        (None, None, None, None, False),
        (None, _Model(True), None, None, True),  # taken from the checkpoint
        (None, _Model(False), None, None, False),
        (False, _Model(True), None, None, False),  # the config wins over the model
        (True, None, None, None, True),
        (None, _Model(True), False, None, False),  # the explicit argument wins over both
        (False, None, True, None, True),
        (True, None, None, "dwb", False),  # only policy robots get the observation
        (True, None, None, "policy", True),
    ],
)
def test_apply_ped_obs_resolution(cfg_ped_obs, model, arg, controller, expected):
    env = FakeEnv()
    SimConfig(ped_obs=cfg_ped_obs).apply(env, model=model, ped_obs=arg, controller=controller)
    assert (("set_people", 0.0, True) in env.calls) is expected


def test_apply_uses_config_controller_for_ped_obs():
    env = FakeEnv()
    SimConfig(ped_obs=True, controller="safety").apply(env)
    assert "set_people" not in env.names()


def test_apply_baseline_params_path(tmp_path):
    path = tmp_path / "bp.json"
    path.write_text(json.dumps({"mode1": {"safety": {"lane": 0.5}}, "mode0": {}}))
    env = FakeEnv()
    SimConfig(mode=1, baseline_params=str(path)).apply(env)
    assert ("set_blparams", "safety", {"lane": 0.5}) in env.calls
    env = FakeEnv()
    SimConfig(mode=0, baseline_params=str(path)).apply(env)
    assert "set_blparams" not in env.names()


# ---------------------------------------------------------------------- apply_controllers()
def test_apply_controllers_single():
    env = FakeEnv(num_agents=13)
    SimConfig(controller="dwb", caution=0.7).apply_controllers(env)
    (name, codes) = env.calls[0]
    assert name == "set_ctrl" and codes.dtype == np.int8 and (codes == 2).all() and len(codes) == 13
    assert np.allclose(env.caution, 0.7) and env.sampled == 0 and env.clib.refreshed == 1


def test_apply_controllers_override_and_range():
    env = FakeEnv(num_agents=13)
    SimConfig(controller="dwb", caution=(0.1, 0.9)).apply_controllers(env, controller="fleet2")
    assert (env.calls[0][1] == 4).all()
    assert env.caution_range == (0.1, 0.9) and env.sampled == 1


def test_apply_controllers_mixed_is_fixed_draw():
    a, b = FakeEnv(num_agents=200), FakeEnv(num_agents=200)
    SimConfig().apply_controllers(a, mixed_with="dwb")
    SimConfig().apply_controllers(b, mixed_with="dwb")
    ca, cb = a.calls[0][1], b.calls[0][1]
    assert np.array_equal(ca, cb)  # seed 0, the same robots every time
    assert set(np.unique(ca)) == {0, 2}
    assert 0.3 < (ca == 2).mean() < 0.7


# ---------------------------------------------------------------------- CLI flags
def _parse(argv, mode_default=None):
    return add_config_args(argparse.ArgumentParser(), mode_default=mode_default).parse_args(argv)


def test_config_args_defaults_are_none():
    a = _parse([])
    for k in CONFIG_ARG_NAMES:
        assert getattr(a, k) is None, k
    assert config_from_args(a) == SimConfig()


def test_config_args_all_flags():
    a = _parse(
        [
            "--mode=2.5d",
            "--shield",
            "--static-only",
            "--assist",
            "--dock",
            "0.35,0.15",
            "--dock-pre",
            "--dispatch",
            "2",
            "--baseline-params",
            "bp.json",
            "--ped-gov",
            "1",
            "--ped-obs",
            "--greedy",
            "--temperature",
            "0.8",
            "--caution",
            "0.2",
            "--no-standoff",
            "--fault-split",
            "--n-amr",
            "3",
            "--n-fork",
            "2",
            "--n-ped",
            "1",
        ]
    )
    c = config_from_args(a, base=SimConfig())
    assert c == SimConfig(
        mode="2.5d",
        shield=True,
        static_only=True,
        assist_lift=True,
        dock=(0.35, 0.15),
        dock_pre=True,
        dispatch=2,
        baseline_params="bp.json",
        ped_gov=1,
        ped_obs=True,
        greedy=True,
        temperature=0.8,
        caution=0.2,
        standoff=False,
        fault_split=True,
        n_amr=3,
        n_fork=2,
        n_ped=1,
    )


def test_config_args_negations():
    c = config_from_args(_parse(["--no-shield", "--no-assist", "--no-ped-obs"]), base=SimConfig(shield=True))
    assert c.shield is False and c.assist_lift is False and c.ped_obs is False


def test_config_args_caution_range_and_errors():
    assert config_from_args(_parse(["--caution", "0.1,0.6"]), base=SimConfig()).caution == (0.1, 0.6)
    for bad in (["--caution", "x"], ["--caution", "1,2,3"], ["--temperature", "warm"]):
        with pytest.raises(SystemExit):
            _parse(bad)


def test_config_args_new_flags_beat_environment(monkeypatch):
    monkeypatch.setenv("GIGALOG_TEMP", "0.5")
    monkeypatch.setenv("GIGALOG_CAUTION", "0.9")
    c = config_from_args(_parse(["--temperature", "2"]))
    assert c.temperature == 2.0 and c.caution == 0.9


def test_config_args_dispatch_choices():
    with pytest.raises(SystemExit):
        _parse(["--dispatch", "3"])


def test_config_args_flag_beats_environment(monkeypatch):
    monkeypatch.setenv("GIGALOG_SHIELD", "1")
    monkeypatch.setenv("GIGALOG_DISPATCH", "2")
    c = config_from_args(_parse(["--no-shield"]))
    assert c.shield is False  # flag wins
    assert c.dispatch == 2  # not given: the legacy variable is kept


def test_config_args_mode_default_and_extra():
    c = config_from_args(_parse([], mode_default="1"), base=SimConfig(), threads=1)
    assert c.mode == "2.5d" and c.threads == 1
