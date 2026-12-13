"""Baseline parameter tables (gigalog/blparams.py) and the metrics() rate computation (gigalog/env.py)."""

import math
from types import MappingProxyType

import pytest

from gigalog import blparams as B
from gigalog.env import DT, STAT_KEYS, GigaLogEnv, metrics


# ---------------------------------------------------------------------- blparams
def test_tables_consistent():
    assert len(B.NAMES) == len(B.DEFAULT) == len(set(B.NAMES))
    assert set(B.BOUNDS) == set(B.NAMES)
    for ctrl, names in B.USED.items():
        assert set(names) <= set(B.NAMES), ctrl
        assert len(names) == len(set(names)), ctrl
    assert set(B.COMMON) <= set(B.USED["safety"]) and set(B.DWB) <= set(B.USED["fleet2"])


def test_defaults_inside_bounds():
    for ctrl in B.USED:
        d = B.defaults(ctrl)
        for n in B.USED[ctrl]:
            lo, hi = B.BOUNDS[n]
            assert lo <= d[n] <= hi, (ctrl, n)


def test_matches_c_parameter_count(lib):
    assert lib.sim_n_blparams() == len(B.NAMES)


@pytest.mark.parametrize("ctrl,stuck", [("safety", 25.0), (1, 25.0), ("dwb", 12.0), (None, 12.0), (2, 12.0)])
def test_defaults_per_controller(ctrl, stuck):
    d = B.defaults(ctrl)
    assert list(d) == B.NAMES and d["stuck_lim"] == stuck


def test_to_vector_by_name():
    v = B.to_vector({"vscale": 0.7, "lane": 1}, "dwb")
    assert len(v) == len(B.NAMES) and all(isinstance(x, float) for x in v)
    assert v[B.NAMES.index("vscale")] == 0.7 and v[B.NAMES.index("lane")] == 1.0
    assert v[B.NAMES.index("look_base")] == B.DEFAULT[B.NAMES.index("look_base")]
    assert B.to_vector({}, "safety")[B.NAMES.index("stuck_lim")] == 25.0
    assert B.to_vector({}) == B.DEFAULT


def test_to_vector_by_vector():
    vec = [float(i) for i in range(len(B.NAMES))]
    assert B.to_vector(vec) == vec
    assert B.to_vector(tuple(vec)) == vec
    assert B.to_vector(iter(vec)) == vec


def test_to_vector_unknown_name():
    with pytest.raises(KeyError, match="nonsense"):
        B.to_vector({"vscale": 0.9, "nonsense": 1.0})


@pytest.mark.parametrize("n", [0, 2, len(B.NAMES) + 1])
def test_to_vector_wrong_length(n):
    """A ValueError, not an assert (which ``python -O`` would drop)."""
    with pytest.raises(ValueError, match="expected"):
        B.to_vector([1.0] * n)


def test_to_vector_accepts_any_mapping():
    assert B.to_vector(MappingProxyType({"vscale": 0.7}), "dwb") == B.to_vector({"vscale": 0.7}, "dwb")
    with pytest.raises(KeyError, match="bogus"):
        B.to_vector(MappingProxyType({"bogus": 1.0}))


def test_set_blparams_by_name_and_vector(clean_blparams):
    env = GigaLogEnv(n_envs=1, families=("hall",), threads=1)
    try:
        env.set_blparams("dwb", {"vscale": 0.8})
        env.set_blparams(2, B.to_vector({"vscale": 0.8}, "dwb"))
        with pytest.raises(KeyError):
            env.set_blparams("dwb", {"bogus": 1.0})
    finally:
        env.close()


# ---------------------------------------------------------------------- metrics
def _zero_stats():
    return dict.fromkeys(STAT_KEYS, 0.0)


def test_metrics_zero_robsteps():
    m = metrics(_zero_stats())
    assert all(math.isfinite(v) for v in m.values())
    assert all(v == 0 for k, v in m.items() if k != "robot_hours")
    assert 0 < m["robot_hours"] < 1e-6


def test_metrics_missing_optional_keys():
    st = _zero_stats()
    for k in ("shield", "fork_orders", "fork_steps"):
        st.pop(k)
    st.update(robsteps=18000.0, orders=10.0)
    m = metrics(st)
    assert m["shield_frac"] == 0 and m["fork_orders_per_rh"] == 0
    assert m["amr_orders_per_rh"] == pytest.approx(m["orders_per_rh"])


def test_metrics_values():
    st = _zero_stats()
    st.update(
        robsteps=36000.0,  # 2 robot-hours at 0.2 s
        orders=20.0,
        coll=4.0,
        coll_ped=1.0,
        pedviol=6.0,
        stuck=3600.0,
        highload=1800.0,
        mindped_sum=30.0,
        mindped_n=10.0,
        shield=360.0,
        fork_orders=5.0,
        fork_steps=18000.0,
    )
    m = metrics(st)
    assert m["robot_hours"] == pytest.approx(2.0)
    assert m["orders_per_rh"] == pytest.approx(10.0)
    assert m["coll_per_rh"] == pytest.approx(2.0)
    assert m["coll_per_1k_orders"] == pytest.approx(200.0)
    assert m["coll_ped_per_rh"] == pytest.approx(0.5)
    assert m["ped_viol_per_rh"] == pytest.approx(3.0)
    assert m["stuck_frac"] == pytest.approx(0.1) and m["highload_frac"] == pytest.approx(0.05)
    assert m["mean_ped_dist"] == pytest.approx(3.0) and m["shield_frac"] == pytest.approx(0.01)
    assert m["fork_orders_per_rh"] == pytest.approx(5.0) and m["amr_orders_per_rh"] == pytest.approx(15.0)
    assert metrics(st, dt=2 * DT)["orders_per_rh"] == pytest.approx(5.0)


def test_metrics_zero_orders_with_collisions():
    st = _zero_stats()
    st.update(robsteps=18000.0, coll=2.0)
    m = metrics(st)
    assert math.isfinite(m["coll_per_1k_orders"]) and m["coll_per_1k_orders"] > 0
