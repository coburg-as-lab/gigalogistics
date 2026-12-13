"""Tunable parameters of the scripted baselines (mirrors the ``BP_*`` enum in csrc/baselines/params.h).

Defaults are the hand-set constants of v1-v3. Bounds are the search box used by :mod:`gigalog.tune`. Site
rules that are not the controller's to choose (speed limits, the 0.8 m/s people rule, mast rules) are not
tunable, and the speed scale may not exceed 1.

Parameters are set per controller with :meth:`gigalog.env.GigaLogEnv.set_blparams`; in the C core they are
process-global.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

# fmt: off
NAMES = ["vscale", "appr_dec", "lane", "look_base", "look_gain", "warn_pad", "warn_vcap", "ped_d1", "ped_v1",
         "ped_d2", "ped_v2", "prot_pad", "dwb_prog", "dwb_head", "dwb_clr", "dwb_pp", "dwb_stop", "stuck_lim",
         "rev_base", "rev_rand", "fl_queue", "fl_near", "dock_v", "dock_creep", "dock_pivot", "detour_max",
         "f2_horizon", "f2_margin", "f2_pad", "f2_evade", "f2_detour_t", "f2_vnom",
         "amr_tol", "amr_dock_v", "amr_route_d", "rot_shim"]
"""Parameter names in C order (``BP_*``)."""
DEFAULT = [1.0, 0.8, 1.0, 4.0, 1.2, 0.45, 1.0, 3.0, 0.6,
           6.0, 1.2, 0.18, 1.2, 0.4, 0.5, 1.0, 0.4, 12.0,
           3.0, 1.0, 4.5, 9.0, 1.0, 0.4, 0.45, 40.0,
           10.0, 1.0, 0.15, 30.0, 20.0, 0.8,
           0.25, 0.8, 0.0, 0.0]
"""Default values, same order as :data:`NAMES`."""
# fmt: on
assert len(NAMES) == len(DEFAULT)


def defaults(ctrl: str | int | None) -> dict[str, float]:
    """Default parameters of a controller (the safety-field baseline waits longer before it counts as stuck).

    Args:
        ctrl: Controller name or code (``safety`` / 1 differs from the others), or None.

    Returns:
        Dict of parameter name -> value for every name in :data:`NAMES`.
    """
    d = dict(zip(NAMES, DEFAULT, strict=True))
    if ctrl in ("safety", 1):
        d["stuck_lim"] = 25.0
    return d


# Search box (lo, hi) for gigalog.tune. Integer-valued parameters are truncated in C.
BOUNDS = {
    "vscale": (0.6, 1.0), "appr_dec": (0.4, 1.6), "lane": (0.0, 1.5), "look_base": (2, 7), "look_gain": (0.4, 2.5),
    "warn_pad": (0.2, 0.8), "warn_vcap": (0.6, 2.0), "ped_d1": (2.5, 4.0), "ped_v1": (0.3, 0.8),
    "ped_d2": (3.0, 8.0), "ped_v2": (0.8, 2.0), "prot_pad": (0.10, 0.30),
    "dwb_prog": (0.5, 3.0), "dwb_head": (0.1, 1.2), "dwb_clr": (0.1, 1.5), "dwb_pp": (0.0, 3.0), "dwb_stop": (0.0, 1.5),
    "stuck_lim": (6, 40), "rev_base": (1, 8), "rev_rand": (0.0, 2.0), "fl_queue": (2.5, 7.0), "fl_near": (6.0, 14.0),
    "dock_v": (0.5, 1.6), "dock_creep": (0.2, 0.6), "dock_pivot": (0.25, 0.7), "detour_max": (10, 80),
    "f2_horizon": (5, 18), "f2_margin": (0.2, 2.5), "f2_pad": (0.05, 0.4), "f2_evade": (10, 60), "f2_detour_t": (8, 60),
    "f2_vnom": (0.5, 1.0), "amr_tol": (0.1, 0.45), "amr_dock_v": (0.4, 1.4), "amr_route_d": (0.0, 5.0),
    "rot_shim": (0.0, 1.8),
}  # fmt: skip
COMMON = ["vscale", "appr_dec", "lane", "look_base", "look_gain", "warn_pad", "warn_vcap", "ped_d1", "ped_v1", "ped_d2",
          "ped_v2", "prot_pad", "stuck_lim", "rev_base", "rev_rand", "dock_v", "dock_creep", "dock_pivot", "detour_max",
          "amr_tol", "amr_dock_v", "amr_route_d"]  # fmt: skip
"""Parameters every baseline uses."""
DWB = ["dwb_prog", "dwb_head", "dwb_clr", "dwb_pp", "dwb_stop", "rot_shim"]
"""Parameters of the DWB local planner (used by dwb, fleet and fleet2)."""
USED = {
    "safety": COMMON,
    "dwb": COMMON + DWB,
    "fleet": COMMON + DWB + ["fl_queue", "fl_near"],
    "fleet2": COMMON + DWB + ["fl_queue", "fl_near", "f2_horizon", "f2_margin", "f2_pad", "f2_evade", "f2_detour_t",
                              "f2_vnom"],
}  # fmt: skip
"""Parameters that influence each controller; :mod:`gigalog.tune` searches only these."""


def to_vector(values: Mapping[str, float] | Iterable[float], ctrl: str | int | None = None) -> list[float]:
    """Full parameter vector in :data:`NAMES` order.

    Args:
        values: Mapping of name -> value (missing names take the controller's defaults) or a full vector.
        ctrl: Controller whose defaults fill in missing names.

    Returns:
        A list of ``len(NAMES)`` floats.

    Raises:
        KeyError: A mapping key is not a parameter name.
        ValueError: A vector does not have ``len(NAMES)`` entries.
    """
    if isinstance(values, Mapping):
        d = defaults(ctrl)
        for k, v in values.items():
            if k not in d:
                raise KeyError(k)
            d[k] = float(v)
        return [d[n] for n in NAMES]
    v = list(values)
    if len(v) != len(NAMES):
        raise ValueError(f"expected {len(NAMES)} baseline parameters (blparams.NAMES order), got {len(v)}")
    return v
