"""Simulation / evaluation configuration.

`SimConfig` gathers every knob that used to be spread over GIGALOG_* environment variables and the
`gigalog.eval` command line into one dataclass:

    cfg = SimConfig(mode="2.5d", shield=True, assist_lift=True)
    cfg = SimConfig.from_environ()          # legacy GIGALOG_* env vars -> config
    cfg.apply(env)                          # call the GigaLogEnv setters (same order as gigalog.eval.run)

Legacy environment variables (still honoured by `python -m gigalog.eval` / `gigalog eval` as defaults):

    GIGALOG_SHIELD=1        shield=True           safety shield under the policy robots
    GIGALOG_STATIC_ONLY=1   static_only=True      rack/obstacle guard only (no people/vehicle shield)
    GIGALOG_ASSIST=1        assist_lift=True      2.5D load-handling assist finishes the lift
    GIGALOG_DOCK=R,H        dock=(R, H)           strict docking radius (m) / heading tolerance (rad)
    GIGALOG_DOCK_PRE=1      dock_pre=True         strict docking target = pre-dock pose
    GIGALOG_DISPATCH=N      dispatch=N            0 off, 1 Hungarian re-assignment, 2 greedy pool only
    GIGALOG_BLPARAMS=P      baseline_params=P     tuned baseline parameters (JSON path)
    GIGALOG_PED_GOV=N       ped_gov=N             people speed governor for unshielded policy robots
    GIGALOG_PED_OBS=1|0     ped_obs=True|False    people-cap observation on / off (unset = from the checkpoint)
    GIGALOG_GREEDY=1        greedy=True           argmax motion/mast actions instead of sampling
    GIGALOG_TEMP=T          temperature=T         sampling temperature of the motion/mast heads (default 1)
    GIGALOG_CAUTION=C       caution=C             caution of every robot (default 0.5)
    GIGALOG_STANDOFF=0      standoff=False        policy robots' make-way requests and no-progress watchdog
                                                  (default on)
    GIGALOG_OBS2=1          obs_v2=True           experimental partner observation v2 (default off)

``fault_split`` has no environment variable (it is new; use ``--fault-split`` or the field).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .env import GigaLogEnv

MODES = {"2d": 0, "2.5d": 1}
"""Mode name -> C mode id (2.5D adds rack levels, mast height and overhead obstacles)."""
MODE_NAMES = {0: "2d", 1: "2.5d"}
FAMILY_NAMES = ("hall", "yard", "site")
CONTROLLERS = ("policy", "safety", "dwb", "fleet", "fleet2")
DISPATCH_MODES = (0, 1, 2)
"""Order dispatch: 0 off, 1 central pool + Hungarian re-assignment, 2 greedy pool only."""
HELDOUT_SEED0 = 900000
"""First held-out evaluation map seed (training uses other seeds; tuning uses 100000+ and 200000+)."""


def parse_mode(mode: str | int) -> int:
    """Normalise a mode to the C mode id.

    Args:
        mode: ``"2d"`` / ``"2.5d"`` (any case), ``"0"`` / ``"1"`` or 0 / 1.

    Returns:
        0 for 2D, 1 for 2.5D.

    Raises:
        ValueError: Anything else (including bools).
    """
    if isinstance(mode, bool):
        raise ValueError(f"invalid mode {mode!r}")
    if isinstance(mode, int):
        if mode in (0, 1):
            return mode
        raise ValueError(f"invalid mode {mode!r}: expected 0 (2d) or 1 (2.5d)")
    m = str(mode).strip().lower()
    if m in MODES:
        return MODES[m]
    if m in ("0", "1"):
        return int(m)
    raise ValueError(f"invalid mode {mode!r}: expected '2d', '2.5d', 0 or 1")


def mode_arg(value: str | int) -> int:
    """argparse ``type`` of every ``--mode`` flag: ``2d`` / ``2.5d`` / ``0`` / ``1`` -> 0 / 1 (see :func:`parse_mode`).

    Raises:
        ValueError: Not a mode (argparse reports it as ``invalid mode value``).
    """
    return parse_mode(value)


mode_arg.__name__ = "mode"  # argparse names the type in its error message


def add_dashed_argument(p: argparse.ArgumentParser | Any, *names: str, **kw: Any) -> argparse.Action:
    """``p.add_argument`` that also accepts the hyphenated spelling of underscore flags.

    ``--dock_pre`` also accepts ``--dock-pre``; ``dest`` stays ``dock_pre`` (it comes from the first name),
    so stored arguments (checkpoint ``args``, ``args.json``) keep their keys.

    Args:
        p: Parser or argument group.
        *names: Flag names, underscore spelling first.
        **kw: Passed to ``add_argument``.

    Returns:
        The argparse action.
    """
    aliases = [n.replace("_", "-") for n in names if n.startswith("--") and "_" in n]
    return p.add_argument(*names, *[a for a in aliases if a not in names], **kw)


def parse_dock(dock: str | Sequence[float] | None) -> tuple[float, ...] | None:
    """Parse a strict-docking setting.

    Args:
        dock: ``"R,H"`` / ``"R"`` or a sequence of one or two numbers: radius in m and heading tolerance in
            rad. ``""`` or None means lenient docking.

    Returns:
        ``(R,)`` or ``(R, H)``, or None.

    Raises:
        ValueError: Not one or two values.
    """
    if dock is None:
        return None
    items: Sequence[str | float]
    if isinstance(dock, str):
        if not dock.strip():
            return None
        items = dock.split(",")
    else:
        items = dock
    vals = tuple(float(x) for x in items)
    if not 1 <= len(vals) <= 2:
        raise ValueError(f"dock expects 'R' or 'R,H', got {items!r}")
    return vals


_FLEET_DEFAULTS = {"n_amr": 8, "n_fork": 5, "n_ped": 4}


def _check_counts(n_amr: int, n_fork: int, n_ped: int) -> None:
    """:func:`gigalog.env.check_counts`, imported lazily (gigalog.env needs numpy, this module does not)."""
    from .env import check_counts

    check_counts(n_amr, n_fork, n_ped)


def _env_int(env: Mapping[str, str], name: str, default: int = 0) -> int:
    """Integer environment variable; unset or empty (whitespace only) gives ``default``.

    Raises:
        ValueError: The value is not an integer.
    """
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name}={env[name]!r}: expected an integer") from None


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    """Float environment variable; unset or empty (whitespace only) gives ``default``.

    Raises:
        ValueError: The value is not a number.
    """
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name}={env[name]!r}: expected a number") from None


def parse_caution(value: str | float | Sequence[float]) -> float | tuple[float, ...]:
    """Parse a caution setting: ``"C"`` / C (every robot) or ``"LO,HI"`` / (lo, hi) (a range sampled per robot).

    Raises:
        ValueError: Not one or two numbers.
    """
    if isinstance(value, str):
        items = [x for x in value.split(",") if x.strip()]
        if not 1 <= len(items) <= 2:
            raise ValueError(f"caution expects 'C' or 'LO,HI', got {value!r}")
        vals = tuple(float(x) for x in items)
        return vals[0] if len(vals) == 1 else vals
    if isinstance(value, (int, float)):
        return float(value)
    return tuple(float(c) for c in value)


def caution_arg(value: str) -> float | tuple[float, ...]:
    """argparse ``type`` of ``--caution`` (see :func:`parse_caution`)."""
    return parse_caution(value)


caution_arg.__name__ = "caution"  # argparse names the type in its error message


def _atoi(s: str) -> int:
    """Parse an integer with C ``atoi()`` semantics, the way the C core reads GIGALOG_STANDOFF.

    Leading whitespace and a sign are accepted, parsing stops at the first non-digit, and no digits gives 0.
    """
    s = s.lstrip()
    i, sign = 0, 1
    if s and s[0] in "+-":
        sign = -1 if s[0] == "-" else 1
        i = 1
    j = i
    while j < len(s) and s[j].isdigit():
        j += 1
    return sign * int(s[i:j]) if j > i else 0


@dataclass
class SimConfig:
    """Everything that defines a simulation / evaluation setting (except the policy weights).

    Defaults equal the defaults of ``python -m gigalog.eval`` with no GIGALOG_* variables set. Fields are
    normalised in ``__post_init__``: ``mode`` becomes ``"2d"`` / ``"2.5d"``, ``families`` a tuple (a
    comma-separated string is accepted), ``dock`` a tuple or None, ``caution`` a float or a (lo, hi) tuple.
    Invalid settings raise ValueError there: an unknown mode, family or controller, no family at all,
    ``dispatch`` not 0/1/2, a negative fleet size, more than 64 robots and people per map, an invalid layout
    (:class:`gigalog.layout.LayoutError`, a ValueError) or fleet counts that conflict with the layout's ``fleet``.
    ``layout`` becomes a tuple of entries or None; counts left at their defaults are taken from the layout.
    The comment after each field names the legacy environment variable it replaces.
    """

    mode: str | int = "2d"  # "2d" | "2.5d" (0 / 1 accepted, normalised to the string)
    families: tuple[str, ...] = FAMILY_NAMES  # map families: hall, yard, site
    n_envs: int = 16  # maps simulated in parallel (eval: --maps)
    n_amr: int = 8
    n_fork: int = 5
    n_ped: int = 4
    seed: int = HELDOUT_SEED0  # map seed base (900000+ = held-out evaluation maps)
    threads: int = 4  # OpenMP / torch threads
    controller: str = "policy"  # policy | safety | dwb | fleet | fleet2
    shield: bool = False  # GIGALOG_SHIELD
    static_only: bool = False  # GIGALOG_STATIC_ONLY
    assist_lift: bool = False  # GIGALOG_ASSIST
    dock: tuple[float, ...] | None = None  # GIGALOG_DOCK (radius_m, heading_rad); None = lenient zone
    dock_pre: bool = False  # GIGALOG_DOCK_PRE
    dispatch: int = 0  # GIGALOG_DISPATCH 0 off, 1 Hungarian, 2 greedy
    baseline_params: str | dict[str, Any] | None = None  # GIGALOG_BLPARAMS (path or dict)
    ped_gov: int = 0  # GIGALOG_PED_GOV
    ped_obs: bool | None = None  # GIGALOG_PED_OBS (None = take from the checkpoint)
    standoff: bool = True  # GIGALOG_STANDOFF
    caution: float | tuple[float, ...] = 0.5  # GIGALOG_CAUTION per-robot caution (a (lo, hi) range samples it)
    greedy: bool = False  # GIGALOG_GREEDY: argmax motion/mast actions
    temperature: float = 1.0  # GIGALOG_TEMP: sampling temperature of the motion/mast heads (1 = as trained)
    fault_split: bool = False  # robot-robot contact: the robot that did not drive into the other pays 10%
    obs_v2: bool = (
        False  # GIGALOG_OBS2: partner obs at footprint centre + edge gap (experimental; no checkpoint uses it)
    )
    guard_twist: bool = False  # exact guard also predicts neighbours that turn or handle a load (wider margin)
    # custom map layouts (docs/LAYOUTS.md): YAML paths and/or "procedural:<family>", assigned to the maps
    # round-robin; None = procedural maps from `families`. A comma-separated string is accepted.
    layout: str | tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        self.mode = MODE_NAMES[parse_mode(self.mode)]
        if isinstance(self.families, str):
            self.families = tuple(f for f in self.families.split(",") if f)
        self.families = tuple(self.families)
        for f in self.families:
            if f not in FAMILY_NAMES:
                raise ValueError(f"unknown family {f!r}: expected one of {FAMILY_NAMES}")
        if not self.families:
            raise ValueError(f"families must name at least one map family of {FAMILY_NAMES}")
        if self.controller not in CONTROLLERS:
            raise ValueError(f"unknown controller {self.controller!r}: expected one of {CONTROLLERS}")
        self.dock = parse_dock(self.dock)
        self.dispatch = int(self.dispatch)
        if self.dispatch not in DISPATCH_MODES:
            raise ValueError(
                f"dispatch must be one of {DISPATCH_MODES} (0 off, 1 Hungarian, 2 greedy), got {self.dispatch}"
            )
        self.ped_gov = int(self.ped_gov)
        _check_counts(self.n_amr, self.n_fork, self.n_ped)
        self.caution = parse_caution(self.caution)
        self.temperature = float(self.temperature)
        if not self.temperature > 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        self._fleet_auto: tuple[str, ...] = ()
        self._resolve_layout()

    def _resolve_layout(self) -> None:
        """Normalise ``layout`` and take the fleet counts from the layout files (see docs/LAYOUTS.md).

        A count left at its default is replaced by the layout's ``fleet``; any other value must match it.
        ``layout="procedural:<family>"`` alone is the same as ``families=(family,)``.
        """
        if self.layout is None or self.layout == "" or self.layout == ():
            self.layout = None
            return
        from .layout import common_fleet, entry_family, load_entries, parse_entries

        entries = parse_entries(self.layout)
        if not entries:
            self.layout = None
            return
        fam = entry_family(entries[0])
        if fam is not None and all(e == entries[0] for e in entries):
            self.layout, self.families = None, (fam,)
            return
        self.layout = entries
        fleet = common_fleet(load_entries(entries))
        if fleet is None:
            return
        auto = []
        for fld, key in (("n_amr", "amr"), ("n_fork", "forklift"), ("n_ped", "person")):
            have, want, default = getattr(self, fld), fleet[key], _FLEET_DEFAULTS[fld]
            if have == want:
                continue
            if have != default:
                raise ValueError(
                    f"{fld}={have} conflicts with fleet.{key}={want} of the layout; leave {fld} unset (it is "
                    "taken from the layout) or change the layout's fleet"
                )
            setattr(self, fld, want)
            auto.append(fld)
        self._fleet_auto = tuple(auto)
        _check_counts(self.n_amr, self.n_fork, self.n_ped)

    def layout_entries(self) -> tuple[str, ...]:
        """The layout entries (empty when the maps are procedural from ``families``)."""
        return tuple(self.layout or ())

    # ------------------------------------------------------------------ conversions
    @property
    def mode_id(self) -> int:
        """Numeric mode for the C core: 0 = 2D, 1 = 2.5D."""
        return MODES[str(self.mode)]

    def replace(self, **changes: Any) -> SimConfig:
        """Copy with some fields changed (dataclasses.replace).

        When ``layout`` changes, fleet counts that were taken from the old layout go back to their defaults
        (unless given), so they can follow the new layout.
        """
        if "layout" in changes:
            for fld in self._fleet_auto:
                changes.setdefault(fld, _FLEET_DEFAULTS[fld])
        return dataclasses.replace(self, **changes)

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None, **overrides: Any) -> SimConfig:
        """Build a config from the legacy GIGALOG_* environment variables (unset ones keep the defaults).

        Parsing is uniform: an unset or empty variable keeps the field's default; on/off switches are on
        only for ``"1"``; ``GIGALOG_DISPATCH`` / ``GIGALOG_PED_GOV`` are integers, ``GIGALOG_TEMP`` /
        ``GIGALOG_CAUTION`` numbers (``GIGALOG_CAUTION`` also ``"LO,HI"``); ``GIGALOG_PED_OBS`` is
        ``"1"`` (force on), ``"0"`` (force off) or anything else (from the checkpoint);
        ``GIGALOG_STANDOFF`` follows C ``atoi()``, as the C core reads it. Every legacy invocation that
        worked before gives the same config, except ``GIGALOG_PED_OBS=0``, which used to mean "from the
        checkpoint" and now forces the observation off.

        Raises:
            ValueError: A malformed integer, or a value SimConfig rejects.

        Args:
            environ: Variables to read (default ``os.environ``).
            **overrides: Field values that take precedence over the environment.
        """
        env = os.environ if environ is None else environ
        kw: dict[str, Any] = {
            "shield": env.get("GIGALOG_SHIELD", "0") == "1",
            "static_only": env.get("GIGALOG_STATIC_ONLY", "0") == "1",
            "assist_lift": env.get("GIGALOG_ASSIST", "0") == "1",
            "dock": parse_dock(env.get("GIGALOG_DOCK") or None),
            "dock_pre": env.get("GIGALOG_DOCK_PRE", "0") == "1",
            "dispatch": _env_int(env, "GIGALOG_DISPATCH"),
            "baseline_params": env.get("GIGALOG_BLPARAMS") or None,
            "ped_gov": _env_int(env, "GIGALOG_PED_GOV"),
            "ped_obs": {"1": True, "0": False}.get(env.get("GIGALOG_PED_OBS", "").strip()),
            "greedy": env.get("GIGALOG_GREEDY", "0") == "1",
            "temperature": _env_float(env, "GIGALOG_TEMP", 1.0),
            "standoff": _atoi(env["GIGALOG_STANDOFF"]) != 0 if "GIGALOG_STANDOFF" in env else True,
            "obs_v2": _atoi(env.get("GIGALOG_OBS2", "0")) != 0,
        }
        caution = env.get("GIGALOG_CAUTION", "").strip()
        if caution:
            try:
                kw["caution"] = parse_caution(caution)
            except ValueError:
                raise ValueError(f"GIGALOG_CAUTION={caution!r}: expected 'C' or 'LO,HI'") from None
        kw.update(overrides)
        return cls(**kw)

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-friendly dict (tuples become lists)."""
        d = dataclasses.asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SimConfig:
        """Inverse of :meth:`to_dict`.

        Raises:
            KeyError: ``d`` has keys that are not SimConfig fields.
        """
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown SimConfig field(s): {sorted(unknown)}")
        return cls(**dict(d))

    def to_json(self, path: str | None = None, **kw: Any) -> str:
        """Serialise to a JSON string (indent 1 unless ``indent`` is given); also written to ``path`` if given.

        Args:
            path: Optional output file.
            **kw: Passed to ``json.dumps``.
        """
        s = json.dumps(self.to_dict(), indent=kw.pop("indent", 1), **kw)
        if path:
            with open(path, "w") as f:
                f.write(s)
        return s

    @classmethod
    def from_json(cls, s_or_path: str) -> SimConfig:
        """From a JSON string or a path to a JSON file."""
        if os.path.exists(s_or_path):
            with open(s_or_path) as f:
                s_or_path = f.read()
        return cls.from_dict(json.loads(s_or_path))

    def load_baseline_params(self) -> dict[str, Any] | None:
        """Resolve ``baseline_params`` to the per-controller dict for this mode.

        A path is read as JSON. ``{"mode0": {...}, "mode1": {...}}`` files are indexed by mode; flat
        ``{"dwb": {...}, ...}`` files are used as is.

        Returns:
            Dict of controller name -> parameter dict, or None if no parameters are configured.
        """
        bp = self.baseline_params
        if not bp:
            return None
        if isinstance(bp, str):
            with open(bp) as f:
                bp = json.load(f)
        return bp.get(f"mode{self.mode_id}", bp)

    # ------------------------------------------------------------------ env wiring
    def make_raw_env(self) -> GigaLogEnv:
        """A bare GigaLogEnv for this config (setters not applied yet; see apply())."""
        from .env import GigaLogEnv

        return GigaLogEnv(
            n_envs=self.n_envs,
            mode=self.mode_id,
            families=self.families,
            seed=self.seed,
            ctrl="policy",
            threads=self.threads,
            n_amr=self.n_amr,
            n_fork=self.n_fork,
            n_ped=self.n_ped,
        )

    def apply(
        self, env: GigaLogEnv, model: Any = None, ped_obs: bool | None = None, controller: str | None = None
    ) -> None:
        """Call the GigaLogEnv setters for this config, in exactly the order gigalog.eval.run always did.

        The result is absolute for the baseline parameters: they are process-global in the C core, so
        ``apply`` first restores the defaults (``env.reset_blparams()``) and then sets ``baseline_params``,
        if any. Parameters set by hand with ``env.set_blparams`` before ``apply`` are therefore discarded,
        and they change for every other batch in the process too.

        Args:
            env: The batch to configure.
            model: The policy; its ``.ped_obs`` decides the people-cap observation when ``self.ped_obs`` is
                None.
            ped_obs: Explicit override of the people-cap observation (as ``run()``'s ``ped_obs`` argument).
            controller: Defaults to ``self.controller``; the people-cap observation is only switched on for
                the ``"policy"`` controller.
        """
        from .env import CTRL

        ctrl = controller or self.controller
        env.set_shield(self.shield)
        if ped_obs is None:
            ped_obs = self.ped_obs if self.ped_obs is not None else bool(getattr(model, "ped_obs", False))
        if ped_obs and ctrl == "policy":
            env.set_people(0.0, True)
        if self.ped_gov != 0:
            env.set_ped_gov(self.ped_gov)  # only acts on unshielded policy robots
        if self.static_only:
            # no people/vehicle shield, rack/obstacle guard only (every robot drives "unshielded")
            env.set_shield(True)
            env.set_shield_p(1e-6)
            env.set_keep_static(True)
        if self.dock:
            env.set_dock(*self.dock)
        if self.dock_pre:
            env.set_dock_pre(True)
        env.set_assist_lift(self.assist_lift)
        if self.dispatch:
            env.set_dispatch(self.dispatch)  # 1 = Hungarian re-assignment, 2 = greedy only
        # Baseline parameters are process-global in the C core: start from the defaults, so that a config
        # without baseline_params does not inherit a tuned set applied earlier in this process.
        env.reset_blparams()
        bp = self.load_baseline_params()
        if bp:
            for cname, vals in bp.items():
                if cname in CTRL and cname != "policy":
                    env.set_blparams(cname, vals)
        self._apply_standoff(env)
        if self.fault_split:
            env.set_fault_split(True)
        if self.obs_v2 or hasattr(env.clib, "sim_set_obs_v2"):
            env.set_obs_v2(self.obs_v2)  # overrides the GIGALOG_OBS2 default the C core read at creation
        if self.guard_twist:
            env.set_guard_twist(True)
        if getattr(model, "obs_motion", False):
            env.set_obs_motion()  # the checkpoint was trained with the partner motion block
        if self.layout:
            env.set_layouts(self.layout_entries())  # custom layouts, round-robin over the maps

    def _apply_standoff(self, env: GigaLogEnv) -> None:
        # The C core already took GIGALOG_STANDOFF (default 1) at creation; only call the setter when the value
        # differs from that default, so old library snapshots without sim_set_standoff keep working.
        so = os.environ.get("GIGALOG_STANDOFF")
        c_default = (_atoi(so) != 0) if so is not None else True
        if hasattr(env.clib, "sim_set_standoff") or bool(self.standoff) != c_default:
            env.set_standoff(self.standoff)  # raises a clear error on an old library if a change is requested

    def apply_controllers(self, env: GigaLogEnv, controller: str | None = None, mixed_with: str | None = None) -> None:
        """Set every robot's controller and caution, then refresh the C side.

        Args:
            env: Env to configure.
            controller: Controller for every robot (default ``self.controller``).
            mixed_with: If given, about half of the robots (a fixed draw with seed 0) use this baseline
                instead, as eval's ``"policy+dwb"`` mixed fleets.
        """
        import numpy as np

        from .env import CTRL

        ctrl = controller or self.controller
        codes = np.full(env.num_agents, CTRL.get(ctrl, 0), np.int8)
        if mixed_with:  # half of the robots in every map are another vendor's (baseline) robots
            r = np.random.default_rng(0)
            codes[r.random(env.num_agents) < 0.5] = CTRL[mixed_with]
        env.set_ctrl(codes)
        if isinstance(self.caution, tuple):
            env.caution_range = self.caution
            env.sample_caution()
        else:
            env.caution[:] = self.caution
        env.clib.sim_set_ctrl_refresh(env.handle)


# ---------------------------------------------------------------------- command-line flags
def add_config_args(p: argparse.ArgumentParser, mode_default: str | None = None) -> argparse.ArgumentParser:
    """Add named flags for every SimConfig setting to a parser (read back with :func:`config_from_args`).

    All flags default to None, which keeps the value from the GIGALOG_* environment variable (or the
    SimConfig default), so old invocations keep their behaviour.

    Args:
        p: Parser to extend (a new argument group is added).
        mode_default: Default of ``--mode``.

    Returns:
        ``p``.
    """
    g = p.add_argument_group("simulation settings (override the legacy GIGALOG_* environment variables)")
    g.add_argument(
        "--mode",
        default=mode_default,
        type=str,
        help="2d | 2.5d (also 0 | 1). 2.5D adds rack levels, mast height and overhead obstacles (default 2d)",
    )
    bool_flag = argparse.BooleanOptionalAction
    g.add_argument(
        "--shield",
        action=bool_flag,
        default=None,
        help="safety shield under the policy robots (legacy GIGALOG_SHIELD=1)",
    )
    g.add_argument(
        "--static-only",
        dest="static_only",
        action=bool_flag,
        default=None,
        help="no people/vehicle shield, rack/obstacle guard only (legacy GIGALOG_STATIC_ONLY=1)",
    )
    g.add_argument(
        "--assist",
        dest="assist_lift",
        action=bool_flag,
        default=None,
        help="2.5D load-handling assist finishes the lift to slot level (legacy GIGALOG_ASSIST=1)",
    )
    g.add_argument(
        "--dock",
        default=None,
        metavar="R,H",
        help="strict docking: radius in m and heading tolerance in rad, e.g. 0.35,0.15 "
        "(legacy GIGALOG_DOCK; default: lenient docking zone)",
    )
    g.add_argument(
        "--dock-pre",
        dest="dock_pre",
        action=bool_flag,
        default=None,
        help="strict docking target is the pre-dock pose on the station axis (legacy GIGALOG_DOCK_PRE=1)",
    )
    g.add_argument(
        "--dispatch",
        type=int,
        default=None,
        choices=(0, 1, 2),
        help="central order dispatch: 0 off, 1 Hungarian re-assignment, 2 greedy pool only (legacy GIGALOG_DISPATCH)",
    )
    g.add_argument(
        "--baseline-params",
        dest="baseline_params",
        default=None,
        metavar="JSON",
        help="tuned baseline parameters, e.g. results/tune/tuned_params.json (legacy GIGALOG_BLPARAMS)",
    )
    g.add_argument(
        "--ped-gov",
        dest="ped_gov",
        type=int,
        default=None,
        help="people speed governor for unshielded policy robots, 0 = off (legacy GIGALOG_PED_GOV)",
    )
    g.add_argument(
        "--ped-obs",
        dest="ped_obs",
        action=bool_flag,
        default=None,
        help="force the people-cap observation on/off (legacy GIGALOG_PED_OBS=1; default: from the checkpoint)",
    )
    g.add_argument(
        "--greedy",
        action=bool_flag,
        default=None,
        help="argmax motion/mast actions instead of sampling (legacy GIGALOG_GREEDY=1; default: sample, as trained)",
    )
    g.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="sampling temperature of the motion/mast heads; < 1 is closer to greedy (legacy GIGALOG_TEMP; "
        "default 1, as trained)",
    )
    g.add_argument(
        "--caution",
        type=caution_arg,
        default=None,
        metavar="C|LO,HI",
        help="caution of every robot (part of the observation; scales collision and people costs), or a range "
        "sampled per robot (legacy GIGALOG_CAUTION; default 0.5)",
    )
    g.add_argument(
        "--standoff",
        action=bool_flag,
        default=None,
        help="policy robots' make-way requests, standoff breaker and no-progress watchdog (legacy "
        "GIGALOG_STANDOFF; default on)",
    )
    g.add_argument(
        "--fault-split",
        dest="fault_split",
        action=bool_flag,
        default=None,
        help="robot-robot collisions: the robot that did not drive into the other pays 10%% of the collision "
        "cost (reward only; default off)",
    )
    g.add_argument(
        "--obs-v2",
        dest="obs_v2",
        action=bool_flag,
        default=None,
        help="experimental partner observation v2: neighbours at their footprint centre, slot 13 = edge gap "
        "(legacy GIGALOG_OBS2; default off; no released checkpoint was trained with it)",
    )
    g.add_argument(
        "--guard-twist",
        dest="guard_twist",
        action=bool_flag,
        default=None,
        help="exact guard v2: also predict neighbours that turn or handle a load, with a wider margin (default off)",
    )
    g.add_argument(
        "--layout",
        action="append",
        default=None,
        metavar="YAML",
        help="custom map layout (docs/LAYOUTS.md): a YAML file or procedural:<family>; repeat the flag or use "
        "commas for several, assigned to the maps round-robin (default: procedural maps)",
    )
    g.add_argument("--n-amr", dest="n_amr", type=int, default=None, help="AMRs per map (default 8)")
    g.add_argument("--n-fork", dest="n_fork", type=int, default=None, help="forklifts per map (default 5)")
    g.add_argument("--n-ped", dest="n_ped", type=int, default=None, help="pedestrians per map (default 4)")
    return p


CONFIG_ARG_NAMES = (
    "shield",
    "static_only",
    "assist_lift",
    "dock",
    "dock_pre",
    "dispatch",
    "baseline_params",
    "ped_gov",
    "ped_obs",
    "greedy",
    "temperature",
    "caution",
    "standoff",
    "fault_split",
    "obs_v2",
    "guard_twist",
    "layout",
    "n_amr",
    "n_fork",
    "n_ped",
)


def config_from_args(a: argparse.Namespace, base: SimConfig | None = None, **extra: Any) -> SimConfig:
    """Build a SimConfig from parsed :func:`add_config_args` flags.

    Args:
        a: Parsed arguments.
        base: Config whose values are kept for flags that were not given (default ``SimConfig.from_environ()``).
        **extra: Further field overrides, applied last.
    """
    cfg = base if base is not None else SimConfig.from_environ()
    ch = {k: getattr(a, k) for k in CONFIG_ARG_NAMES if getattr(a, k, None) is not None}
    if getattr(a, "mode", None) is not None:
        ch["mode"] = a.mode
    ch.update(extra)
    return cfg.replace(**ch)
