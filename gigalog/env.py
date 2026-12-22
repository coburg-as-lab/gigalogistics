"""Low-level Python binding of the GigaLogistics C core (ctypes, zero-copy numpy buffers).

The layout mirrors PufferLib's "ocean" envs: the C side writes observations, rewards and terminals
straight into numpy arrays owned by :class:`GigaLogEnv`, and reads actions from a numpy array. No data is
copied and no Python object is created per step.

Units used throughout: positions and distances in metres, headings in radians, time in simulation steps
of ``DT = 0.2`` s (an episode is ``EP_STEPS = 1200`` steps = 240 s).

Contents:
    build, lib: compile and load ``csrc/libgigalog.so``.
    GigaLogEnv: one batch of maps with a fixed fleet size.
    MultiEnv: several batches with different fleet sizes behind one agent axis (``train.py --fleet_mix``).
    metrics: per robot-hour rates from the summed C counters.
    Name tables: FAMILIES, FAM_NAMES, CTRL, EV_TYPES, COLL_WITH, ACT_NVEC, STAT_KEYS.
"""

from __future__ import annotations

import contextlib
import ctypes as C
import glob
import os
import shlex
import subprocess
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""Repository root (the C sources live in ``<ROOT>/csrc``)."""
CSRC = os.path.join(ROOT, "csrc")
LIB = os.path.join(CSRC, "libgigalog.so")
"""Default path of the compiled C core (override with the GIGALOG_LIB environment variable)."""

FAMILIES = {"hall": 0, "yard": 1, "site": 2}
"""Map family name -> C family id."""
FAM_NAMES = ["hall", "yard", "site"]
CTRL = {"policy": 0, "safety": 1, "dwb": 2, "fleet": 3, "fleet2": 4}
"""Controller name -> C controller code (0 = the learned policy, others = scripted baselines)."""
EV_TYPES = ["pick", "drop", "collision", "order", "handling_start"]
COLL_WITH = ["static", "agent", "ped", "overhead", "rack"]
ACT_NVEC = [5, 7, 3, 2]
"""Action space per robot: accel (5), steer (7), mast (3), interact (2)."""
_ACT_NVEC = np.array(ACT_NVEC, np.int64)
STAT_KEYS = [
    "orders",
    "picks",
    "coll",
    "coll_static",
    "coll_agent",
    "coll_ped",
    "coll_ovh",
    "coll_rack",
    "pedviol",
    "stuck",
    "robsteps",
    "highload",
    "reward",
    "mindped_sum",
    "mindped_n",
    "episodes",
    "fork_orders",
    "fork_steps",
    "shield",
]
"""Episode counters returned by ``sim_stats``, in C order (summed over every map of a batch)."""
MAX_AGENTS = 64
"""Most agents (robots + people) one map can hold (``MAX_AG`` in csrc/core/types.h)."""
DT = 0.2
"""Simulation time step in seconds."""
EP_STEPS = 1200
"""Steps per episode (240 s); every map is truncated and regenerated in place after this many steps."""

# Sizes of the scratch arrays the C core fills in sim_frame / sim_events / sim_map.
_FRAME_COLS = 13
_MAX_EVENTS = 4096
_MAP_BUF_LEN = 20000
_MAX_ST = 160  # MAX_ST in csrc/core/types.h

# ---------------------------------------------------------------------- ctypes signatures
_P = C.c_void_p
# name -> (argtypes, restype). Every exported function the Python side calls is declared here, so ctypes
# converts Python ints/floats to the right C types and never truncates the Sim* handle to an int.
_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    # lifecycle
    "sim_create": ([C.c_int] * 6 + [C.c_uint] + [_P] * 6, _P),
    "sim_free": ([_P], None),
    "sim_reset": ([_P], None),
    "sim_reset_env": ([_P, C.c_int, C.c_uint, C.c_int], None),
    "sim_step": ([_P], None),
    "sim_obs_dim": ([], C.c_int),
    # per-robot buffers, reward and counters
    "sim_set_ctrl_refresh": ([_P], None),
    "sim_set_weights": ([_P, _P], None),
    "sim_stats": ([_P, _P, C.c_int], None),
    # shield, docking, people stream and dispatch options
    "sim_set_assist_lift": ([_P, C.c_int], None),
    "sim_set_fixbuf": ([_P, _P], None),
    "sim_set_dock": ([_P, C.c_float, C.c_float], None),
    "sim_set_dock_shape": ([_P, C.c_float], None),
    "sim_set_dock_pre": ([_P, C.c_int], None),
    "sim_set_dock_spawn": ([_P, C.c_float], None),
    "sim_set_dock_disc": ([_P, C.c_float, C.c_float], None),
    "sim_set_shield": ([_P, C.c_int, C.c_float], None),
    "sim_set_shield_p": ([_P, C.c_float], None),
    "sim_set_keep_static": ([_P, C.c_int], None),
    "sim_set_pv_stop": ([_P, C.c_float], None),
    "sim_set_ped_gov": ([_P, C.c_int, C.c_float], None),
    "sim_set_people": ([_P, C.c_float, C.c_int], None),
    "sim_set_widle": ([_P, C.c_float], None),
    "sim_set_dispatch": ([_P, C.c_int], None),
    # tuned baseline parameters (process-global in C)
    "sim_set_blparams": ([_P, C.c_int, _P, C.c_int], None),
    "sim_reset_blparams": ([], None),
    "sim_n_blparams": ([], C.c_int),
    # replay export
    "sim_set_record": ([_P, C.c_int, C.c_int], None),
    "sim_env_t": ([_P, C.c_int], C.c_int),
    "sim_frame": ([_P, C.c_int, _P], C.c_int),
    "sim_events": ([_P, C.c_int, _P, _P, C.c_int], C.c_int),
    "sim_map": ([_P, C.c_int, _P, C.c_int], C.c_int),
}
# Absent from library snapshots built before the setter existed (train.py runs keep a private copy).
_OPTIONAL_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    "sim_set_standoff": ([_P, C.c_int], None),
    "sim_set_threads": ([C.c_int], None),
    "sim_set_fault_split": ([_P, C.c_int], None),
    "sim_set_obs_v2": ([_P, C.c_int], None),
    "sim_set_guard_twist": ([_P, C.c_int], None),
    "sim_set_virt_prot": ([_P, C.c_int], None),
    "sim_set_obs_motion": ([_P, _P], None),
    "sim_obs_motion_dim": ([], C.c_int),
    "sim_set_w_touch": ([_P, C.c_float], None),
    "sim_set_coll_disc": ([_P, C.c_float], None),
    "sim_set_layout": ([_P, C.c_int, _P, C.c_int], C.c_int),
    "sim_map_layout": ([_P, C.c_int, _P, C.c_int], C.c_int),
    "sim_station_lists": ([_P, C.c_int, _P, _P, _P], C.c_int),
}


def _c_sources() -> list[str]:
    """Every C source and header under csrc/ (gigalog.c is a unity build that includes the others)."""
    return sorted(glob.glob(os.path.join(CSRC, "**", "*.[ch]"), recursive=True))


DEFAULT_CFLAGS = ("-O3", "-march=native")
"""Optimisation flags of the default build. The published numbers come from it; other flags (another
``-march``) give a portable library but different floating-point results."""


def cflags(march: str | None = None) -> list[str]:
    """Optimisation flags for :func:`build`.

    Args:
        march: Target CPU for ``-march=`` (e.g. ``x86-64-v3`` for a library that runs on other machines).
            Takes precedence over ``$GIGALOG_CFLAGS``.

    Returns:
        ``["-O3", "-march=<march>"]`` if ``march`` is given, else the whitespace-split ``$GIGALOG_CFLAGS`` if
        that is set and not empty, else :data:`DEFAULT_CFLAGS`.
    """
    if march:
        return ["-O3", f"-march={march}"]
    env = os.environ.get("GIGALOG_CFLAGS", "").strip()
    return shlex.split(env) if env else list(DEFAULT_CFLAGS)


def _flags_stamp() -> str:
    """File next to the library that records the flags it was built with (absent = default flags)."""
    return LIB + ".cflags"


def _built_flags() -> list[str]:
    try:
        with open(_flags_stamp()) as f:
            return shlex.split(f.read())
    except OSError:
        return list(DEFAULT_CFLAGS)


def build(force: bool = False, march: str | None = None) -> None:
    """Compile ``csrc/gigalog.c`` into ``csrc/libgigalog.so`` with gcc and OpenMP.

    The build is skipped when the library is newer than every C source and header under csrc/ and was built
    with the same flags, unless ``force``. The library is written to a temporary file and renamed into
    place, so running processes keep their mapped copy.

    The default flags are ``-O3 -march=native`` (:data:`DEFAULT_CFLAGS`): fastest, but the library may not
    run on another CPU (``Illegal instruction``) and results are only bit-identical on the same CPU and
    compiler. ``march`` or ``$GIGALOG_CFLAGS`` (see :func:`cflags`) replace them, e.g. for a library that a
    run folder snapshot can carry to other machines.

    Args:
        force: Rebuild even if the library is up to date.
        march: Target CPU for ``-march=`` instead of ``native``.

    Raises:
        subprocess.CalledProcessError: The compiler failed.
    """
    flags = cflags(march)
    srcs = _c_sources()
    if (
        not force
        and os.path.exists(LIB)
        and os.path.getmtime(LIB) > max(os.path.getmtime(s) for s in srcs)
        and _built_flags() == flags
    ):
        return
    tmp = f"{LIB}.tmp{os.getpid()}"
    subprocess.check_call(
        ["gcc", *flags, "-fopenmp", "-shared", "-fPIC", "-o", tmp, os.path.join(CSRC, "gigalog.c"), "-lm"]
    )
    os.replace(tmp, LIB)
    if flags == list(DEFAULT_CFLAGS):
        with contextlib.suppress(FileNotFoundError):
            os.remove(_flags_stamp())
    else:
        with open(_flags_stamp(), "w") as f:
            f.write(shlex.join(flags) + "\n")


_lib: C.CDLL | None = None
_lib_path: str | None = None  # absolute path of the loaded library


def _declare(clib: C.CDLL, signatures: Mapping[str, tuple[list[Any], Any]]) -> None:
    for name, (argtypes, restype) in signatures.items():
        fn = getattr(clib, name)
        fn.argtypes = argtypes
        fn.restype = restype


def lib(path: str | None = None) -> C.CDLL:
    """Load the C core once per process and declare the ctypes signatures.

    The library is built first (see :func:`build`) only when the default :data:`LIB` is loaded; an explicit
    ``path`` or ``$GIGALOG_LIB`` naming another file is loaded as it is. A process can load only one
    library: later calls return the same handle, and if they ask for a different file (``path`` or
    ``$GIGALOG_LIB``), a RuntimeWarning says that it is ignored.

    Args:
        path: Library file to load. Defaults to ``$GIGALOG_LIB`` or :data:`LIB`. ``gigalog.train`` points
            GIGALOG_LIB at a snapshot copy in the run folder, so rebuilding the sources does not affect a
            running job.

    Returns:
        The loaded ``ctypes.CDLL``.
    """
    global _lib, _lib_path
    want = os.path.abspath(path or os.environ.get("GIGALOG_LIB") or LIB)
    if _lib is None:
        if want == os.path.abspath(LIB):
            build()
        clib = C.CDLL(want)
        _declare(clib, _SIGNATURES)
        _declare(clib, {k: v for k, v in _OPTIONAL_SIGNATURES.items() if hasattr(clib, k)})
        _lib, _lib_path = clib, want
    elif want != _lib_path:
        warnings.warn(
            f"gigalog: the C library {_lib_path} is already loaded in this process; ignoring {want} "
            "(a process can load only one; start a new process to use another)",
            RuntimeWarning,
            stacklevel=2,
        )
    return _lib


def check_actions(actions: np.ndarray) -> None:
    """Check that every action lies in ``[0, nvec)`` of its head (:data:`ACT_NVEC`).

    The C core indexes its accel / steer tables with the action values, so an out-of-range value would be
    an out-of-bounds read there.

    Args:
        actions: Integer actions whose last axis has the 4 heads (accel, steer, mast, interact).

    Raises:
        ValueError: The last axis is not 4 long, or a value is outside its head's range.
    """
    a = np.asarray(actions)
    if a.ndim == 0 or a.shape[-1] != len(ACT_NVEC):
        raise ValueError(f"actions must have {len(ACT_NVEC)} heads in the last axis, got shape {a.shape}")
    bad = (a < 0) | (a >= _ACT_NVEC)
    if bad.any():
        idx = tuple(int(i) for i in np.argwhere(bad)[0])
        raise ValueError(
            f"action {int(a[idx])} at index {idx} is out of range: head {idx[-1]} takes 0..{ACT_NVEC[idx[-1]] - 1}"
            f" (heads accel, steer, mast, interact have {ACT_NVEC} choices)"
        )


def family_mask(families: Sequence[str]) -> int:
    """Bit mask of map families for ``sim_create`` (bit 0 hall, 1 yard, 2 site); duplicates count once.

    Raises:
        ValueError: ``families`` is empty (the C core would draw from an empty set).
        KeyError: A name is not in :data:`FAMILIES`.
    """
    if isinstance(families, str):
        families = [families]
    mask = 0
    for f in families:
        mask |= 1 << FAMILIES[f]
    if not mask:
        raise ValueError("families must name at least one map family (hall, yard, site)")
    return mask


def check_counts(n_amr: int, n_fork: int, n_ped: int) -> None:
    """Check the per-map agent counts the C core accepts.

    Raises:
        ValueError: A count is negative, or robots and people together exceed :data:`MAX_AGENTS`.
    """
    for name, n in (("n_amr", n_amr), ("n_fork", n_fork), ("n_ped", n_ped)):
        if n < 0:
            raise ValueError(f"{name} must be >= 0, got {n}")
    if n_amr + n_fork + n_ped > MAX_AGENTS:
        raise ValueError(
            f"at most {MAX_AGENTS} agents per map (robots + people), got {n_amr} + {n_fork} + {n_ped} = "
            f"{n_amr + n_fork + n_ped}"
        )


def set_threads(n: int) -> bool:
    """Set the number of OpenMP threads of the C core for this process (``omp_set_num_threads``).

    Unlike ``OMP_NUM_THREADS``, which OpenMP reads only once per process, this takes effect for the next
    :meth:`GigaLogEnv.step` and does not leak into child processes. The thread count does not change the
    results (maps are independent).

    Args:
        n: Threads, at least 1.

    Returns:
        True if it was applied; False if the loaded library predates ``sim_set_threads`` (old snapshot), in
        which case only ``OMP_NUM_THREADS`` before the first load decides the thread count.

    Raises:
        ValueError: ``n`` < 1.
    """
    if int(n) < 1:
        raise ValueError(f"threads must be >= 1, got {n}")
    clib = lib()
    if not hasattr(clib, "sim_set_threads"):
        return False
    clib.sim_set_threads(int(n))
    return True


def ptr(a: np.ndarray) -> C.c_void_p:
    """Return a ctypes ``void*`` to a numpy array's data (zero-copy; the array must stay alive)."""
    return a.ctypes.data_as(C.c_void_p)


class GigaLogEnv:
    """A batch of ``n_envs`` maps, each with ``n_amr`` AMRs, ``n_fork`` forklifts and ``n_ped`` people.

    Robots of all maps share one flat agent axis of length ``num_agents = n_envs * (n_amr + n_fork)``;
    within a map the AMRs come first, then the forklifts. People are scripted inside C and are not agents.

    The numpy buffers are bound to the C batch at creation and updated in place by :meth:`step`.
    Methods that take a map ``index`` raise IndexError outside ``0..n_envs-1`` (the C API does not check).

    Attributes:
        obs: ``(num_agents, obs_dim)`` float32 observations.
        actions: ``(num_agents, 4)`` int32 actions, see :data:`ACT_NVEC`.
        rewards: ``(num_agents,)`` float32 rewards of the last step.
        terminals: ``(num_agents,)`` uint8, 1 on the step a map reaches :data:`EP_STEPS`. The map is then
            regenerated in place, so ``obs`` already holds the next episode's first observation.
        ctrl: ``(num_agents,)`` int8 controller code per robot (:data:`CTRL`). After changing it in place,
            call :meth:`set_ctrl` or ``clib.sim_set_ctrl_refresh(handle)``.
        caution: ``(num_agents,)`` float32 caution in [0, 1]. It scales the safety penalties and is part of
            the observation.
        fix: ``(num_agents,)`` int32 shield-distillation labels, only after :meth:`enable_fix`.
        clib: The loaded C library (old name ``L``).
        handle: Opaque ``Sim*`` of this batch (old name ``h``); None after :meth:`close`.
        robots_per_env: ``n_amr + n_fork`` (old name ``nrob``).
        agent_types: ``"amr"`` / ``"forklift"`` per agent.
        is_forklift: Boolean forklift mask per agent (old name ``is_fork``).
    """

    def __init__(
        self,
        n_envs: int = 64,
        mode: int = 0,
        families: Sequence[str] = ("hall", "yard", "site"),
        n_amr: int = 8,
        n_fork: int = 5,
        n_ped: int = 4,
        seed: int = 0,
        ctrl: str | npt.ArrayLike = "policy",
        caution: Sequence[float] = (0.0, 1.0),
        threads: int | None = None,
    ) -> None:
        """Create the C batch and its buffers.

        Args:
            n_envs: Maps simulated in parallel.
            mode: 0 = 2D, 1 = 2.5D (rack levels, mast height, overhead obstacles).
            families: Map families to draw from (``hall``, ``yard``, ``site``).
            n_amr: AMRs per map.
            n_fork: Forklifts per map.
            n_ped: Pedestrians per map.
            seed: Seed of the per-map RNG streams (maps are generated from it at creation and on auto-reset)
                and of the caution sampler.
            ctrl: Controller name for every robot, or an array of codes (see :meth:`set_ctrl`).
            caution: ``(lo, hi)`` range the per-robot caution is drawn from.
            threads: If given, sets ``OMP_NUM_THREADS`` before the library is loaded. OpenMP reads it once
                per process, so only the first batch of a process decides the thread count. Call
                :func:`set_threads` to change it later (with a library that has ``sim_set_threads``).

        Raises:
            ValueError: ``families`` is empty, a count is negative, more than :data:`MAX_AGENTS` agents per
                map, or an invalid controller code; also if the C core refuses to create the batch.
            KeyError: An unknown family or controller name.
        """
        check_counts(n_amr, n_fork, n_ped)
        mask = family_mask(families)
        if threads:
            os.environ["OMP_NUM_THREADS"] = str(threads)
        self.clib = lib()
        self.n_envs, self.mode = n_envs, mode
        self.robots_per_env = n_amr + n_fork
        self.n_amr, self.n_fork, self.n_ped = n_amr, n_fork, n_ped
        self.num_agents = n_envs * self.robots_per_env
        self.obs_dim: int = self.clib.sim_obs_dim()
        self.obs = np.zeros((self.num_agents, self.obs_dim), np.float32)
        self.actions = np.zeros((self.num_agents, 4), np.int32)
        self.rewards = np.zeros(self.num_agents, np.float32)
        self.terminals = np.zeros(self.num_agents, np.uint8)
        self.ctrl = np.zeros(self.num_agents, np.int8)
        self.caution = np.zeros(self.num_agents, np.float32)
        self.rng = np.random.default_rng(seed)
        self.caution_range = caution
        self.set_ctrl(ctrl)
        self.sample_caution()
        self.handle = self.clib.sim_create(
            n_envs,
            mode,
            mask,
            n_amr,
            n_fork,
            n_ped,
            seed,
            ptr(self.obs),
            ptr(self.actions),
            ptr(self.rewards),
            ptr(self.terminals),
            ptr(self.ctrl),
            ptr(self.caution),
        )
        if not self.handle:
            raise ValueError(
                f"the C core could not create the batch (n_envs={n_envs}, n_amr={n_amr}, n_fork={n_fork}, "
                f"n_ped={n_ped}); see its message on stderr"
            )
        self.layouts: list[Any] = [None] * n_envs
        """Per map: its :class:`gigalog.layout.Layout`, a pinned procedural family, or None (:meth:`set_layout`)."""
        self.agent_types = np.array((["amr"] * n_amr + ["forklift"] * n_fork) * n_envs)
        self.is_forklift = np.array(([0] * n_amr + [1] * n_fork) * n_envs, bool)

    # Short historical names, kept because scripts and tests use them.
    @property
    def L(self) -> C.CDLL:
        """Old name of :attr:`clib`."""
        return self.clib

    @property
    def h(self) -> Any:
        """Old name of :attr:`handle`."""
        return self.handle

    @property
    def nrob(self) -> int:
        """Old name of :attr:`robots_per_env`."""
        return self.robots_per_env

    @property
    def is_fork(self) -> np.ndarray:
        """Old name of :attr:`is_forklift`."""
        return self.is_forklift

    def _refresh_ctrl(self) -> None:
        # Before sim_create there is nothing to refresh: sim_create reads the buffers itself.
        if hasattr(self, "handle"):
            self.clib.sim_set_ctrl_refresh(self.handle)

    # ------------------------------------------------------------------ controllers and caution
    def set_ctrl(self, ctrl: str | npt.ArrayLike) -> None:
        """Set the controller of every robot and push it to the C side.

        Args:
            ctrl: A controller name from :data:`CTRL` for all robots, or an array of ``num_agents`` codes.

        Raises:
            KeyError: An unknown controller name.
            ValueError: A code is not one of the :data:`CTRL` values (the buffer is left unchanged).
        """
        if isinstance(ctrl, str):
            self.ctrl[:] = CTRL[ctrl]
        else:
            new = np.empty_like(self.ctrl)
            new[:] = ctrl  # the int8 codes the C core would read
            bad = (new < 0) | (new >= len(CTRL))
            if bad.any():
                raise ValueError(f"controller codes must be in 0..{len(CTRL) - 1} ({CTRL}), got {new[bad][0]}")
            self.ctrl[:] = new
        self._refresh_ctrl()

    def sample_caution(self) -> None:
        """Draw a new caution value per robot from ``caution_range`` (uses this env's numpy RNG)."""
        lo, hi = self.caution_range
        self.caution[:] = self.rng.uniform(lo, hi, self.num_agents).astype(np.float32)
        self._refresh_ctrl()

    # ------------------------------------------------------------------ reward and options
    def set_weights(
        self,
        coll: float = 1.0,
        ped: float = 0.02,
        prog: float = 0.05,
        pick: float = 1.0,
        drop: float = 2.0,
        time: float = 0.002,
        high: float = 0.03,
    ) -> None:
        """Set the reward weights for every map.

        Args:
            coll: Penalty per collision.
            ped: Penalty per step driving fast near a person.
            prog: Weight of the route-progress shaping term.
            pick: Reward per pick.
            drop: Reward per drop (order completed).
            time: Penalty per step.
            high: Penalty per step driving with a raised load.
        """
        w = np.array([coll, ped, prog, pick, drop, time, high], np.float32)
        self.clib.sim_set_weights(self.handle, ptr(w))

    def set_widle(self, weight: float) -> None:
        """Penalty per step for a robot standing still en route with nobody within 3 m."""
        self.clib.sim_set_widle(self.handle, C.c_float(weight))

    def set_assist_lift(self, on: bool = True) -> None:
        """2.5D: the load-handling assist finishes the lift to slot level."""
        self.clib.sim_set_assist_lift(self.handle, int(on))

    def set_dispatch(self, on: int | bool = True) -> None:
        """Order dispatch for all robots: 0 off, 1 central pool + Hungarian re-assignment, 2 greedy pool only.

        Call it before :meth:`reset_env`, so the first orders already come from the pool.
        """
        self.clib.sim_set_dispatch(self.handle, int(on))

    def set_standoff(self, on: bool = True) -> None:
        """Enable the policy robots' make-way requests (standoff breaker and blocked handling) and no-progress watchdog.

        The C default is read from ``GIGALOG_STANDOFF`` (1 if unset) at creation; this overrides it for every
        map of the batch.

        Raises:
            RuntimeError: The loaded library predates ``sim_set_standoff``.
        """
        if not hasattr(self.clib, "sim_set_standoff"):
            raise RuntimeError(
                "loaded C library has no sim_set_standoff (old snapshot?); rebuild with gigalog.env.build()"
            )
        self.clib.sim_set_standoff(self.handle, int(on))

    def set_blparams(self, ctrl: str | int, values: Mapping[str, float] | Sequence[float]) -> None:
        """Set the tuned parameters of one scripted baseline.

        Side effect: the parameters are process-global in the C core (one row per controller), so they
        apply to every batch in this process, not just this one.

        Args:
            ctrl: Baseline name (``safety``, ``dwb``, ``fleet``, ``fleet2``) or its code.
            values: Dict of parameter name -> value (others keep their defaults), or the full vector in
                :data:`gigalog.blparams.NAMES` order.
        """
        from .blparams import to_vector

        v = np.asarray(to_vector(values, ctrl), np.float32)
        self.clib.sim_set_blparams(self.handle, CTRL[ctrl] if isinstance(ctrl, str) else int(ctrl), ptr(v), len(v))

    def reset_blparams(self) -> None:
        """Restore the default baseline parameters of every controller (process-global)."""
        self.clib.sim_reset_blparams()

    def enable_fix(self) -> None:
        """Allocate :attr:`fix` and let the C core write the shield-distillation labels into it.

        After each step, ``fix[k]`` is the strongest accel command the shield allowed robot ``k``, or -1 if
        the shield did not intervene.
        """
        self.fix = np.full(self.num_agents, -1, np.int32)
        self.clib.sim_set_fixbuf(self.handle, ptr(self.fix))

    def set_dock(self, radius: float = 0.0, heading_tol: float = 3.2) -> None:
        """Strict docking: position tolerance in m (0 = lenient docking zone) and heading tolerance in rad."""
        self.clib.sim_set_dock(self.handle, C.c_float(radius), C.c_float(heading_tol))

    def set_people(self, w_pv: float = 0.0, ped_obs: bool = False) -> None:
        """People-stream options (both off by default).

        Args:
            w_pv: Cost per m/s driven above the predicted people speed cap.
            ped_obs: Put the predicted people speed cap into ego observation slot 15.
        """
        self.clib.sim_set_people(self.handle, float(w_pv), int(ped_obs))

    def set_pv_stop(self, gain: float = 0.0) -> None:
        """People stream: with ``w_pv``, also charge ``gain`` x speed for moving toward a person in the stop zone."""
        self.clib.sim_set_pv_stop(self.handle, float(gain))

    def set_ped_gov(self, on: int | bool = True, prob: float = 1.0) -> None:
        """People speed governor for robots driving without the shield.

        Args:
            on: Enable the governor.
            prob: Fraction of those robots that get it (governor dropout during training).
        """
        self.clib.sim_set_ped_gov(self.handle, int(on), float(prob))

    def set_keep_static(self, on: bool = True) -> None:
        """Robots without the shield keep the rack/obstacle guard (and its exact one-step check)."""
        self.clib.sim_set_keep_static(self.handle, int(on))

    def set_fault_split(self, on: bool = True) -> None:
        """Split the cost of a robot-robot collision by fault.

        The robot that did not drive into the other one pays 10% of the collision cost; if neither moved
        toward the other, both pay in full. Only the reward changes (the collision still counts).

        Raises:
            RuntimeError: The loaded library predates ``sim_set_fault_split``.
        """
        if not hasattr(self.clib, "sim_set_fault_split"):
            raise RuntimeError(
                "loaded C library has no sim_set_fault_split (old snapshot?); rebuild with gigalog.env.build()"
            )
        self.clib.sim_set_fault_split(self.handle, int(on))

    def set_coll_disc(self, discount: float) -> None:
        """Discount (0-1) of the collision cost on every step of a contact after its first (training, default 0).

        Without it a wedged pair pays the full cost on every step; returns of minus several hundred then
        dominate the value loss and the advantage scale.
        """
        self.clib.sim_set_coll_disc(self.handle, float(discount))

    def set_w_touch(self, weight: float) -> None:
        """Cost per step (x (0.5 + caution)) of an unshielded robot that is about to touch another agent.

        Charged when the exact guard would have stopped the robot's command, whatever its speed (training,
        default 0 = off). Use it with ``set_guard_twist``, whose prediction covers practically every contact.
        """
        self.clib.sim_set_w_touch(self.handle, float(weight))

    def set_obs_motion(self) -> None:
        """Add the partner motion block to the observation (off by default; cannot be switched off again).

        ``obs`` becomes a new, wider array: 8 more values per partner slot after the base observation (gap
        now and predicted 0.4 / 1 / 2 s ahead, true velocity, turn rate, handling; docs/SIM_RULES.md). A
        checkpoint trained with it switches it on through :meth:`SimConfig.apply`.
        """
        if self.obs_dim != self.clib.sim_obs_dim():
            return
        self.obs_dim += self.clib.sim_obs_motion_dim()
        self.obs = np.zeros((self.num_agents, self.obs_dim), np.float32)
        self.clib.sim_set_obs_motion(self.handle, ptr(self.obs))

    def set_virt_prot(self, on: bool = True) -> None:
        """Virtual shield cost (training, unshielded robots) without the warning field's speed cap (default off).

        Unshielded robots then pay only for commands that the protective field, the people caps or the exact
        guard would have stopped, not for driving faster than the cap near other vehicles.
        """
        self.clib.sim_set_virt_prot(self.handle, int(on))

    def set_guard_twist(self, on: bool = True) -> None:
        """Exact guard v2 (default off): predict other agents with their full last motion.

        The guard then also sees neighbours that turn on the spot or swing round during load handling, and
        keeps 8 cm instead of 5 cm of margin. Applies wherever the exact guard runs (shielded policy robots,
        baselines with the shield, scripted moves).

        Raises:
            RuntimeError: The loaded library predates ``sim_set_guard_twist``.
        """
        if not hasattr(self.clib, "sim_set_guard_twist"):
            raise RuntimeError(
                "loaded C library has no sim_set_guard_twist (old snapshot?); rebuild with gigalog.env.build()"
            )
        self.clib.sim_set_guard_twist(self.handle, int(on))

    def set_obs_v2(self, on: bool = True) -> None:
        """Experimental partner observation v2 (default off; overrides ``GIGALOG_OBS2``).

        Neighbours are observed at the centre of their footprint (forks and load included) and partner slot 13
        holds the edge-to-edge gap (m, capped at 5, divided by 5) instead of the centre distance. No released
        checkpoint was trained with it.

        Raises:
            RuntimeError: The loaded library predates ``sim_set_obs_v2``.
        """
        if not hasattr(self.clib, "sim_set_obs_v2"):
            raise RuntimeError(
                "loaded C library has no sim_set_obs_v2 (old snapshot?); rebuild with gigalog.env.build()"
            )
        self.clib.sim_set_obs_v2(self.handle, int(on))

    def set_dock_disc(self, weight: float, radius: float = 2.5) -> None:
        """Scale the shield cost by ``weight`` for forklifts within ``radius`` m of their station."""
        self.clib.sim_set_dock_disc(self.handle, C.c_float(weight), C.c_float(radius))

    def set_dock_shape(self, weight: float = 0.0) -> None:
        """Strict docking: weight of the lateral/approach shaping term (0 = off)."""
        self.clib.sim_set_dock_shape(self.handle, C.c_float(weight))

    def set_dock_pre(self, on: bool = True) -> None:
        """Strict docking target is the pre-dock pose on the station axis (the assist inserts straight)."""
        self.clib.sim_set_dock_pre(self.handle, int(on))

    def set_dock_spawn(self, prob: float = 0.0) -> None:
        """Training: probability that a forklift starts an episode 1.5-7 m from its pick station."""
        self.clib.sim_set_dock_spawn(self.handle, C.c_float(prob))

    def set_shield_p(self, prob: float) -> None:
        """Fraction of policy robots that drive with the shield (shield dropout)."""
        self.clib.sim_set_shield_p(self.handle, C.c_float(prob))

    def set_shield(self, on: bool = True, weight: float = 0.05) -> None:
        """Safety shield under the policy robots, and the reward cost per shield intervention."""
        self.clib.sim_set_shield(self.handle, int(on), C.c_float(weight))

    # ------------------------------------------------------------------ stepping
    def reset(self) -> np.ndarray:
        """Regenerate every map from its own RNG stream and return :attr:`obs` (the live buffer)."""
        self.clib.sim_reset(self.handle)
        return self.obs

    def _check_index(self, index: int) -> int:
        """Return ``index`` as an int after checking it names a map of this batch (the C API does not)."""
        i = int(index)
        if not 0 <= i < self.n_envs:
            raise IndexError(f"map index {index} out of range for a batch of {self.n_envs} maps")
        return i

    def reset_env(self, index: int, seed: int, family: str | int) -> None:
        """Regenerate map ``index`` from ``seed`` and ``family`` (name or id); used for held-out maps.

        Raises:
            IndexError: ``index`` is not in ``0..n_envs-1``.
            KeyError: Unknown family name.
            ValueError: Family id not in ``0..2``.
        """
        i = self._check_index(index)
        fam = FAMILIES[family] if isinstance(family, str) else int(family)
        if not 0 <= fam < len(FAM_NAMES):
            raise ValueError(f"family id must be in 0..{len(FAM_NAMES) - 1} ({FAMILIES}), got {family}")
        lay = self.layouts[i]
        if lay is not None:  # a map with a layout keeps its layout's family
            fam = FAMILIES[lay] if isinstance(lay, str) else lay.family_id
        self.clib.sim_reset_env(self.handle, i, seed, fam)

    # ------------------------------------------------------------------ custom layouts (gigalog/layout.py)
    def _need(self, name: str) -> None:
        if not hasattr(self.clib, name):
            raise RuntimeError(f"loaded C library has no {name} (old snapshot?); rebuild with gigalog.env.build()")

    def set_layout(self, layout: Any, index: int = -1) -> None:
        """Give map ``index`` (-1: every map) a custom layout; it is built at the map's next reset.

        Args:
            layout: A :class:`gigalog.layout.Layout`, a YAML path, ``"procedural:<family>"`` (procedural maps
                of that family only) or None (procedural maps from ``families`` again).
            index: Map index, or -1 for all maps.

        Raises:
            gigalog.layout.LayoutError: The file is invalid, or its ``fleet`` differs from this batch's counts.
            IndexError: ``index`` is not -1 and not a map of this batch.
            RuntimeError: The loaded library predates layouts.
        """
        from .layout import Layout, LayoutError, entry_family, load_layout, procedural_buffer

        self._need("sim_set_layout")
        targets = range(self.n_envs) if int(index) == -1 else [self._check_index(index)]
        entry: Any = None
        buf = None
        if isinstance(layout, str) and entry_family(layout):
            entry = entry_family(layout)
        elif isinstance(layout, str) and layout in FAMILIES:
            entry = layout
        elif layout is not None:
            entry = load_layout(layout)
        if isinstance(entry, Layout):
            have = {"amr": self.n_amr, "forklift": self.n_fork, "person": self.n_ped}
            if entry.fleet is not None and entry.fleet != have:
                raise LayoutError(
                    f"layout {entry.name!r} asks for fleet {entry.fleet} but this batch has {have}; create the env "
                    "with the layout's counts (SimConfig takes them from the layout)"
                )
            buf = np.ascontiguousarray(entry.buffer, np.float32)
        elif entry is not None:
            buf = procedural_buffer(entry)
        for i in targets:
            rc = self.clib.sim_set_layout(
                self.handle, i, None if buf is None else ptr(buf), 0 if buf is None else len(buf)
            )
            if rc:
                raise LayoutError(f"the C core rejected the layout buffer (code {rc}, see csrc/core/layout.h)")
            self.layouts[i] = entry

    def set_layouts(self, entries: Sequence[Any]) -> None:
        """Assign layout entries to the maps round-robin: map ``i`` gets ``entries[i % len(entries)]``.

        Each entry is anything :meth:`set_layout` takes. Parsed once per distinct entry.
        """
        from .layout import load_layout

        if not entries:
            raise ValueError("set_layouts needs at least one entry")
        loaded = [
            e
            if (e is None or (isinstance(e, str) and (e.startswith("procedural:") or e in FAMILIES)))
            else load_layout(e)
            for e in entries
        ]
        for i in range(self.n_envs):
            self.set_layout(loaded[i % len(loaded)], i)

    def map_layout(self, index: int) -> np.ndarray:
        """Current map of ``index`` as a layout buffer (csrc/core/layout.h format; for export to YAML)."""
        self._need("sim_map_layout")
        i = self._check_index(index)
        n = self.clib.sim_map_layout(self.handle, i, None, 0)
        buf = np.zeros(n, np.float32)
        self.clib.sim_map_layout(self.handle, i, ptr(buf), n)
        return buf

    def station_lists(self, index: int) -> tuple[list[int], list[int]]:
        """Indices of the stations AMRs and forklifts can serve on map ``index`` (after the build checks)."""
        self._need("sim_station_lists")
        amr, fork, n = (np.zeros(_MAX_ST, np.int32) for _ in range(3))
        self.clib.sim_station_lists(self.handle, self._check_index(index), ptr(amr), ptr(fork), ptr(n))
        return amr[: n[0]].tolist(), fork[: n[1]].tolist()

    def step(self, actions: npt.ArrayLike | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance every map by one step (0.2 s).

        Args:
            actions: ``(num_agents, 4)`` ints, copied into :attr:`actions`; or None to keep the previous
                actions (robots driven by a baseline ignore them). Every value must lie in ``[0, nvec)`` of
                its head (:data:`ACT_NVEC`).

        Returns:
            The live ``(obs, rewards, terminals)`` buffers (not copies).

        Raises:
            ValueError: An action is out of range (the buffer and the simulation are left unchanged).
        """
        if actions is not None:
            new = np.empty_like(self.actions)
            new[:] = actions  # the int32 values the C core would read
            check_actions(new)
            self.actions[:] = new
        self.clib.sim_step(self.handle)
        return self.obs, self.rewards, self.terminals

    def stats(self, clear: bool = True) -> dict[str, float]:
        """Episode counters summed over all maps (keys :data:`STAT_KEYS`); :func:`metrics` turns them into rates.

        Args:
            clear: Reset the counters after reading them.
        """
        out = np.zeros(len(STAT_KEYS), np.float64)
        self.clib.sim_stats(self.handle, ptr(out), int(clear))
        return dict(zip(STAT_KEYS, out.tolist(), strict=True))

    # ------------------------------------------------------------------ replay export
    def set_record(self, index: int, on: bool = True) -> None:
        """Start (or stop) recording events for map ``index``; clears its event log."""
        self.clib.sim_set_record(self.handle, self._check_index(index), int(on))

    def env_t(self, index: int) -> int:
        """Steps taken in map ``index``'s current episode."""
        return self.clib.sim_env_t(self.handle, self._check_index(index))

    def frame(self, index: int) -> np.ndarray:
        """Current state of every robot and person of map ``index``.

        Returns:
            ``(robots_per_env + n_ped, 13)`` float32, one row per agent in the replay frame layout
            (docs/REPLAY_SCHEMA.md).
        """
        out = np.zeros((self.robots_per_env + self.n_ped, _FRAME_COLS), np.float32)
        self.clib.sim_frame(self.handle, self._check_index(index), ptr(out))
        return out

    def events(self, index: int) -> list[dict[str, Any]]:
        """Drain the recorded events of map ``index`` as replay-schema dicts.

        Each event has ``t`` (step), ``type`` (:data:`EV_TYPES`), ``agent`` and the position ``x, y, z`` in
        metres. Collisions add ``with`` (:data:`COLL_WITH`); picks, drops and handling starts add
        ``station``; orders add ``pick_station`` and ``drop_station``.
        """
        ints = np.zeros((_MAX_EVENTS, 6), np.int32)
        floats = np.zeros((_MAX_EVENTS, 3), np.float32)
        n = self.clib.sim_events(self.handle, self._check_index(index), ptr(ints), ptr(floats), _MAX_EVENTS)
        evs = []
        for k in range(n):
            t, ev_type, agent, with_kind, a, b = ints[k].tolist()
            x, y, z = floats[k].tolist()
            ev = {
                "t": t,
                "type": EV_TYPES[ev_type],
                "agent": agent,
                "x": round(x, 2),
                "y": round(y, 2),
                "z": round(z, 2),
            }
            if ev_type == 2:
                ev["with"] = COLL_WITH[with_kind]
            if ev_type in (0, 1, 4):
                ev["station"] = a
            if ev_type == 3:
                ev["pick_station"], ev["drop_station"] = a, b
            evs.append(ev)
        return evs

    def map_dict(self, index: int) -> dict[str, Any]:
        """Static layout of map ``index`` in the replay schema (docs/REPLAY_SCHEMA.md), lengths in metres.

        Returns:
            Dict with ``family``, ``width``, ``height``, ``zones``, ``rects`` (solid boxes; pallet racks are
            left out), ``racks`` (pallet racks with their level heights) and ``stations``.
        """
        buf = np.zeros(_MAP_BUF_LEN, np.float32)
        n = self.clib.sim_map(self.handle, self._check_index(index), ptr(buf), _MAP_BUF_LEN)
        v = buf[:n].tolist()
        fam, width, height, n_zones, n_rects, n_racks, n_stations = v[:7]
        k = 7

        def r3(x: float) -> float:
            return round(x, 3)

        zones, rects, racks, stations = [], [], [], []
        for _ in range(int(n_zones)):
            zones.append([r3(x) for x in v[k : k + 4]] + [int(v[k + 4])])
            k += 5
        for _ in range(int(n_rects)):
            rects.append([r3(x) for x in v[k : k + 4]] + [int(v[k + 4]), r3(v[k + 5]), r3(v[k + 6])])
            k += 7
        rack_kinds = []
        for _ in range(int(n_racks)):
            n_levels = int(v[k + 5])
            racks.append([r3(x) for x in v[k : k + 4]] + [[r3(x) for x in v[k + 6 : k + 6 + n_levels]]])
            rack_kinds.append(int(v[k + 4]))
            k += 12
        for _ in range(int(n_stations)):
            stations.append([r3(v[k]), r3(v[k + 1]), int(v[k + 2]), r3(v[k + 3]), r3(v[k + 4])])
            k += 5
        # The viewer draws pallet racks (kind 0) from `racks` and trailers/blocks from `rects`.
        racks = [r for r, kind in zip(racks, rack_kinds, strict=True) if kind == 0]
        rects = [r for r in rects if r[4] != 0]
        return {
            "family": FAM_NAMES[int(fam)],
            "width": r3(width),
            "height": r3(height),
            "zones": zones,
            "rects": rects,
            "racks": racks,
            "stations": stations,
        }

    # ------------------------------------------------------------------ lifetime
    def close(self) -> None:
        """Free the C batch. Safe to call more than once."""
        if getattr(self, "handle", None):
            self.clib.sim_free(self.handle)
            self.handle = None

    def __del__(self) -> None:
        # At interpreter shutdown ctypes may already be torn down; nothing useful to report then.
        with contextlib.suppress(Exception):
            self.close()


def metrics(st: Mapping[str, float], dt: float = DT) -> dict[str, float]:
    """Turn summed counters (:meth:`GigaLogEnv.stats`) into per robot-hour rates and fractions.

    Args:
        st: Stats dict with the :data:`STAT_KEYS` counters. ``shield``, ``fork_orders`` and ``fork_steps``
            may be missing (older result files).
        dt: Step length in seconds.

    Returns:
        ``robot_hours``; ``*_per_rh`` rates per robot-hour; ``coll_per_1k_orders``; ``stuck_frac``,
        ``highload_frac`` and ``shield_frac`` (fractions of robot-steps); ``mean_ped_dist`` in metres;
        ``fork_orders_per_rh`` and ``amr_orders_per_rh`` per forklift-hour and AMR-hour.
    """
    rh = max(st["robsteps"] * dt / 3600.0, 1e-9)
    o = max(st["orders"], 1e-9)
    return {
        "robot_hours": rh,
        "orders_per_rh": st["orders"] / rh,
        "coll_per_rh": st["coll"] / rh,
        "coll_per_1k_orders": 1000 * st["coll"] / o,
        "coll_static_per_rh": st["coll_static"] / rh,
        "coll_agent_per_rh": st["coll_agent"] / rh,
        "coll_ped_per_rh": st["coll_ped"] / rh,
        "coll_overhead_per_rh": st["coll_ovh"] / rh,
        "coll_rack_per_rh": st["coll_rack"] / rh,
        "ped_viol_per_rh": st["pedviol"] / rh,
        "stuck_frac": st["stuck"] / max(st["robsteps"], 1),
        "highload_frac": st["highload"] / max(st["robsteps"], 1),
        "mean_ped_dist": st["mindped_sum"] / max(st["mindped_n"], 1),
        "shield_frac": st.get("shield", 0) / max(st.get("robsteps", 0), 1),
        "fork_orders_per_rh": st.get("fork_orders", 0) / max(st.get("fork_steps", 0) * dt / 3600.0, 1e-9),
        "amr_orders_per_rh": (st["orders"] - st.get("fork_orders", 0))
        / max((st["robsteps"] - st.get("fork_steps", 0)) * dt / 3600.0, 1e-9),
    }


def _broadcast(name: str) -> Callable[..., None]:
    """Build a MultiEnv method that calls ``GigaLogEnv.<name>`` with the same arguments on every sub-env."""

    def method(self: MultiEnv, *args: Any, **kwargs: Any) -> None:
        for e in self.envs:
            getattr(e, name)(*args, **kwargs)

    method.__name__ = name
    method.__doc__ = f"Call :meth:`GigaLogEnv.{name}` on every sub-env."
    return method


class MultiEnv:
    """Several :class:`GigaLogEnv` batches with different fleet / crowd sizes behind one flat agent axis.

    Used by ``train.py --fleet_mix``. Each sub-env keeps its own fixed counts and the learner sees the
    concatenation, so one PPO update mixes small, normal and dense sites. It offers the part of the
    GigaLogEnv interface that training needs; ``obs``, ``rewards`` and ``terminals`` are gathered copies.
    """

    def __init__(
        self,
        specs: Sequence[Sequence[int]],
        mode: int = 0,
        seed: int = 0,
        threads: int | None = None,
    ) -> None:
        """Create one sub-env per spec.

        Args:
            specs: ``(n_amr, n_fork, n_ped, n_envs)`` per sub-env.
            mode: 0 = 2D, 1 = 2.5D.
            seed: Sub-env ``k`` is seeded with ``seed + 7919 * k``.
            threads: OpenMP threads (see :class:`GigaLogEnv`).
        """
        self.envs = [
            GigaLogEnv(
                n_envs=n_envs, mode=mode, n_amr=n_amr, n_fork=n_fork, n_ped=n_ped, seed=seed + 7919 * k, threads=threads
            )
            for k, (n_amr, n_fork, n_ped, n_envs) in enumerate(specs)
        ]
        self.mode = mode
        self.n_envs = sum(e.n_envs for e in self.envs)
        self.map_cuts = np.cumsum([0] + [e.n_envs for e in self.envs])
        self.sizes = [e.num_agents for e in self.envs]
        self.cuts = np.cumsum([0] + self.sizes)
        self.num_agents = int(self.cuts[-1])
        self.obs_dim = self.envs[0].obs_dim
        self.obs = np.zeros((self.num_agents, self.obs_dim), np.float32)
        self.rewards = np.zeros(self.num_agents, np.float32)
        self.terminals = np.zeros(self.num_agents, np.uint8)
        self.clib = self.envs[0].clib

    @property
    def L(self) -> C.CDLL:
        """Old name of :attr:`clib`."""
        return self.clib

    def _slice(self, k: int) -> slice:
        return slice(self.cuts[k], self.cuts[k + 1])

    @property
    def ctrl(self) -> np.ndarray:
        """Controller codes of all agents (a concatenated copy; change them with :meth:`set_ctrl`)."""
        return np.concatenate([e.ctrl for e in self.envs])

    @property
    def caution(self) -> np.ndarray:
        """Caution of all agents (a concatenated copy)."""
        return np.concatenate([e.caution for e in self.envs])

    @property
    def fix(self) -> np.ndarray:
        """Shield-distillation labels of all agents (after :meth:`enable_fix`; a concatenated copy).

        Raises:
            AttributeError: :meth:`enable_fix` was not called.
        """
        if not all(hasattr(e, "fix") for e in self.envs):
            raise AttributeError("MultiEnv.fix: call enable_fix() first")
        return np.concatenate([e.fix for e in self.envs])

    def set_ctrl(self, ctrl: str | npt.ArrayLike) -> None:
        """Set the controller of every robot: a name for all, or ``num_agents`` codes split over the sub-envs."""
        for k, e in enumerate(self.envs):
            e.set_ctrl(ctrl if isinstance(ctrl, str) else np.asarray(ctrl)[self._slice(k)])

    def sample_caution(self) -> None:
        """Draw new caution values in every sub-env (each with its own RNG)."""
        for e in self.envs:
            e.sample_caution()

    set_weights = _broadcast("set_weights")
    set_assist_lift = _broadcast("set_assist_lift")
    set_dock = _broadcast("set_dock")
    set_shield_p = _broadcast("set_shield_p")
    set_shield = _broadcast("set_shield")
    set_keep_static = _broadcast("set_keep_static")
    set_fault_split = _broadcast("set_fault_split")
    set_coll_disc = _broadcast("set_coll_disc")
    set_w_touch = _broadcast("set_w_touch")

    def set_obs_motion(self) -> None:
        """See :meth:`GigaLogEnv.set_obs_motion`."""
        for e in self.envs:
            e.set_obs_motion()
        self.obs_dim = self.envs[0].obs_dim
        self.obs = np.zeros((self.num_agents, self.obs_dim), np.float32)

    set_virt_prot = _broadcast("set_virt_prot")
    set_guard_twist = _broadcast("set_guard_twist")
    set_obs_v2 = _broadcast("set_obs_v2")
    set_people = _broadcast("set_people")
    set_ped_gov = _broadcast("set_ped_gov")
    set_pv_stop = _broadcast("set_pv_stop")
    set_widle = _broadcast("set_widle")
    set_dock_disc = _broadcast("set_dock_disc")
    set_dock_shape = _broadcast("set_dock_shape")
    set_dock_pre = _broadcast("set_dock_pre")
    set_dock_spawn = _broadcast("set_dock_spawn")
    set_standoff = _broadcast("set_standoff")
    set_dispatch = _broadcast("set_dispatch")
    enable_fix = _broadcast("enable_fix")

    def set_blparams(self, ctrl: str | int, values: Mapping[str, float] | Sequence[float]) -> None:
        """Set the tuned parameters of one baseline (process-global; see :meth:`GigaLogEnv.set_blparams`)."""
        self.envs[0].set_blparams(ctrl, values)

    def reset_blparams(self) -> None:
        """Restore the default baseline parameters (process-global)."""
        self.envs[0].reset_blparams()

    def reset_env(self, index: int, seed: int, family: str | int) -> None:
        """Regenerate map ``index`` (counted over all sub-envs, in spec order) from ``seed`` and ``family``.

        Raises:
            IndexError: ``index`` is not in ``0..n_envs-1``.
        """
        i = int(index)
        if not 0 <= i < self.n_envs:
            raise IndexError(f"map index {index} out of range for {self.n_envs} maps")
        k = int(np.searchsorted(self.map_cuts, i, side="right")) - 1
        self.envs[k].reset_env(i - int(self.map_cuts[k]), seed, family)
        self._gather()

    def _gather(self) -> None:
        for k, e in enumerate(self.envs):
            s = self._slice(k)
            self.obs[s] = e.obs
            self.rewards[s] = e.rewards
            self.terminals[s] = e.terminals

    def reset(self) -> np.ndarray:
        """Reset every sub-env and return the gathered observations."""
        for e in self.envs:
            e.reset()
        self._gather()
        return self.obs

    def step(self, actions: npt.ArrayLike | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Step every sub-env with its slice of ``actions``; returns the gathered (obs, rewards, terminals)."""
        acts = None if actions is None else np.asarray(actions)
        for k, e in enumerate(self.envs):
            e.step(None if acts is None else acts[self._slice(k)])
        self._gather()
        return self.obs, self.rewards, self.terminals

    def stats(self, clear: bool = True) -> dict[str, float]:
        """Counters summed over every sub-env (see :meth:`GigaLogEnv.stats`)."""
        total: dict[str, float] | None = None
        for e in self.envs:
            st = e.stats(clear)
            total = st if total is None else {k: total[k] + st[k] for k in st}
        assert total is not None, "MultiEnv needs at least one sub-env"
        return total

    def close(self) -> None:
        """Free every sub-env."""
        for e in self.envs:
            e.close()
