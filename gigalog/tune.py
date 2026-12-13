"""Auto-tuning of the scripted baselines (fair-comparison protocol).

Each baseline's parameters (gigalog/blparams.py, the BP_* constants in csrc/baselines/params.h) are
searched with the cross-entropy method on TRAINING maps (seeds 100000+, never used for
evaluation), then the best candidates are re-scored on separate VALIDATION maps (200000+), and
the winner is evaluated on the usual held-out maps (900000+, gigalog.eval) like the policy.

Objective (higher is better), the same trade-off for every controller:
    J = orders/rh - 10 * coll/rh - 10 * ped_coll/rh - 2 * ped_viol/rh

python -m gigalog.tune --ctrl dwb --mode 1 --out results/tune/dwb_m1.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import blparams as B
from .config import add_dashed_argument, mode_arg
from .env import CTRL, EP_STEPS, GigaLogEnv, metrics

TRAIN_SEED0, VAL_SEED0 = 100000, 200000
"""First map seeds of the tuning (training) and validation maps; evaluation uses 900000+."""


def objective(m: Mapping[str, float]) -> float:
    """Tuning objective J (higher is better) from :func:`gigalog.env.metrics` output (all per robot-hour)."""
    return m["orders_per_rh"] - 10 * m["coll_per_rh"] - 10 * m["coll_ped_per_rh"] - 2 * m["ped_viol_per_rh"]


def run_ctrl(
    ctrl: str,
    mode: int,
    params: Mapping[str, float] | None,
    families: Sequence[str],
    n_maps: int,
    seed0: int,
    threads: int = 1,
    dispatch: bool | int = False,
    assist: bool | None = None,
) -> dict[str, float]:
    """Run every robot with one baseline for one episode on ``n_maps`` maps per family.

    The shield's exact guard is on, as in the shielded evaluation protocol (identical in the static-only one).

    Args:
        ctrl: Baseline name (``safety``, ``dwb``, ``fleet``, ``fleet2``).
        mode: 0 = 2D, 1 = 2.5D.
        params: Baseline parameters (None = defaults). Side effect: set process-wide in the C core.
        families: Map families.
        n_maps: Maps per family; map ``i`` uses seed ``seed0 + i``.
        seed0: First map seed.
        threads: OpenMP threads.
        dispatch: Order dispatch mode (0 / False = off).
        assist: Load-handling assist (default: on in 2.5D).

    Returns:
        Counters summed over all maps and families.
    """
    tot: dict[str, float] | None = None
    for fam in families:
        env = GigaLogEnv(n_envs=n_maps, mode=mode, families=(fam,), seed=seed0, ctrl="policy", threads=threads)
        env.set_shield(True)
        env.set_assist_lift(mode == 1 if assist is None else assist)
        if dispatch:
            env.set_dispatch(int(dispatch))
        env.reset_blparams()
        if params is not None:
            env.set_blparams(ctrl, params)
        env.set_ctrl(CTRL[ctrl])
        env.caution[:] = 0.5
        env.clib.sim_set_ctrl_refresh(env.handle)
        for i in range(n_maps):
            env.reset_env(i, seed0 + i, fam)
        env.stats(clear=True)
        for _ in range(EP_STEPS):
            env.step(None)
        st = env.stats(clear=True)
        env.close()
        tot = st if tot is None else {k: tot[k] + st[k] for k in st}
    assert tot is not None, "need at least one family"
    return tot


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Command line of ``python -m gigalog.tune``."""
    p = argparse.ArgumentParser(prog=prog, description=__doc__.strip().splitlines()[0])
    p.add_argument("--ctrl", required=True, help="baseline to tune: safety, dwb, fleet or fleet2")
    p.add_argument("--mode", type=mode_arg, default=1, help="0 or 2d = 2D, 1 or 2.5d = 2.5D (default 1)")
    p.add_argument("--families", default="hall,yard,site", help="comma-separated map families (default hall,yard,site)")
    p.add_argument("--maps", type=int, default=6, help="training maps per family per candidate")
    add_dashed_argument(
        p,
        "--val_maps",
        type=int,
        default=10,
        help="validation maps per family for the top candidates (default 10)",
    )
    p.add_argument("--pop", type=int, default=12, help="candidates per CEM generation (default 12)")
    p.add_argument("--elite", type=int, default=4, help="elite candidates kept per generation (default 4)")
    p.add_argument("--gens", type=int, default=8, help="CEM generations (default 8)")
    p.add_argument(
        "--sigma", type=float, default=0.25, help="initial search std in the normalised [0,1] box (default 0.25)"
    )
    p.add_argument("--topk", type=int, default=3, help="best candidates re-scored on validation maps (default 3)")
    p.add_argument("--threads", type=int, default=1, help="OpenMP threads (default 1)")
    p.add_argument(
        "--dispatch", type=int, default=0, help="central order dispatch during tuning: 0 off, 1 Hungarian, 2 greedy"
    )
    p.add_argument("--seed", type=int, default=0, help="search RNG seed (default 0)")
    p.add_argument("--out", required=True, help="tuning log JSON (resumed if it exists)")
    p.add_argument("--init", default=None, help="tuning log json whose validated best is the search start (round 2)")
    return p


class _Tuner:
    """State of one tuning run: the search box, the JSON log in ``--out`` and the cache of finished candidates.

    Candidates are points ``x`` of the normalised box ``[0, 1]^d`` over the controller's :data:`blparams.USED`
    parameters; :meth:`to_params` maps them to parameter values.
    """

    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.fams = a.families.split(",")
        self.names = B.USED[a.ctrl]
        self.lo = np.array([B.BOUNDS[n][0] for n in self.names], float)
        self.hi = np.array([B.BOUNDS[n][1] for n in self.names], float)
        self.log: dict[str, Any] = {
            "ctrl": a.ctrl,
            "mode": a.mode,
            "names": self.names,
            "args": vars(a),
            "evals": [],
            "objective": "orders - 10 coll - 10 pedcoll - 2 pedviol (per robot-hour)",
        }
        self.cache: dict[str, float] = {}

    def start_point(self) -> np.ndarray:
        """The controller's defaults, or with ``--init`` the validated best of an earlier log, normalised."""
        d0 = B.defaults(self.a.ctrl)
        vals = [d0[n] for n in self.names]
        if self.a.init:
            with open(self.a.init) as f:
                b0 = json.load(f)["best"]
            vals = [b0.get(n, d0[n]) for n in self.names]
        return np.clip((np.array(vals) - self.lo) / (self.hi - self.lo), 0, 1)

    def resume(self) -> None:
        """Reuse the evaluations of an existing ``--out`` log (after a restart: same seed, same candidates)."""
        if not os.path.exists(self.a.out):
            return
        try:
            with open(self.a.out) as f:
                old = json.load(f)
            if old.get("names") == self.names:
                self.log["evals"] = old["evals"]
                self.cache = {e["tag"]: e["J"] for e in old["evals"]}
                print(f"resuming with {len(self.cache)} cached evaluations", flush=True)
        except Exception:  # an unreadable log only means starting over
            pass

    def save_log(self) -> None:
        """Write the log to ``--out``."""
        with open(self.a.out, "w") as f:
            json.dump(self.log, f, indent=1)

    def to_params(self, x: np.ndarray) -> dict[str, float]:
        """Map a point of the normalised [0, 1] search box to parameter values."""
        return {n: float(self.lo[k] + (self.hi[k] - self.lo[k]) * x[k]) for k, n in enumerate(self.names)}

    def _run(self, x: np.ndarray, n_maps: int, seed0: int) -> tuple[dict[str, float], dict[str, float]]:
        a = self.a
        st = run_ctrl(a.ctrl, a.mode, self.to_params(x), self.fams, n_maps, seed0, a.threads, bool(a.dispatch))
        return st, metrics(st)

    def score(self, x: np.ndarray, tag: str) -> float:
        """Objective on the training maps (cached by tag, so a resumed run skips finished candidates)."""
        if tag in self.cache:
            return self.cache[tag]
        t0 = time.time()
        pr = self.to_params(x)
        st, m = self._run(x, self.a.maps, TRAIN_SEED0)
        j = objective(m)
        self.log["evals"].append(
            {
                "tag": tag,
                "params": pr,
                "J": j,
                "orders_per_rh": m["orders_per_rh"],
                "coll_per_rh": m["coll_per_rh"],
                "ped_viol_per_rh": m["ped_viol_per_rh"],
                "stuck_frac": m["stuck_frac"],
                "sec": time.time() - t0,
                "robot_steps": st["robsteps"],
            }
        )
        print(
            f"{tag:10s} J {j:6.2f}  orders {m['orders_per_rh']:5.1f} coll {m['coll_per_rh']:4.2f} "
            f"pedviol {m['ped_viol_per_rh']:4.2f} "
            f"stuck {100 * m['stuck_frac']:4.1f}%  ({time.time() - t0:.0f}s)",
            flush=True,
        )
        self.save_log()
        return j

    def search(self, rng: np.random.Generator) -> tuple[list[np.ndarray], list[float]]:
        """Cross-entropy search from :meth:`start_point`; returns every candidate and its training score.

        The first candidate (index 0) is the start point itself.
        """
        a = self.a
        x0 = self.start_point()
        mu, sd = x0.copy(), np.full(len(self.names), a.sigma)
        pop_x, pop_j = [x0.copy()], [self.score(x0, "default" if not a.init else "init")]
        for g in range(a.gens):
            xs = [np.clip(mu + sd * rng.standard_normal(len(self.names)), 0, 1) for _ in range(a.pop)]
            js = [self.score(x, f"g{g}.{k}") for k, x in enumerate(xs)]
            pop_x += xs
            pop_j += js
            # elites over everything seen so far (common random numbers: scores are comparable)
            idx = np.argsort(pop_j)[::-1][: a.elite]
            elites = np.array([pop_x[i] for i in idx])
            mu = 0.7 * elites.mean(0) + 0.3 * mu
            sd = np.maximum(0.7 * elites.std(0) + 0.3 * sd * 0.8, 0.03)
        return pop_x, pop_j

    def validate(self, pop_x: list[np.ndarray], pop_j: list[float]) -> list[dict[str, Any]]:
        """Re-score the start point and the ``--topk`` best candidates on the validation maps."""
        top = [int(k) for k in np.argsort(pop_j)[::-1][: self.a.topk]]
        val: list[dict[str, Any]] = []
        for r, i in enumerate([0] + [k for k in top if k != 0]):
            _, m = self._run(pop_x[i], self.a.val_maps, VAL_SEED0)
            j = objective(m)
            val.append(
                {
                    "train_J": float(pop_j[i]),
                    "val_J": float(j),
                    "params": self.to_params(pop_x[i]),
                    "is_default": bool(i == 0),
                    "orders_per_rh": m["orders_per_rh"],
                    "coll_per_rh": m["coll_per_rh"],
                }
            )
            print(
                f"val {'default' if i == 0 else f'cand{r}'}: train J {pop_j[i]:.2f} val J {j:.2f} "
                f"orders {m['orders_per_rh']:.1f} coll {m['coll_per_rh']:.2f}",
                flush=True,
            )
        return val


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    """Command-line entry point: CEM search, validation of the best candidates, JSON log in ``--out``."""
    a = build_parser(prog).parse_args(argv)
    tuner = _Tuner(a)
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t_start = time.time()
    tuner.resume()
    pop_x, pop_j = tuner.search(rng)
    val = tuner.validate(pop_x, pop_j)
    best = max(val, key=lambda v: v["val_J"])
    log = tuner.log
    log["validation"] = val
    log["best"] = best["params"]
    log["best_is_default"] = bool(best["is_default"])
    log["wall_s"] = time.time() - t_start
    log["robot_steps_total"] = sum(e["robot_steps"] for e in log["evals"])
    tuner.save_log()
    print("best", json.dumps(best["params"]), flush=True)


if __name__ == "__main__":
    main()
