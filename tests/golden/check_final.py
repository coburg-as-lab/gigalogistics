#!/usr/bin/env python3
"""Statistical reproduction check of the final (v6) results. Not part of pytest (takes minutes).

Re-runs one configuration of the final protocol (scripts/eval_final.sh, formerly
tools/eval_v5b_all.sh: GIGALOG_SHIELD=1 GIGALOG_ASSIST=1, held-out seeds 900000+) on a code
tree and compares with the stored results:

  * baselines (safety,dwb,fleet; default params; 16 maps x 1 episode) -> phase{1,3}_baselines.json,
    or with --tuned (safety,dwb,fleet,fleet2; tests/golden/tuned_params.json; 16 maps x 2 episodes)
    -> phase{1,3}_baselines_tuned.json: exact comparison of every stat (the baselines are
    deterministic on a given machine/build);
  * the policy (stochastic sampling, torch.manual_seed(--seed)) -> phase{1,3}_policy.json
    (16 maps x 4 episodes): orders/rh within --tol (relative; default 3 sigma of a Poisson ratio,
    3 sqrt(1/n_now + 1/n_ref)) and collision counts within a Poisson band
    (|obs - exp| <= 3 sqrt(exp) + 2, exp = reference rate x our robot-hours).
    Use --episodes 4 to run the same seeds as the reference.

    python tests/golden/check_final.py --mode 1 --ckpt-dir /path/to/ckpts [--episodes 1] [--tree .]
Exit 1 when a check fails.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cases as G

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DT = 0.2


def rh(st):
    return st["robsteps"] * DT / 3600.0


def find_results(tree, given, name):
    cands = [given] if given else [os.path.join(tree, "results", "v6")]
    for d in cands:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise SystemExit(f"{name} not found in {cands}")


def run(tree, mode, ctrls, maps, episodes, threads, seed, ckpt=None, families="hall,yard,site", extra=None):
    env = G._clean_env()
    env.update(PYTHONPATH=tree, GIGALOG_SHIELD="1", GIGALOG_ASSIST="1", OMP_NUM_THREADS=str(threads), **(extra or {}))
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.json")
        args = [
            "--mode",
            str(mode),
            "--ctrls",
            ctrls,
            "--families",
            families,
            "--maps",
            str(maps),
            "--episodes",
            str(episodes),
            "--threads",
            str(threads),
            "--out",
            out,
        ]
        if ckpt:
            args += ["--ckpt", ckpt]
        runner = G._RUNNER.replace("manual_seed(0)", f"manual_seed({seed})")
        r = subprocess.run([sys.executable, "-c", runner] + args, cwd=tree, env=env, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        return json.load(open(out))["results"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", default=ROOT)
    p.add_argument("--mode", type=int, default=1)
    p.add_argument("--results-dir", default=None, help="dir with phase*_policy.json (default <tree>/results/v6)")
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--maps", type=int, default=16)
    p.add_argument("--episodes", type=int, default=1, help="policy episodes per map (reference: 4)")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=0, help="torch.manual_seed for the policy")
    p.add_argument("--tol", type=float, default=None, help="relative tolerance on policy orders/rh (default: 3 sigma)")
    p.add_argument(
        "--ctrls",
        default=None,
        help="baselines to compare exactly ('' = none; default safety,dwb,fleet "
        "or with --tuned safety,dwb,fleet,fleet2)",
    )
    p.add_argument("--families", default="hall,yard,site")
    p.add_argument("--tuned", action="store_true", help="compare the tuned-parameter baselines instead")
    p.add_argument("--no-policy", action="store_true")
    a = p.parse_args()
    tree = os.path.abspath(a.tree)
    G.build(tree)
    ph = {0: "phase1", 1: "phase3"}[a.mode]
    if a.ctrls is None:
        a.ctrls = "safety,dwb,fleet,fleet2" if a.tuned else "safety,dwb,fleet"
    bl_file = f"{ph}_baselines_tuned.json" if a.tuned else f"{ph}_baselines.json"
    bl_eps = 2 if a.tuned else 1
    bl_env = {"GIGALOG_BLPARAMS": G.TUNED} if a.tuned else {}
    cdir = G.ckpt_dir(tree, a.ckpt_dir)
    ckpt = os.path.join(cdir, G.CKPT[a.mode])
    do_pol = not a.no_policy
    if do_pol and not os.path.exists(ckpt):
        print(f"no checkpoint {ckpt}: policy check skipped")
        do_pol = False

    jobs = {}
    with ThreadPoolExecutor(2) as ex:
        if do_pol:
            jobs["policy"] = ex.submit(
                run, tree, a.mode, "policy", a.maps, a.episodes, a.threads, a.seed, ckpt, a.families
            )
        if a.ctrls:
            jobs["bl"] = ex.submit(run, tree, a.mode, a.ctrls, 16, bl_eps, a.threads, a.seed, None, a.families, bl_env)
        res = {k: f.result() for k, f in jobs.items()}

    bad = 0
    if "policy" in res:
        with open(find_results(tree, a.results_dir, f"{ph}_policy.json")) as f:
            ref = json.load(f)["results"]
        print(
            f"policy, mode {a.mode}: {a.maps} maps x {a.episodes} ep (seed {a.seed}) vs reference "
            f"16 maps x 4 ep; tol orders {'3 sigma' if a.tol is None else f'{100 * a.tol:.0f}%'}, coll Poisson 3 sigma"
        )
        print(
            f"  {'family':6s} {'orders/rh ref':>13s} {'now':>7s} {'diff':>7s}   {'coll/rh ref':>11s} {'now':>6s}"
            f"  {'coll n':>6s} {'exp':>6s}  verdict"
        )
        for k, v in res["policy"].items():
            s, r = v["stats"], ref[k]["stats"]
            o_ref, o_now = r["orders"] / rh(r), s["orders"] / rh(s)
            exp = r["coll"] / rh(r) * rh(s)
            tol = a.tol if a.tol is not None else 3 * math.sqrt(1 / max(s["orders"], 1) + 1 / max(r["orders"], 1))
            ok_o = abs(o_now / o_ref - 1) <= tol
            ok_c = abs(s["coll"] - exp) <= 3 * math.sqrt(exp) + 2
            bad += not (ok_o and ok_c)
            print(
                f"  {k.split('/')[0]:6s} {o_ref:13.2f} {o_now:7.2f} {100 * (o_now / o_ref - 1):+6.1f}%   "
                f"{r['coll'] / rh(r):11.3f} {s['coll'] / rh(s):6.3f}  {s['coll']:6.0f} {exp:6.1f}  "
                f"{'ok' if ok_o and ok_c else 'FAIL'} (tol {100 * tol:.1f}%)"
            )
    if "bl" in res:
        with open(find_results(tree, a.results_dir, bl_file)) as f:
            ref = json.load(f)["results"]
        print(f"baselines{' (tuned)' if a.tuned else ''}, mode {a.mode}: 16 maps x {bl_eps} ep vs {bl_file}, exact")
        for k, v in res["bl"].items():
            s, r = v["stats"], ref[k]["stats"]
            d = {x: (r.get(x), s.get(x)) for x in sorted(set(r) | set(s)) if r.get(x) != s.get(x)}
            bad += bool(d)
            o_ref, o_now = r["orders"] / rh(r), s["orders"] / rh(s)
            c_ref, c_now = r["coll"] / rh(r), s["coll"] / rh(s)
            print(
                f"  {k:14s} orders/rh {o_ref:6.2f} -> {o_now:6.2f}  coll/rh {c_ref:6.3f} -> {c_now:6.3f}  "
                f"{'identical' if not d else 'DIFF ' + ', '.join(f'{x} {u}->{w}' for x, (u, w) in d.items())}"
            )
    print("PASS" if not bad else f"FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
