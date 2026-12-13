"""Golden regression cases, shared by generate.py and check.py.

Every case is one `python -m gigalog.eval` run driven through the *legacy* interface
(GIGALOG_* env vars + the module's argparse flags), so the same runner works on the
original snapshot and on the cleaned-up tree. Policy cases seed torch's global RNG with
torch.manual_seed(0) before main() (the original code never seeded it).

Case m1_tiny_policy needs no checkpoint: it builds an untrained, seeded policy at run time, so the
policy path is also covered in CI, where the final checkpoints are not available.

Determinism notes (measured on the original snapshot):
  * baselines and the seeded policy give bit-identical stats across reruns and across
    --threads 1 vs 4 (OpenMP over maps, torch intra-op threads);
  * results are NOT portable across CPUs / compilers: build() uses -march=native, and a build
    without it already changes the stats. Stored refs are only valid on the machine (CPU +
    gcc) that generated them; on other machines use `check.py --ref-tree <original tree>`.
"""

import json
import os
import platform
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(HERE, "ref")
TUNED = os.path.join(HERE, "tuned_params.json")
CKPT = {0: "v5_2d_final.pt", 1: "v5_25d_final.pt"}
FAMS = "hall,yard,site"
BASELINES = "safety,dwb,fleet,fleet2"
V5B = {"GIGALOG_SHIELD": "1", "GIGALOG_ASSIST": "1"}  # eval_v5b_all.sh exports both for every run

# name -> dict(mode, ctrls, families, maps, episodes, env)
CASES = {}


TINY = "@TINY"
"""``ckpt`` of a case that uses the tiny checkpoint built at run time (see :func:`write_tiny_ckpt`)."""


def _case(name, mode, ctrls, env=None, families=FAMS, maps=2, episodes=1, ckpt=None, setters=None):
    CASES[name] = dict(mode=mode, ctrls=ctrls, families=families, maps=maps, episodes=episodes, env=dict(env or {}))
    if ckpt is not None:  # only cases that set it carry the key, so the older refs keep their case definition
        CASES[name]["ckpt"] = ckpt
    if setters:  # {"set_x": [args]}: GigaLogEnv setters with no legacy env var (see _RUNNER)
        CASES[name]["setters"] = {k: list(v) for k, v in setters.items()}


# Budget: < ~2 min on one thread. Policy cases use 2 maps, baseline cases 1 map (they are the
# slower ones per robot-step); the family lists rotate so every mode/setting/ctrl is covered.
# default settings (no env vars at all)
_case("m0_default_bl", 0, "safety,dwb", families="hall,site", maps=1)
# v5b final protocol: shield + assist
for _m in (0, 1):
    _case(f"m{_m}_v5b_policy", _m, "policy", V5B)
_case("m0_v5b_bl", 0, BASELINES, V5B, maps=1)
_case("m1_v5b_bl", 1, BASELINES, V5B, maps=1)
# static-only guard (no people/vehicle shield)
_case("m0_static_policy", 0, "policy", dict(V5B, GIGALOG_STATIC_ONLY="1"))
_case("m1_static_policy", 1, "policy", dict(V5B, GIGALOG_STATIC_ONLY="1"), families="yard,site")
# tuned baseline parameters
_case("m0_tuned_bl", 0, BASELINES, dict(V5B, GIGALOG_BLPARAMS="@TUNED"), families="site", maps=1)
_case("m1_tuned_bl", 1, BASELINES, dict(V5B, GIGALOG_BLPARAMS="@TUNED"), families="yard", maps=1)
# central dispatch (Hungarian)
_case("m0_dispatch", 0, "fleet,dwb", dict(V5B, GIGALOG_DISPATCH="1"), families="hall,yard", maps=1)
_case("m1_dispatch_policy", 1, "policy", dict(V5B, GIGALOG_DISPATCH="1"), families="hall")
# policy path without the final checkpoints (runs in CI): an untrained, seeded network built at run time
_case("m1_tiny_policy", 1, "policy", families="hall", maps=1, ckpt=TINY)
# 1605 safety options: fault-split collision cost (shows in the reward stat), sampling temperature and
# caution (GIGALOG_TEMP / GIGALOG_CAUTION), static-only guard (static_exact_guard) on an untrained policy
FAULT = {"set_fault_split": [True]}
_case("m0_fault_split_policy", 0, "policy", dict(V5B, GIGALOG_STATIC_ONLY="1"), families="hall,site", setters=FAULT)
_case("m1_temp_policy", 1, "policy", dict(V5B, GIGALOG_TEMP="0.7", GIGALOG_CAUTION="0.3"), families="yard")
_case(
    "m0_tiny_static_fault",
    0,
    "policy",
    dict(GIGALOG_STATIC_ONLY="1", GIGALOG_TEMP="1.5"),
    families="hall",
    maps=1,
    ckpt=TINY,
    setters=FAULT,
)

# 1925: experimental partner observation v2 (GIGALOG_OBS2 / obs_v2), shield on
_case("m1_obs2_policy", 1, "policy", dict(V5B, GIGALOG_OBS2="1"), families="hall,site")


def is_policy(case):
    return "policy" in case["ctrls"].split(",")


# Setters without a legacy env var (case["setters"]) are called on every GigaLogEnv right after it is
# created, through a patched __init__, which works the same on the original snapshot and on this tree.
_RUNNER = r"""
import json, os, sys, torch
torch.manual_seed(0)
_setters = json.loads(os.environ.get("GOLDEN_SETTERS") or "{}")
if _setters:
    import gigalog.env as _E
    _init = _E.GigaLogEnv.__init__
    def _patched(self, *a, **k):
        _init(self, *a, **k)
        for _name, _args in _setters.items():
            getattr(self, _name)(*_args)
    _E.GigaLogEnv.__init__ = _patched
sys.argv = ["gigalog.eval"] + sys.argv[1:]
from gigalog.eval import main
main()
"""


def build(tree):
    subprocess.check_call(
        [sys.executable, "-c", "from gigalog.env import build; build()"],
        cwd=tree,
        env=dict(_clean_env(), PYTHONPATH=tree),
    )


def _clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIGALOG_")}
    env.update(OMP_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
    return env


def ckpt_dir(tree, given=None):
    d = given or os.environ.get("GIGALOG_CKPT_DIR") or "runs"
    return d if os.path.isabs(d) else os.path.join(tree, d)


_TINY_WRITER = r"""
import sys, torch
from gigalog.policy import Policy
torch.manual_seed(0)
torch.save({"model": Policy().state_dict(), "step": 0, "args": {}, "dock_u": 0.0}, sys.argv[1])
"""


def write_tiny_ckpt(tree, path):
    """Write the tiny checkpoint: ``Policy()`` of `tree` initialised after ``torch.manual_seed(0)``.

    Deterministic for a given torch build, so every tree run on one machine gets the same weights (CI
    rebuilds the references on its runner anyway). Needs no trained checkpoint.
    """
    env = dict(_clean_env(), PYTHONPATH=tree)
    subprocess.check_call([sys.executable, "-c", _TINY_WRITER, path], cwd=tree, env=env)


def missing_ckpt(case, cdir):
    if not is_policy(case) or case.get("ckpt") == TINY:
        return None
    p = os.path.join(cdir, CKPT[case["mode"]])
    return None if os.path.exists(p) else p


def run_case(tree, name, cdir, threads=1):
    """Run one case on code tree `tree`; returns {"family/ctrl": stats}."""
    case = CASES[name]
    env = _clean_env()
    env["PYTHONPATH"] = tree
    for k, v in case["env"].items():
        env[k] = TUNED if v == "@TUNED" else v
    if case.get("setters"):
        env["GOLDEN_SETTERS"] = json.dumps(case["setters"])
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "out.json")
        args = [
            "--mode",
            str(case["mode"]),
            "--ctrls",
            case["ctrls"],
            "--families",
            case["families"],
            "--maps",
            str(case["maps"]),
            "--episodes",
            str(case["episodes"]),
            "--threads",
            str(threads),
            "--out",
            out,
        ]
        if case.get("ckpt") == TINY:
            ck = os.path.join(td, "tiny.pt")
            write_tiny_ckpt(tree, ck)
            args += ["--ckpt", ck]
        elif is_policy(case):
            args += ["--ckpt", os.path.join(cdir, CKPT[case["mode"]])]
        r = subprocess.run([sys.executable, "-c", _RUNNER] + args, cwd=tree, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"case {name} failed on {tree}:\n{r.stdout}\n{r.stderr}")
        with open(out) as f:
            res = json.load(f)["results"]
    return {k: v["stats"] for k, v in res.items()}


def machine():
    cpu = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception:
        gcc = ""
    return {"cpu": cpu or platform.processor(), "gcc": gcc, "machine": platform.machine()}


def run_many(tree, names, cdir, jobs=1, threads=1, log=print):
    """Run cases (optionally in parallel processes); returns {name: results}."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    out = {}

    def one(n):
        t0 = time.time()
        r = run_case(tree, n, cdir, threads)
        log(f"  {n:22s} {time.time() - t0:5.1f}s")
        return n, r

    with ThreadPoolExecutor(max(1, jobs)) as ex:
        for n, r in ex.map(one, names):
            out[n] = r
    return out
