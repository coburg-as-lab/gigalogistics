#!/usr/bin/env python3
"""Generate golden reference stats from a code tree (normally the ORIGINAL snapshot).

    python tests/golden/generate.py --tree /path/to/original --ckpt-dir /path/to/ckpts [--out tests/golden/ref] [-j 1]

Writes one JSON per case: {"case": {...}, "machine": {...}, "results": {"family/ctrl": stats}}.
Policy cases are skipped (with a message) when the checkpoint is missing.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cases as G


def generate(tree, out_dir, cdir, names, jobs=1, log=print):
    tree = os.path.abspath(tree)
    G.build(tree)
    todo = []
    for n in names:
        miss = G.missing_ckpt(G.CASES[n], cdir)
        if miss:
            log(f"  {n:22s} SKIP (no checkpoint {miss})")
        else:
            todo.append(n)
    res = G.run_many(tree, todo, cdir, jobs=jobs, log=log)
    os.makedirs(out_dir, exist_ok=True)
    mach = G.machine()
    for n, r in res.items():
        with open(os.path.join(out_dir, n + ".json"), "w") as f:
            json.dump({"case": G.CASES[n], "machine": mach, "results": r}, f, indent=1, sort_keys=True)
            f.write("\n")
    return res


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", default=root, help="code tree to run (default: this repo)")
    p.add_argument("--out", default=G.REF_DIR)
    p.add_argument("--ckpt-dir", default=None, help="checkpoint dir (default $GIGALOG_CKPT_DIR or <tree>/runs)")
    p.add_argument("--cases", default=None, help="comma-separated subset")
    p.add_argument("-j", "--jobs", type=int, default=1)
    a = p.parse_args()
    names = a.cases.split(",") if a.cases else list(G.CASES)
    generate(a.tree, a.out, G.ckpt_dir(os.path.abspath(a.tree), a.ckpt_dir), names, a.jobs)


if __name__ == "__main__":
    main()
