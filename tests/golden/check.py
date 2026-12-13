#!/usr/bin/env python3
"""Golden regression check: run the reduced eval suite on the current tree and compare the
stats bit-for-bit with the stored references (tests/golden/ref/*.json, written by generate.py from
the code of the last commit that touched tests/golden/ref). Exit 1 on any mismatch.

    python tests/golden/check.py                       # stored refs (valid on the machine that made them)
    python tests/golden/check.py --ref-tree /tmp/orig  # regenerate refs from another tree first (portable;
                                                       # what CI does, with the last commit that touched
                                                       # tests/golden/ref checked out)
    GIGALOG_CKPT_DIR=/path/to/ckpts python tests/golden/check.py   # include the policy cases

Policy cases need the checkpoints (v5_2d_final.pt, v5_25d_final.pt) in $GIGALOG_CKPT_DIR
(default <tree>/runs) and are skipped otherwise.
"""

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cases as G
from generate import generate

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_refs(ref_dir, names):
    refs, mach = {}, None
    for n in names:
        p = os.path.join(ref_dir, n + ".json")
        if os.path.exists(p):
            with open(p) as f:
                d = json.load(f)
            if d["case"] != G.CASES[n]:
                print(f"  {n:22s} ref was made for a different case definition, regenerate it")
                continue
            refs[n] = d["results"]
            mach = d.get("machine")
    return refs, mach


def diff(ref, new):
    """rows (key, stat, ref, new) for every difference."""
    rows = []
    for k in sorted(set(ref) | set(new)):
        if k not in new or k not in ref:
            rows.append((k, "<missing>", "yes" if k in ref else "-", "yes" if k in new else "-"))
            continue
        for s in sorted(set(ref[k]) | set(new[k])):
            a, b = ref[k].get(s), new[k].get(s)
            if a != b:
                rows.append((k, s, a, b))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", default=ROOT, help="code tree under test (default: this repo)")
    p.add_argument("--ref-dir", default=G.REF_DIR)
    p.add_argument("--ref-tree", default=None, help="generate the references from this tree instead of --ref-dir")
    p.add_argument("--ckpt-dir", default=None, help="checkpoint dir (default $GIGALOG_CKPT_DIR or <tree>/runs)")
    p.add_argument("--cases", default=None, help="comma-separated subset")
    p.add_argument("-j", "--jobs", type=int, default=1)
    a = p.parse_args()
    tree = os.path.abspath(a.tree)
    cdir = G.ckpt_dir(tree, a.ckpt_dir)
    names = a.cases.split(",") if a.cases else list(G.CASES)
    t0 = time.time()

    skipped = []
    for n in names:
        miss = G.missing_ckpt(G.CASES[n], cdir)
        if miss:
            skipped.append(n)
            print(f"  {n:22s} SKIP (no checkpoint {miss}; set GIGALOG_CKPT_DIR)")
    names = [n for n in names if n not in skipped]

    if a.ref_tree:
        print(f"generating references from {a.ref_tree}")
        tmp = tempfile.mkdtemp(prefix="golden_ref_")
        generate(a.ref_tree, tmp, cdir, names, a.jobs)
        refs, rmach = load_refs(tmp, names)
    else:
        refs, rmach = load_refs(a.ref_dir, names)
        for n in names:
            if n not in refs:
                print(f"  {n:22s} SKIP (no reference in {a.ref_dir})")
        names = [n for n in names if n in refs]
        here = G.machine()
        if rmach and (rmach.get("cpu"), rmach.get("gcc")) != (here["cpu"], here["gcc"]):
            print(
                f"WARNING: refs were generated on {rmach.get('cpu')} / {rmach.get('gcc')},\n"
                f"         this is {here['cpu']} / {here['gcc']}. The C core is built with -march=native and its\n"
                f"         results depend on CPU and compiler: expect mismatches; use --ref-tree instead."
            )

    if not names:
        print("nothing to check")
        return 0
    print(f"running {len(names)} case(s) on {tree}")
    G.build(tree)
    new = G.run_many(tree, names, cdir, jobs=a.jobs)

    bad = 0
    for n in names:
        rows = diff(refs[n], new[n])
        if not rows:
            print(f"OK    {n}  ({len(refs[n])} family/ctrl cells)")
            continue
        bad += 1
        print(f"FAIL  {n}")
        print(f"      {'family/ctrl':16s} {'stat':14s} {'reference':>22s} {'current':>22s}")
        for k, s, x, y in rows:
            print(f"      {k:16s} {s:14s} {x!s:>22s} {y!s:>22s}")
    print(f"{len(names) - bad}/{len(names)} cases identical, {len(skipped)} skipped, {time.time() - t0:.0f}s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
