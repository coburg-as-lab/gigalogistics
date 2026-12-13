"""Summarise results/scaling/*.jsonl: markdown tables (averaged over hall/yard/site) and plots.

python scripts/scaling_report.py results/scaling --out results/scaling/report
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FLEET = ["fleet3", "fleet6", "fleet13", "fleet20", "fleet28", "fleet40"]
PEDS = ["ped0", "fleet13", "ped8", "ped16", "ped32"]
OTHER = ["amr_only", "fork_heavy", "dense"]
COLS = [
    ("orders_per_rh", "orders/rh", 1),
    ("fleet_h", "fleet orders/h", 0),
    ("coll_per_rh", "coll/rh", 2),
    ("coll_ped_per_rh", "ped-coll/rh", 2),
    ("ped_viol_per_rh", "fast-near-ped/rh", 1),
    ("stuck_frac", "stuck %", 1),
    ("shield_frac", "shield %", 1),
]


def load(d):
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        with open(f) as fh:
            recs.extend(json.loads(line) for line in fh)
    return recs


def pooled(recs):
    """Pool raw stats over families (robot-hour weighted), keyed by (mode, ctrl, config)."""
    from gigalog.env import metrics

    acc = {}
    meta = {}
    for r in recs:
        k = (r["mode"], r["ctrl"], r["config"])
        st = r["stats"]
        acc[k] = st if k not in acc else {x: acc[k][x] + st[x] for x in st}
        meta[k] = r["n_amr"] + r["n_fork"]
    out = {}
    for k, st in acc.items():
        m = metrics(st)
        m["fleet_h"] = m["orders_per_rh"] * meta[k]
        m["stuck_frac"] *= 100
        m["shield_frac"] *= 100
        out[k] = m
    return out


def table(P, mode, configs, ctrls):
    lines = ["| config | controller | " + " | ".join(c[1] for c in COLS) + " |", "|---|---|" + "---|" * len(COLS)]
    for cfg in configs:
        for c in ctrls:
            m = P.get((mode, c, cfg))
            if m is None:
                continue
            lines.append(f"| {cfg} | {c} | " + " | ".join(f"{m[k]:.{d}f}" for k, _, d in COLS) + " |")
    return "\n".join(lines)


def plot(P, mode, ctrls, out):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from scaling import CONFIGS

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for c in ctrls:
        xs = [sum(CONFIGS[g][:2]) for g in FLEET if (mode, c, g) in P]
        ys = [P[(mode, c, g)] for g in FLEET if (mode, c, g) in P]
        if xs:
            ax[0, 0].plot(xs, [m["orders_per_rh"] for m in ys], "o-", label=c)
            ax[0, 1].plot(xs, [m["fleet_h"] for m in ys], "o-", label=c)
            ax[0, 2].plot(xs, [m["coll_per_rh"] for m in ys], "o-", label=c)
        xs = [CONFIGS[g][2] for g in PEDS if (mode, c, g) in P]
        ys = [P[(mode, c, g)] for g in PEDS if (mode, c, g) in P]
        if xs:
            ax[1, 0].plot(xs, [m["orders_per_rh"] for m in ys], "o-", label=c)
            ax[1, 1].plot(xs, [m["coll_ped_per_rh"] for m in ys], "o-", label=c)
            ax[1, 2].plot(xs, [m["ped_viol_per_rh"] for m in ys], "o-", label=c)
    titles = [
        "orders per robot-hour vs fleet size",
        "fleet orders per hour (per map) vs fleet size",
        "collisions per robot-hour vs fleet size",
        "orders per robot-hour vs people",
        "person collisions per robot-hour vs people",
        "fast-near-people per robot-hour vs people",
    ]
    for a, t in zip(ax.flat, titles, strict=False):
        a.set_title(t, fontsize=10)
        a.grid(alpha=0.3)
    for a in ax[0]:
        a.set_xlabel("robots per map (4 people)")
    for a in ax[1]:
        a.set_xlabel("people per map (13 robots)")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(f"GigaLogistics scaling study, {'2D' if mode == 0 else '2.5D'} (held-out maps, hall+yard+site pooled)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or os.path.join(a.dir, "report")
    os.makedirs(out, exist_ok=True)
    P = pooled(load(a.dir))
    md = ["# Scaling study (pooled over hall, yard, site; 16 held-out maps each)\n"]
    for mode in (0, 1):
        ctrls = sorted({k[1] for k in P if k[0] == mode}, key=lambda c: (c in ("safety", "dwb", "fleet"), c))
        if not ctrls:
            continue
        name = "2D" if mode == 0 else "2.5D"
        md += [
            f"\n## {name}: fleet size\n",
            table(P, mode, FLEET, ctrls),
            f"\n## {name}: people\n",
            table(P, mode, PEDS, ctrls),
            f"\n## {name}: fleet mix and dense traffic\n",
            table(P, mode, OTHER, ctrls),
        ]
        plot(
            P,
            mode,
            [c for c in ctrls if "noshield" not in c and "+" not in c],
            os.path.join(out, f"scaling_{'2d' if mode == 0 else '25d'}.png"),
        )
    Path(out, "scaling.md").write_text("\n".join(md) + "\n")
    Path(out, "pooled.json").write_text(json.dumps({f"{k[0]}/{k[1]}/{k[2]}": v for k, v in P.items()}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
