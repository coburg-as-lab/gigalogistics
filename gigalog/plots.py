"""Training curves from one or more consecutive runs' log.csv files.

    python -m gigalog.plots --runs runs/phase1,runs/phase1b --out media/curves_phase1.png \
        --baseline results/v6/phase1_baselines.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(runs: Sequence[str]) -> list[dict[str, float]]:
    """Read the log.csv rows of consecutive runs, offsetting each run's steps to continue the previous one."""
    rows: list[dict[str, float]] = []
    off = 0.0
    for r in runs:
        with open(f"{r}/log.csv") as f:
            rr = list(csv.DictReader(f))
        for raw in rr:
            row = {k: float(v) for k, v in raw.items()}
            row["step"] += off
            rows.append(row)
        if rr:
            off = rows[-1]["step"]
    return rows


def smooth(y: Sequence[float], k: int = 9) -> np.ndarray:
    """Centred moving average over ``k`` points (edges padded with the end values); short series are returned as is."""
    arr = np.asarray(y, float)
    if len(arr) < k:
        return arr
    return np.convolve(np.pad(arr, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    """Command-line entry point: plot throughput, collisions and a safety panel against training steps."""
    p = argparse.ArgumentParser(prog=prog, description=__doc__.strip().splitlines()[0])
    p.add_argument("--runs", required=True, help="comma-separated run folders, in training order")
    p.add_argument("--out", required=True, help="output image")
    p.add_argument("--baseline", default=None, help="eval JSON whose fleet-manager rows are drawn as reference lines")
    p.add_argument("--title", default="", help="figure title")
    a = p.parse_args(argv)
    rows = load(a.runs.split(","))
    s = np.array([r["step"] for r in rows]) / 1e6
    panels = [("orders_per_rh", "Orders per robot-hour", False), ("coll_per_rh", "Collisions per robot-hour", True)]
    if any(r.get("coll_overhead_per_rh", 0) + r.get("coll_rack_per_rh", 0) > 0 for r in rows):
        panels.append(("height", "Rack + overhead contacts per robot-hour", True))
    else:
        panels.append(("ped_viol_per_rh", "Fast near people (steps per robot-hour)", True))
    bl: dict[str, float | None] | None = None
    if a.baseline:
        with open(a.baseline) as f:
            res = json.load(f)["results"]
        bl = {}
        for key in ("orders_per_rh", "coll_per_rh", "ped_viol_per_rh"):
            vals = [v["metrics"][key] for k, v in res.items() if k.endswith("/fleet")]
            bl[key] = float(np.mean(vals)) if vals else None
        vals = [
            v["metrics"]["coll_rack_per_rh"] + v["metrics"]["coll_overhead_per_rh"]
            for k, v in res.items()
            if k.endswith("/fleet")
        ]
        bl["height"] = float(np.mean(vals)) if vals else None
    plt.rcParams.update({"font.size": 11})
    fig, axs = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.6))
    for ax, (key, title, logy) in zip(axs, panels, strict=True):
        if key == "height":
            y = [r["coll_rack_per_rh"] + r["coll_overhead_per_rh"] for r in rows]
        else:
            y = [r[key] for r in rows]
        ax.plot(s, smooth(y), color="#1d4ed8", lw=1.8, label="PPO self-play (training, smoothed)")
        ref = bl.get(key) if bl else None
        if ref is not None:
            ax.axhline(
                max(ref, 1e-2) if logy else ref,
                color="#6b7280",
                ls="--",
                lw=1.2,
                label="fleet-manager baseline (eval)",
            )
        if key == "coll_per_rh":
            ax2 = ax.twinx()
            ax2.plot(s, [r["wcoll"] for r in rows], color="#e0912f", lw=1.0)
            ax2.set_ylabel("collision weight (curriculum)", color="#e0912f")
        if logy:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("training steps (M)")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=9, loc="lower right")
    if a.title:
        fig.suptitle(a.title)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)


if __name__ == "__main__":
    main()
