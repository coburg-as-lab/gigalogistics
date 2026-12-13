"""Replays, interactive players, stills and videos for a trained policy vs a baseline.

    python -m gigalog.media --ckpt runs/phase1/model.pt --mode 0 --out media/phase1 [--videos]

For each family it records the policy and a baseline on the same held-out map, bundles both into one
interactive player (viewer/build.py), and renders stills (and with --videos, clips) with the Playwright
renderer viewer/render_video.mjs. Needs Node.js for the viewer tools.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Sequence
from typing import Any

import torch

from .config import mode_arg
from .policy import Policy, load_checkpoint, policy_fn
from .replay import record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIEWER = os.path.join(ROOT, "viewer")
SEEDS = {"hall": 900007, "yard": 900011, "site": 900003}
"""Held-out map seed shown for each family."""


def node(*args: object) -> None:
    """Run viewer/render_video.mjs with the given arguments (converted to strings)."""
    subprocess.check_call(["node", os.path.join(VIEWER, "render_video.mjs")] + [str(a) for a in args])


def best_lift(rep: dict[str, Any], min_z: float = 1.0) -> tuple[int, int, float] | None:
    """Find the forklift pick or drop at the highest level in a replay (for follow-cam shots).

    Args:
        rep: Replay dict (docs/REPLAY_SCHEMA.md).
        min_z: Lowest load height in metres that counts as a lift.

    Returns:
        ``(agent, step, z)`` of the highest lift; without one at or above ``min_z``, the first forklift pick
        or drop; None if the replay has no forklift pick or drop at all.
    """
    types = [a["type"] for a in rep["agents"]]
    best = None
    for ev in rep["events"]:
        if (
            ev["type"] in ("pick", "drop")
            and types[ev["agent"]] == "forklift"
            and ev.get("z", 0) >= min_z
            and (best is None or ev["z"] > best[2])
        ):
            best = (ev["agent"], ev["t"], ev["z"])
    if best is None:
        for ev in rep["events"]:
            if ev["type"] in ("pick", "drop") and types[ev["agent"]] == "forklift":
                return ev["agent"], ev["t"], ev.get("z", 0)
    return best


BASELINE_NAMES = {"fleet": "Fleet manager", "dwb": "Nav2-style DWB", "safety": "Safety field"}
"""Display names of the baselines a policy can be shown next to."""
_STILL = "1600x900"
_CLIP = "1280x720"


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Command line of ``python -m gigalog.media``."""
    p = argparse.ArgumentParser(prog=prog, description=__doc__.strip().splitlines()[0])
    p.add_argument("--ckpt", required=True, help="policy checkpoint")
    p.add_argument("--mode", type=mode_arg, default=0, help="0 or 2d = 2D, 1 or 2.5d = 2.5D")
    p.add_argument("--out", default="media/phase1", help="output folder")
    p.add_argument("--baseline", default="fleet", help="baseline shown next to the policy: fleet, dwb or safety")
    p.add_argument("--families", default="site,hall,yard", help="comma-separated map families")
    p.add_argument("--videos", action="store_true", help="also render mp4 clips")
    p.add_argument("--steps", type=int, default=900, help="steps to record per replay (0.2 s each)")
    return p


def _follow(agent: int, el: float, dist: float) -> list[object]:
    """renderer arguments of the follow camera on ``agent`` (azimuth 35 deg, elevation ``el``, ``dist`` m)."""
    return ["--cam", "follow", "--agent", agent, "--az", 35, "--el", el, "--dist", dist]


def _lift_still(html: str, out: str, rep: int | None, agent: int, t0: float, el: float, dist: float) -> None:
    """Follow-cam still of ``agent`` at time ``t0`` s (``rep`` = replay index in the player, None = first)."""
    sel: list[object] = [] if rep is None else ["--rep", rep]
    node("--html", html, *sel, "--still", out, "--t0", t0, *_follow(agent, el, dist), "--size", _STILL)


def _lift_clip(html: str, out: str, rep: int | None, agent: int, t: float, el: float, dist: float) -> None:
    """Follow-cam clip of ``agent`` from 14 s before to 8 s after time ``t`` s, at 1.5x speed."""
    sel: list[object] = [] if rep is None else ["--rep", rep]
    node(
        "--html", html, *sel, "--out", out, *_follow(agent, el, dist),
        "--t0", max(0, t - 14), "--t1", t + 8, "--fps", 30, "--speed", 1.5, "--size", _CLIP,
    )  # fmt: skip


def _record_pair(model: Policy, fam: str, a: argparse.Namespace, tag: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record the policy and the baseline on the family's held-out map (:data:`SEEDS`)."""
    seed = SEEDS[fam]
    rp = record(
        policy_fn(model, greedy=False),
        fam,
        seed,
        mode=a.mode,
        steps=a.steps,
        label="ppo",
        title=f"PPO self-play · {fam} · {tag}",
    )
    rb = record(
        None,
        fam,
        seed,
        mode=a.mode,
        ctrl=a.baseline,
        steps=a.steps,
        label=a.baseline,
        title=f"Baseline ({BASELINE_NAMES[a.baseline]}) · {fam} · {tag}",
    )
    return rp, rb


def _build_player(replays: list[dict[str, Any]], fam: str, a: argparse.Namespace, tag: str) -> str:
    """Write ``<fam>.json`` and bundle it into the interactive player ``<fam>.html``; returns the html path."""
    js = os.path.join(a.out, f"{fam}.json")
    with open(js, "w") as f:
        json.dump(replays, f, separators=(",", ":"))
    html = os.path.join(a.out, f"{fam}.html")
    title = f"GigaLogistics · {fam} · {tag} · PPO vs {BASELINE_NAMES[a.baseline]}"
    subprocess.check_call(["python3", os.path.join(VIEWER, "build.py"), js, "-o", html, "--title", title])
    return html


def _policy_shots(html: str, rp: dict[str, Any], fam: str, a: argparse.Namespace) -> dict[str, Any]:
    """Overview still, the policy's highest lift (still and clip) and the side-by-side clip; returns the lift."""
    out: dict[str, Any] = {}
    lift = best_lift(rp)
    dt = rp["meta"]["dt"]
    overview = os.path.join(a.out, f"{fam}_overview.jpg")
    node("--html", html, "--still", overview, "--t0", 90, "--cam", "overview", "--size", _STILL)
    if lift:
        ag, t, z = lift
        el, dist = (58, 13) if a.mode == 0 else (30, 9)
        _lift_still(html, os.path.join(a.out, f"{fam}_lift.jpg"), None, ag, max(0, t * dt - 1.0), el, dist)
        out["lift"] = {"agent": ag, "t": t * dt, "z": z}
    if a.videos:
        node(
            "--html", html, "--out", os.path.join(a.out, f"{fam}_versus.mp4"), "--sbs", "--cam", "overview",
            "--t0", 0, "--t1", a.steps * dt - 1, "--fps", 24, "--speed", 8, "--size", "1920x540",
        )  # fmt: skip
        if lift:
            ag, t, z = lift
            _lift_clip(html, os.path.join(a.out, f"{fam}_lift.mp4"), None, ag, t * dt, 55, 13)
    return out


def _baseline_shots(html: str, rb: dict[str, Any], fam: str, a: argparse.Namespace) -> dict[str, Any]:
    """2.5D: the baseline's highest pick or drop (still, and clip with ``--videos``), for comparison."""
    bl = best_lift(rb)
    if not bl:
        return {}
    ag, t, z = bl
    dt = rb["meta"]["dt"]
    _lift_still(html, os.path.join(a.out, f"{fam}_lift_{a.baseline}.jpg"), 1, ag, max(0, t * dt - 1.0), 30, 9)
    if a.videos:
        _lift_clip(html, os.path.join(a.out, f"{fam}_lift_{a.baseline}.mp4"), 1, ag, t * dt, 30, 9)
    return {"lift_" + a.baseline: {"agent": ag, "t": t * dt, "z": z}}


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    """Command-line entry point (``python -m gigalog.media``): players, stills, clips and ``summary.json``."""
    a = build_parser(prog).parse_args(argv)
    torch.set_num_threads(2)
    os.makedirs(a.out, exist_ok=True)
    model = Policy()
    model.load_state_dict(load_checkpoint(a.ckpt)["model"])
    model.eval()
    tag = "2.5D" if a.mode == 1 else "2D"
    summary = {}
    for fam in a.families.split(","):
        rp, rb = _record_pair(model, fam, a, tag)
        html = _build_player([rp, rb], fam, a, tag)
        summary[fam] = {"ppo": rp["meta"]["stats"], a.baseline: rb["meta"]["stats"]}
        summary[fam].update(_policy_shots(html, rp, fam, a))
        if a.mode == 1:
            summary[fam].update(_baseline_shots(html, rb, fam, a))
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
