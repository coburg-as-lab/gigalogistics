"""Build the results page (index.html) from eval JSONs and media folders.

    python -m gigalog.page --site site_out

Expects in site_out/: p1/ (phase 1 media), p3/ (phase 3 media), curves_p1.png, curves_p3.png and
numbers.json (template values), plus
<results>/phase{1,3}_{policy,baselines}.json in the repo, where <results> is $GIGALOG_RESULTS (default
"results").
"""

from __future__ import annotations

import argparse
import html
import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMS = ["hall", "yard", "site"]
# numbers.json keys whose values are HTML snippets; every other value is escaped.
RAW_KEYS = {
    "TABLE_SAFETY",
    "SAFETY_NOTE",
    "FORKS_NOTE",
    "DOCK_NOTE",
    "SCALE_NOTE",
    "VIDEOS",
    "GALLERY",
    "PLAYERS",
    "CURVES",
    "SIMULATED",
    "NOT_YET",
    "BASELINES",
    "CODE_NOTE",
    "P1_NOTE",
    "P3_NOTE",
    "TRAIN_NOTE",
    "LEDE",
    "COMPARISON",
    "CMP_NOTE",
}
CTRLS = [
    ("policy", "PPO self-play"),
    ("fleet2", "Fleet manager v2 (reservations)"),
    ("fleet", "Fleet manager"),
    ("dwb", "Nav2-style DWB"),
    ("safety", "Safety field"),
]


RESULTS = os.environ.get("GIGALOG_RESULTS", "results")
"""Results folder, relative to the repo root."""


def load(phase: int) -> dict[str, Any]:
    """Merge the baseline and policy results of one phase (missing files are skipped).

    Returns:
        ``{"<family>/<ctrl>": {"stats", "metrics"}}``.
    """
    res: dict[str, Any] = {}
    for f in (f"{RESULTS}/phase{phase}_baselines.json", f"{RESULTS}/phase{phase}_policy.json"):
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            with open(p) as fh:
                res.update(json.load(fh)["results"])
    return res


def table(res: Mapping[str, Any], height: bool = False) -> str:
    """HTML results table, one row per (family, controller), the best throughput per family in bold.

    Args:
        res: Results as returned by :func:`load`.
        height: Add the rack + overhead contact column (2.5D).
    """
    cols = [
        "Orders / robot-h",
        "Forklift orders / forklift-h",
        "Collisions / robot-h",
        "Collisions / 1k orders",
        "Person contacts / robot-h",
        "Fast near people / robot-h",
        "Stuck",
    ]
    if height:
        cols[4:4] = ["Rack + overhead contacts / robot-h"]
    out = [
        "<table class='stack'><thead><tr><th>Family · controller</th>"
        + "".join(f"<th>{c}</th>" for c in cols)
        + "</tr></thead><tbody>"
    ]
    for fam in FAMS:
        best = max((res.get(f"{fam}/{c}", {}).get("metrics", {}).get("orders_per_rh", 0) for c, _ in CTRLS))
        for c, name in CTRLS:
            r = res.get(f"{fam}/{c}")
            if not r:
                continue
            m = r["metrics"]
            cls = " class='fam'" if c == "policy" else ""
            o = m["orders_per_rh"]
            cells = [
                f"<b>{o:.1f}</b>" if o == best else f"{o:.1f}",
                f"{m.get('fork_orders_per_rh', 0):.1f}",
                f"{m['coll_per_rh']:.2f}",
                f"{m['coll_per_1k_orders']:.0f}",
            ]
            if height:
                cells.append(f"{m['coll_rack_per_rh'] + m['coll_overhead_per_rh']:.2f}")
            cells += [f"{m['coll_ped_per_rh']:.2f}", f"{m['ped_viol_per_rh']:.1f}", f"{100 * m['stuck_frac']:.1f}%"]
            out.append(
                f"<tr><td{cls}>{fam.capitalize()} · {name}</td>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"
            )
    out.append("</tbody></table>")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    """Command-line entry point: fill the template and write ``<site>/index.html``."""
    p = argparse.ArgumentParser(prog=prog, description=__doc__.strip().splitlines()[0])
    p.add_argument(
        "--site", required=True, help="site folder with media, curves and numbers.json; index.html is written there"
    )
    p.add_argument(
        "--template",
        default=os.path.join(ROOT, "docs", "page", "page_template.html"),
        help="HTML template with {{KEY}} placeholders",
    )
    a = p.parse_args(argv)
    with open(a.template) as f:
        t = f.read()
    r1, r3 = load(1), load(3)
    t = t.replace("{{TABLE_P1}}", table(r1)).replace("{{TABLE_P3}}", table(r3, height=True))
    numbers_path = os.path.join(a.site, "numbers.json")
    if not os.path.isfile(numbers_path):
        raise SystemExit(
            f"{numbers_path} not found: the site folder needs a numbers.json with the template values "
            '(a JSON object such as {"TITLE": "...", "LEDE": "..."}; keys are the {{KEY}} placeholders of the template)'
        )
    with open(numbers_path) as f:
        numbers = json.load(f)
    for k, v in numbers.items():
        raw = k in RAW_KEYS
        t = t.replace("{{" + k + "}}", str(v) if raw else html.escape(str(v)))
    with open(os.path.join(a.site, "index.html"), "w") as f:
        f.write(t)
    print("wrote", os.path.join(a.site, "index.html"))


if __name__ == "__main__":
    main()
