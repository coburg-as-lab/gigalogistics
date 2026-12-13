#!/usr/bin/env python3
"""Fill slides.html with numbers from an eval results dir and write the explainer shot list.

usage: make_explainer.py RESULTS_DIR STILLS_DIR OUT_DIR --reel reel.json [--audit before,after]
RESULTS_DIR holds phase1/phase3_{policy,baselines}.json (shield on) and p1/p3_static.json,
v2_2d/v2_25d_static.json (shield off). Writes OUT_DIR/slides.html and OUT_DIR/explainer.shots.json.
"""

import argparse
import json
import os
import pathlib

FAM = ["hall", "yard", "site"]
BASES = ["safety", "dwb", "fleet"]


def metric(d, fam, who, m):
    r = d["results"].get(f"{fam}/{who}")
    return r["metrics"][m] if r else None


def load(p):
    return json.load(open(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("stills")
    ap.add_argument("out")
    ap.add_argument("--reel", required=True, help="adapted showreel shot list (players next to it)")
    ap.add_argument("--audit", default="1515,0", help="through-steps before,after (2.5D)")
    ap.add_argument("--audit_note", default="")
    ap.add_argument("--bsuffix", default="", help="baseline file suffix, e.g. _tuned")
    ap.add_argument(
        "--limits", default="", help="json list of HTML bullets for the limits slide (overrides the computed ones)"
    )
    ap.add_argument(
        "--before", default="", help="older results dir with v2_25d_static.json + p3_static.json (shield-off history)"
    )
    ap.add_argument("--scale", default="", help="json file {robots,d2,d25} (default: robustness stream numbers)")
    a = ap.parse_args()
    R = pathlib.Path(a.results)
    p3, b3 = load(R / "phase3_policy.json"), load(R / f"phase3_baselines{a.bsuffix}.json")
    p1, b1 = load(R / "phase1_policy.json"), load(R / f"phase1_baselines{a.bsuffix}.json")
    global BASES
    BASES = [b for b in ("safety", "dwb", "fleet", "fleet2") if f"hall/{b}" in b3["results"]]
    NAMES = {"safety": "Safety field", "dwb": "Nav2-style DWB", "fleet": "Fleet manager", "fleet2": "Fleet manager v2"}
    D0 = {"names": ["PPO policy (shield on)"] + [NAMES[b] for b in BASES], "tuned": bool(a.bsuffix)}
    D = {"thru": [], "collOn": [], "collOff": [], **D0}
    for fam in FAM:
        ppo = metric(p3, fam, "policy", "orders_per_rh")
        bs = [metric(b3, fam, b, "orders_per_rh") or 0 for b in BASES]
        D["thru"].append({"family": fam.capitalize(), "values": [ppo] + bs, "ratio": ppo / max(bs)})
        # shield on: PPO vs the safest baseline (lowest collisions), 2.5D
        bc = [metric(b3, fam, b, "coll_per_rh") for b in BASES]
        D["collOn"].append(
            {
                "family": fam.capitalize(),
                "ppo": metric(p3, fam, "policy", "coll_per_rh"),
                "base": min(c for c in bc if c is not None),
            }
        )
        st = {}
        B = pathlib.Path(a.before) if a.before else R
        for tag, f in (("v2", B / "v2_25d_static.json"), ("v3", B / "p3_static.json")) + (
            (("v4", R / "p3_static.json"),) if a.before else ()
        ):
            if f.exists():
                st[tag] = metric(load(f), fam, "policy", "coll_per_rh")
        if len(st) >= 2:
            D["collOff"].append({"family": fam.capitalize(), **st})
    D["thru2d"] = [
        {
            "family": f.capitalize(),
            "ratio": metric(p1, f, "policy", "orders_per_rh")
            / max(metric(b1, f, b, "orders_per_rh") or 0 for b in BASES),
        }
        for f in FAM
    ]
    if a.scale:
        D["scale"] = load(a.scale)
    else:  # robustness workstream (streams/robustness/NOTES.md), v2 policies, shield on, pooled over families
        D["scale"] = {
            "robots": [3, 6, 13, 20, 28, 40],
            "d2": [1.30, 1.55, 2.14, 2.30, 2.93, 3.36],
            "d25": [1.35, 1.51, 1.83, 2.12, 2.26, 2.63],
        }
    # limits slide, from the numbers

    def fo(d, k):
        st = d["results"][k]["stats"]
        return st["fork_orders"] / (st["fork_steps"] * 0.2 / 3600)

    fk = [(f, fo(p3, f + "/policy"), max(fo(b3, f"{f}/{b}") for b in BASES)) for f in FAM]
    worst = max(D["collOn"], key=lambda c: c["ppo"] - c["base"])
    lim = [
        "The shield is a simulated scanner field, <b>not a certified safety function</b>, and it stays on in deployment."
    ]
    if worst["ppo"] > 1.3 * worst["base"] and worst["ppo"] - worst["base"] > 0.1:
        lim.append(
            f"Even with the shield, the {worst['family'].lower()} still sees more collisions than the safest {'tuned ' if a.bsuffix else ''}baseline ({worst['ppo']:.2f} vs {worst['base']:.2f} per robot-hour)."
        )
    lim.append(
        "Without the shield, collisions are far fewer than in v2 but still above the baselines, so the shield stays in the loop."
    )
    lim.append(
        "Forklift gains are smaller than AMR gains: "
        + ", ".join(f"{f} {p:.1f} vs {b:.1f}" for f, p, b in fk)
        + " forklift orders/h (policy vs best baseline)."
    )
    lim.append("No full 3D physics (load sway, tipping); no real maps or fleet data yet.")
    D["limits"] = load(a.limits) if a.limits else lim
    eps = p3.get("episodes", 1)
    beps = b3.get("episodes", 1)
    D["thruFoot"] = (
        f"16 held-out maps per family ({eps} episodes per map for the policy, {beps} for the {'tuned ' if a.bsuffix else ''}baselines), 240 s each, 8 AMRs + 5 forklifts + 4 people. All controllers share the same safety stack, slot locks and docking routine. 2.5D rules."
    )
    before, after = (int(x) for x in a.audit.split(","))
    D["audit"] = {"before": before, "after": after, "note": a.audit_note}
    D["img"] = pathlib.Path(a.stills).resolve().as_uri() + "/"
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = (pathlib.Path(__file__).parent / "slides.html").read_text()
    i, j = src.index("/*DATA*/"), src.index("/*END*/")
    (out / "slides.html").write_text(src[: i + 8] + json.dumps(D) + src[j:])
    print(json.dumps({k: D[k] for k in ("thru", "thru2d", "collOn", "collOff", "limits")}, indent=None))
    # footage: reuse the adapted showreel shots (their times are re-picked from each replay by adapt_shots.py)
    reel = load(a.reel)
    rel = os.path.relpath(pathlib.Path(a.reel).resolve().parent, out.resolve())

    def pick(pred, dur=None, **kw):
        for sh in reel["shots"]:
            if pred(sh):
                sh = dict(sh, html=os.path.join(rel, sh["html"]), **kw)
                if dur:  # trim to dur video seconds around the middle of the shot
                    sp = sh.get("speed", 1)
                    mid = (sh["t0"] + sh["t1"]) / 2
                    half = dur * sp / 2
                    if sh["t1"] - sh["t0"] > 2 * half:
                        sh["t0"], sh["t1"] = round(mid - half, 2), round(mid + half, 2)
                return sh
        raise SystemExit("no reel shot matches")

    def cap(sh):
        return sh.get("caption") or ""

    opening = next(
        (
            os.path.basename(x["html"])[:-5]
            for x in reel["shots"]
            if x.get("sbs") and x.get("mode") == "2d" and not os.path.basename(x["html"]).startswith("2d_")
        ),
        "hall",
    )
    opening = {"hall": "hall", "yard": "yard", "site": "site"}.get(opening, opening)

    def S(sid, dur):
        return {"type": "slide", "html": "slides.html", "slide": sid, "dur": dur}

    shots = [
        S("problem", 9),
        pick(
            lambda s: (
                s["html"].endswith("hall.html")
                and not s["html"].endswith("2d_hall.html")
                and s["camera"]["type"] == "overview"
                and not s.get("sbs")
            ),
            5,
            caption="One shared floor",
            sub="AMRs, forklifts and people · indoor hall · 3x speed",
        ),
        S("sim", 11),
        pick(
            lambda s: cap(s).startswith("Triplex"),
            6,
            caption="2.5D: the mast is part of the action space",
            sub="Fork height, slot levels and overhead obstacles are simulated · test scene",
        ),
        S("rl", 12),
        S("shield", 11),
        S("dock", 10),
        pick(
            lambda s: s["camera"]["type"] == "cam",
            6,
            caption="Onboard: policy drives to the slot, then the handling routine inserts and lifts",
        ),
        pick(lambda s: ("picks at" in cap(s) or "drops at" in cap(s)) and "hall" in s["html"], 7),
        S("train", 9),
        {
            "type": "card",
            "title": "Results",
            "subtitle": "16 held-out maps per family · 240 s each · same safety stack for every controller",
            "dur": 3,
        },
        S("thru", 9),
        pick(
            lambda s: s.get("sbs") and s.get("mode") == "2d" and not os.path.basename(s["html"]).startswith("2d_"),
            None,
            t0=0,
            t1=150,
            speed=7.5,
            score=True,
            mode="2d",
            camera={"type": "none"},
            caption=f"Same {opening}, same orders: PPO policy (left) vs fleet manager (right)",
            sub="Top-down · orders and collisions counted live · 7.5x speed",
        ),
        S("safety", 9),
        S("scale", 8),
        S("audit", 7),
        S("limits", 8),
    ]
    J = {
        "size": "1280x720",
        "fps": 30,
        "xfade": 0.5,
        "crf": 21,
        "title": {
            "title": "How it works",
            "subtitle": "GigaLogistics: one learned policy for forklifts and AMRs\nsharing the floor with people",
            "dur": 3.5,
        },
        "end": {
            "title": "GigaLogistics",
            "subtitle": "Self-play PPO · 2D and 2.5D simulator · safety shield · baselines from industry practice",
            "dur": 3.5,
        },
        "shots": shots,
    }
    (out / "explainer.shots.json").write_text(json.dumps(J, indent=1))
    print(
        "shots",
        len(shots),
        "approx",
        round(sum(x.get("dur") or (x["t1"] - x["t0"]) / x.get("speed", 1) for x in shots) + 7, 1),
        "s",
    )


if __name__ == "__main__":
    main()
