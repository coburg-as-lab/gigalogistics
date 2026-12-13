"""Render a still (.jpg) or clip (.mp4) following the forklift with the highest lift in a recorded replay.

python scripts/lift_shots.py FAMILY REP EL DIST OUT [AZ]
Replays are read from $MEDIA_DIR (default media/p3); run from the repo root.
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gigalog.media import best_lift

fam, rep, el, dist, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
D = os.environ.get("MEDIA_DIR", "media/p3")
with open(f"{D}/{fam}.json") as f:
    data = json.load(f)
# a replay file holds one replay (gigalog replay) or a list of them (record_replay with several seeds)
if isinstance(data, dict):
    if rep != 0:
        sys.exit(f"{D}/{fam}.json holds a single replay; use REP 0")
    r = data
else:
    r = data[rep]
ag, t, z = best_lift(r)
dt = r["meta"]["dt"]
print(fam, rep, ag, t * dt, z)
args = [
    "node",
    "viewer/render_video.mjs",
    "--html",
    f"{D}/{fam}.html",
    "--rep",
    str(rep),
    "--cam",
    "follow",
    "--agent",
    str(ag),
    "--az",
    (sys.argv[6] if len(sys.argv) > 6 else "35"),
    "--el",
    el,
    "--dist",
    dist,
    "--size",
    "1600x900",
]
if out.endswith(".jpg"):
    args += ["--still", out, "--t0", str(max(0, t * dt - 1.0))]
else:
    args += [
        "--out",
        out,
        "--t0",
        str(max(0, t * dt - 14)),
        "--t1",
        str(t * dt + 8),
        "--fps",
        "30",
        "--speed",
        "1.5",
        "--size",
        "1280x720",
    ]
subprocess.check_call(args)
