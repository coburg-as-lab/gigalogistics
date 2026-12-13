"""Record one map as a replay JSON and build the self-contained three.js viewer HTML.

    python examples/05_record_replay.py [runs/v5_25d_final.pt] [--steps 300]

Without a checkpoint the fleet-manager baseline drives. The JSON follows docs/REPLAY_SCHEMA.md;
viewer/build.py needs Node.js (it runs `npm install` for esbuild the first time).
"""

import argparse
import os
import subprocess
import sys

import gigalog

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("ckpt", nargs="?", default=None)
p.add_argument("--steps", type=int, default=300)  # 1200 = a full 240 s episode
p.add_argument("--out", default="media/example_hall")
a = p.parse_args()

policy = gigalog.load_policy(a.ckpt) if a.ckpt else None
mode = "2.5d" if policy is None or policy.args.get("mode", 1) == 1 else "2d"
cfg = gigalog.SimConfig(mode=mode, controller="fleet", shield=True, assist_lift=True, threads=1)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
rep = gigalog.record_replay(policy, cfg, family="hall", seed=900007, steps=a.steps, out=a.out + ".json", torch_seed=0)
print("recorded", len(rep["frames"]), "frames;", rep["meta"]["stats"])

subprocess.check_call(
    [
        sys.executable,
        os.path.join(ROOT, "viewer", "build.py"),
        a.out + ".json",
        "-o",
        a.out + ".html",
        "--title",
        rep["meta"]["title"],
    ]
)
print("open", a.out + ".html")
