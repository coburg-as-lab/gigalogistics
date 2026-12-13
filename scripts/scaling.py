"""Robustness / fleet-scaling study: evaluate controllers on held-out maps while the number of
AMRs, forklifts and people varies (one factor at a time plus a dense-traffic stress case).

python scripts/scaling.py --mode 0 --ctrls safety,dwb,fleet --out results/scaling/bl_2d.jsonl
GIGALOG_SHIELD=1 GIGALOG_ASSIST=1 python scripts/scaling.py --mode 1 --ckpt runs/v5_25d_final.pt \
    --ctrls policy --tag v2_25d_shield --out results/scaling/v2_25d_shield.jsonl

Writes one JSON line per (config, family, controller); already finished lines are skipped, so a
killed job can simply be restarted with the same command.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from gigalog.env import metrics
from gigalog.eval import run
from gigalog.policy import Policy, load_checkpoint

# name: (n_amr, n_fork, n_ped). Default eval fleet is 8 AMR + 5 forklifts + 4 people.
CONFIGS = {
    # fleet size (people fixed at 4, AMR:forklift ~ 8:5)
    "fleet3": (2, 1, 4),
    "fleet6": (4, 2, 4),
    "fleet13": (8, 5, 4),  # = standard eval
    "fleet20": (12, 8, 4),
    "fleet28": (17, 11, 4),
    "fleet40": (25, 15, 4),
    # people (fleet fixed at 13)
    "ped0": (8, 5, 0),
    "ped8": (8, 5, 8),
    "ped16": (8, 5, 16),
    "ped32": (8, 5, 32),
    # fleet mix (13 robots)
    "amr_only": (13, 0, 4),
    "fork_heavy": (4, 9, 4),
    # dense stress: big fleet + crowd
    "dense": (17, 11, 16),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=int, default=0)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--ctrls", default="safety,dwb,fleet")
    p.add_argument("--tag", default=None, help="name stored for the policy controller")
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--families", default="hall,yard,site")
    p.add_argument("--maps", type=int, default=16)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    model = None
    if a.ckpt:
        model = Policy()
        model.load_state_dict(load_checkpoint(a.ckpt)["model"])
        model.eval()
    shield = os.environ.get("GIGALOG_SHIELD", "0") == "1"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["config"], r["family"], r["ctrl"]))
    for cfg in a.configs.split(","):
        na, nf, npd = CONFIGS[cfg]
        for fam in a.families.split(","):
            for c in a.ctrls.split(","):
                base, mixed = (c.split("+") + [None])[:2]  # "policy+dwb": half the robots are another vendor's
                name = ((a.tag or base) + (f"+{mixed}" if mixed else "")) if base == "policy" else c
                if (cfg, fam, name) in done:
                    continue
                torch.manual_seed(a.seed)
                t0 = time.time()
                st = run(
                    base,
                    fam,
                    a.mode,
                    a.maps,
                    model if base == "policy" else None,
                    a.episodes,
                    a.threads,
                    mixed,
                    na,
                    nf,
                    npd,
                )
                m = metrics(st)
                rec = {
                    "config": cfg,
                    "n_amr": na,
                    "n_fork": nf,
                    "n_ped": npd,
                    "family": fam,
                    "ctrl": name,
                    "mode": a.mode,
                    "shield": shield if base == "policy" else None,
                    "ckpt": a.ckpt if base == "policy" else None,
                    "maps": a.maps,
                    "episodes": a.episodes,
                    "stats": st,
                    "metrics": m,
                }
                with open(a.out, "a") as fo:
                    fo.write(json.dumps(rec) + "\n")
                # fleet throughput: orders per hour for the whole fleet in one map
                fleet_h = m["orders_per_rh"] * (na + nf)
                print(
                    f"{cfg:10s} {fam:5s} {name:16s} orders/rh {m['orders_per_rh']:6.1f} fleet/h {fleet_h:6.0f} "
                    f"coll/rh {m['coll_per_rh']:5.2f} ped/rh {m['coll_ped_per_rh']:4.2f} "
                    f"pedviol/rh {m['ped_viol_per_rh']:5.1f} stuck {100 * m['stuck_frac']:4.1f}% "
                    f"shield {100 * m['shield_frac']:4.1f}% ({time.time() - t0:.0f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
