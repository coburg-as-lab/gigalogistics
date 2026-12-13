"""Evaluate a trained checkpoint on held-out maps, shield on and shield off (rack guard only).

    python examples/03_evaluate_checkpoint.py [runs/v5_25d_final.pt]

The final checkpoints are not in git: copy runs/v5_2d_final.pt / runs/v5_25d_final.pt into runs/ first
(docs/REPRODUCE.md). The published numbers use maps=16 and 4 (shield on) / 2 (shield off) episodes;
this example uses 2 maps and 1 episode per family so it finishes in a few minutes on one thread.
"""

import sys

import gigalog

ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/v5_25d_final.pt"
policy = gigalog.load_policy(ckpt)  # callable obs -> actions; .ped_obs comes from the checkpoint
mode = "2.5d" if policy.args.get("mode", 1) == 1 else "2d"  # checkpoints store their training flags

shield_on = gigalog.SimConfig(mode=mode, shield=True, assist_lift=True, threads=1)
shield_off = shield_on.replace(static_only=True)  # no people/vehicle shield, rack guard kept

for name, cfg in (("shield on", shield_on), ("shield off", shield_off)):
    # seed=0 makes the sampled policy actions reproducible (None = unseeded, like the old CLI)
    res = gigalog.evaluate(policy, cfg, maps=2, episodes=1, seed=0)
    for row, r in res["results"].items():  # row = "<family>/policy"
        m = r["metrics"]
        print(
            f"{name:10s} {row:12s} orders/rh {m['orders_per_rh']:5.1f}  coll/rh {m['coll_per_rh']:5.2f}  "
            f"fast-near-people/rh {m['ped_viol_per_rh']:5.1f}  shield {100 * m['shield_frac']:4.1f}%"
        )
