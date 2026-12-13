"""The three scripted baselines (C controllers, no torch needed), default and tuned parameters.

    python examples/04_baselines.py

safety = certified safety-field vehicle, dwb = Nav2-DWB-style local planner, fleet = central fleet
manager (fleet2 = reservation-based fleet manager). Baselines are deterministic per map seed.
"""

import os

import gigalog

cfg = gigalog.SimConfig(mode="2.5d", families=("hall",), shield=True, assist_lift=True, threads=1)
runs = {"default": cfg}
if os.path.exists("results/tuned_params.json"):  # tuned by gigalog.tune (process-global in the C core)
    runs["tuned"] = cfg.replace(baseline_params="results/tuned_params.json")

for name, c in runs.items():
    res = gigalog.run_baselines(c, controllers=("safety", "dwb", "fleet"), maps=2, episodes=1)
    for row, r in res["results"].items():
        m = r["metrics"]
        print(
            f"{name:8s} {row:12s} orders/rh {m['orders_per_rh']:5.1f}  coll/rh {m['coll_per_rh']:5.2f}  "
            f"stuck {100 * m['stuck_frac']:4.1f}%"
        )
