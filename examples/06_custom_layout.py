"""A custom map layout from YAML: validate it, run the baselines on it, and mix it with procedural maps.

    python examples/06_custom_layout.py

The format is in docs/LAYOUTS.md; layouts/minimal.yaml is the smallest example. Fleet sizes come from the
layout's `fleet` section, and every reset places the robots at random in their spawn zones.
"""

import gigalog

lay = gigalog.load_layout("layouts/minimal.yaml")
print(lay.summary())

# every map of the batch uses the layout; each reset draws new spawns and orders from the map's seed
cfg = gigalog.SimConfig(layout="layouts/minimal.yaml", n_envs=2, threads=1)
res = gigalog.run_baselines(cfg, controllers=("fleet", "dwb"), maps=2)
for key, r in res["results"].items():
    print(f"{key:14s} {r['metrics']['orders_per_rh']:5.1f} orders/rh  {r['metrics']['coll_per_rh']:.2f} coll/rh")

# a list is assigned round-robin: maps 0, 2 get the layout, maps 1, 3 procedural halls
mixed = cfg.replace(layout=["layouts/minimal.yaml", "procedural:hall"], n_envs=4)
env = gigalog.make_env(mixed, controller="fleet")
env.reset(seed=0)
print([(env.raw.map_dict(i)["family"], env.raw.map_dict(i)["width"]) for i in range(4)])
env.close()
