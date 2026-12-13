"""PettingZoo-parallel style loop: one dict entry per robot ("env0/amr0", "env0/forklift0", ...).

    python examples/02_parallel_env.py

ParallelEnv follows the PettingZoo parallel API (pettingzoo itself is optional). Agents are only the
robots; people are simulated inside the C core. Nobody terminates individually: every map ends after
1200 steps (truncation), after which `penv.agents` is empty until the next reset().
"""

from collections import defaultdict

import gigalog

cfg = gigalog.SimConfig(mode="2d", n_envs=2, n_amr=4, n_fork=2, n_ped=4, threads=1)
penv = gigalog.make_parallel_env(cfg)
observations, infos = penv.reset(seed=900000)
print(len(penv.agents), "agents, e.g.", penv.agents[:3], "obs shape", observations[penv.agents[0]].shape)

returns = defaultdict(float)
n_steps = 0
for _ in range(200):
    if not penv.agents:  # all maps hit the time limit
        break
    actions = {a: penv.action_space(a).sample() for a in penv.agents}  # random policy
    observations, rewards, terminations, truncations, infos = penv.step(actions)
    n_steps += 1
    for a, r in rewards.items():
        returns[infos[a]["type"]] += r  # infos: {"type": "amr"|"forklift", "env": map index}

for kind, r in returns.items():
    print(f"summed reward of all {kind}s over {n_steps} steps: {r:.2f}")
print("orders so far:", penv.stats(clear=False)["orders"])
penv.close()
