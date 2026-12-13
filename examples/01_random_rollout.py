"""Random actions in the batched VectorEnv, then the standard metrics.

    python examples/01_random_rollout.py

VectorEnv works on all robots of all maps at once: obs is (num_agents, 220) float32, actions are
(num_agents, 4) ints [accel 0-4, steer 0-6, mast 0-2, interact 0-1] (see docs/SIM_RULES.md).
"""

import numpy as np

import gigalog

cfg = gigalog.SimConfig(
    mode="2.5d",
    n_envs=4,
    threads=1,  # 4 maps (families drawn from hall/yard/site)
    shield=True,
    assist_lift=True,
)  # random driving is much tidier with the shield
env = gigalog.make_env(cfg)
print("agents:", env.num_agents, "obs:", env.observation_space.shape, "actions:", env.action_space)

obs, info = env.reset(seed=900000)  # seeded: map i is built from seed + i
rng = np.random.default_rng(0)
nvec = np.asarray(env.action_space.nvec)  # [5, 7, 3, 2]
total_reward = 0.0
for _ in range(300):  # 300 steps = 60 s of simulated time (an episode is 1200)
    actions = rng.integers(0, nvec, size=(env.num_agents, 4)).astype(np.int32)
    obs, rew, term, trunc, info = env.step(actions)
    total_reward += float(rew.sum())

m = gigalog.metrics(env.stats())  # per robot-hour rates from the summed C counters
print(f"reward/robot-step {total_reward / (300 * env.num_agents):.4f}")
for k in ("orders_per_rh", "coll_per_rh", "ped_viol_per_rh", "stuck_frac", "shield_frac"):
    print(f"{k:16s} {m[k]:.3f}")
env.close()
