# Glossary

The terms below are used with these meanings in the code, the docs and the result files.
Where a term has a code name, it is given in `code`.

## Agents

| Term | Meaning |
|---|---|
| **agent** | Anything that moves in a map: a robot or a person. The C core stores both in `Env.ag[]` (robots first, then people). |
| **robot** | A vehicle: an AMR or a forklift. Only robots have observations, actions, rewards and stats. In the Python env APIs "agent" means a robot, because people are not exposed there (`VectorEnv.num_agents` counts robots). |
| **AMR** | Autonomous mobile robot: a small unicycle-drive robot that lifts a pallet from below. It serves floor stations only. Type `AMR`, `"amr"`. |
| **forklift** | A three-wheel counterbalance forklift truck with a mast and forks. It serves every station kind. Type `FORK`, `"forklift"`. |
| **person**, **pedestrian** | A scripted person on foot (type `PED`). People are simulated inside C, have no observations or actions and are not "agents" of the Python envs. "Person" is used in prose, "ped" in code and stat names (`coll_ped`, `n_ped`, `ped_gov`). |
| **fleet** | The robots of one map. The standard evaluation fleet is 8 AMRs, 5 forklifts and 4 people. |

## Maps and time

| Term | Meaning |
|---|---|
| **map** | One procedurally generated layout (or a custom one) with its own fleet and RNG; one entry of the batch (`Env` in C, "env" in `n_envs`, `env0/amr0`). |
| **layout** | A fixed map described in a YAML file instead of the procedural generator ([LAYOUTS.md](LAYOUTS.md)). Spawns, orders and people still vary per episode. |
| **family** | The kind of map: `hall` (indoor), `yard` (outdoor) or `site` (a hall joined to a yard by gates). |
| **mode** | `2d` (mode 0: footprints on a plane, scripted fork lifting) or `2.5d` (mode 1: vertical spans, the policy drives the mast). |
| **step** | One simulation step of `DT` = 0.2 s. |
| **episode** | 1200 steps (240 s). Then the map is regenerated in place (time-limit truncation). |
| **held-out maps** | Map seeds 900000 and above, used only for evaluation. Map i of episode ep has seed 900000 + 1000·ep + i. |

## Stations, orders and handling

| Term | Meaning |
|---|---|
| **station** | A place where a pallet is picked up or set down: a load-centre position, a height `z` and a face (the heading of a forklift engaging it). Kinds: rack slot, floor, trailer, block stack (`ST_RACK`, `ST_FLOOR`, `ST_TRAILER`, `ST_BLOCK`). |
| **slot** | A station inside a pallet rack at one of its levels (a "rack slot"). Used loosely for any storage station with a height (rack, trailer bed, stack top). |
| **pallet** | The load. A station holds at most one (`Station.pal`). A standing floor pallet is a solid obstacle. |
| **order** | A (pick station, drop station) pair given to one robot. An order is **completed** when the drop finishes; throughput counts completed orders. |
| **pick**, **drop** | The two halves of an order: taking the pallet at the pick station, setting it down at the drop station. |
| **interact** | Action head 3: the robot's request to start a pick or drop. It starts handling only if the interact conditions hold (see [SIM_RULES.md](SIM_RULES.md#rules)). |
| **handling** | The scripted pick/drop sequence that runs after a successful interact: 10 steps at the station for an AMR, the staged turn-in / insert / lift / back-out for a forklift. The robot's actions are ignored while it handles. |
| **approach point** | The forklift body pose with its load centre exactly at the station. |
| **pre-dock pose** | The pose 1.0-3.5 m in front of the approach point, on the station axis, where the forklift handling starts its straight insert and ends its back-out. |
| **docking** | Lining a forklift up with a station so that handling can start: lenient (default, within 2 m of the approach point) or strict (`dock`, `dock_pre`). |
| **assist** (`assist_lift`) | In 2.5D, the handling moves the forks to the slot level itself, so the policy does not have to lift exactly before interacting. In 2D lifting is always scripted. |
| **dispatcher** (`dispatch`) | Optional central order pool that assigns orders by route distance (greedy, optionally with Hungarian re-assignment). Off by default: each robot then draws its own random orders. |

## Controllers

| Term | Meaning |
|---|---|
| **controller** | What drives a robot: `policy` or one of the baselines (`ctrl` per robot; `CTRL` in `gigalog/env.py`). |
| **policy** | The shared PPO network (`gigalog/policy.py`) that drives every policy robot from its own observation. |
| **checkpoint** | A `.pt` file written by training: `{"model", "step", "args", "dock_u"}`. The final ones are `runs/v5_2d_final.pt` and `runs/v5_25d_final.pt`; the shield-off safety ones are `runs/r3_25d_safe.pt` and `runs/r3b_2d_safe.pt`. |
| **baseline** | A scripted controller in C that stands for what warehouses run today: `safety` (certified safety-field vehicle), `dwb` (Nav2-DWB-style local planner), `fleet` (central fleet manager with zone locks), `fleet2` (fleet manager with space-time reservations). |
| **tuned parameters** | The 36 per-controller baseline parameters (`BP_*`) found by cross-entropy search (`gigalog tune`), stored in `results/tuned_params.json`. |
| **caution** | A per-robot value in [0, 1] that is part of the observation and scales the safety costs. Training samples it; evaluation uses 0.5. |

## Safety layers

| Term | Meaning |
|---|---|
| **safety layer** | The scanner-style protective field, warning field and people speed zones (`safety_fields` + `static_guard` in C) that every baseline drives with. |
| **shield** | The safety layer plus the exact one-step guard (`exact_guard`), run under the policy's command when `shield` is on. Every intervention costs reward and is counted in the `shield` stat. "Shield on" is the headline evaluation protocol. |
| **static-only guard** | Only the rack/obstacle part of the shield (`static_guard` and the static part of the exact guard, `static_exact_guard`), without the people/vehicle fields and the e-stop. The **static-only** protocol (`--static-only`) drives every policy robot with just this guard; it measures how safe the policy is by itself. |
| **shield dropout** | Training option: a robot drives without the shield for a whole episode with probability 1 - `shield_p`, but still pays the "virtual" shield cost. |
| **governor** (`ped_gov`) | The people speed governor for unshielded policy robots: it caps the commanded speed by the distance to the nearest person (level 1), and also stops for a person just ahead (level 2). |
| **standoff** | Two policy robots standing still next to each other, each waiting for the other. With `standoff` on (default) the **standoff breaker** sends one of them a **make-way** request: a short scripted manoeuvre away from the other robot. The same planner gives a **standoff nudge** to a policy robot that has stood still for 12 s, and clears a robot that blocks a handling forklift. |
| **no-progress watchdog** | Part of `standoff`: a policy robot that has not got 0.5 m closer to its target along the route for 30 s gets an 8 s **recovery** in which the DWB local planner drives it along its route. |
| **fault split** | Reward option (`fault_split`, `--fault-split`): in a robot-robot collision the robot that did not drive into the other pays 10 % of the collision cost. |
| **lagm** | Adaptive cost multiplier of training (`--lag_target`) on the collision and shield costs, saved in checkpoints. |

## Metrics

| Term | Meaning |
|---|---|
| **robot-hour** (rh) | One robot driving for one hour of simulated time: `robsteps · 0.2 / 3600`, summed over all robots. Rates are pooled: total events / total robot-hours. |
| **orders/rh** | Completed orders per robot-hour, the throughput metric. |
| **collision** | A contact event of a robot with a static obstacle, another agent, a person, an overhead obstacle or a rack (forks/load). It counts once while the contact lasts. |
| **fast-near-people** (`pedviol`) | A robot step with a person within 2.5 m while the robot drives faster than 0.8 m/s. Counted in steps, not events. |

Definitions of every metric: [EVALUATION.md](EVALUATION.md#metrics-gigalogmetricsstats).
