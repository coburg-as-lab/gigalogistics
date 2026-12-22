# Simulation rules

This page describes what the C core (`csrc/gigalog.c` and the modules in `csrc/core/` and `csrc/baselines/`, see [csrc/README.md](../csrc/README.md)) simulates.
Everything here was read off the code. If this page and the code disagree, the code is right; please fix the page.
Terms are defined in the [glossary](GLOSSARY.md); the order in which one step applies these rules is in [ARCHITECTURE.md](ARCHITECTURE.md#one-simulation-step).

Units: metres, radians, seconds. World frame: x to the right, y down the map, z up. Heading 0 points along +x,
and a positive heading change turns toward +y.

## Time, episodes, maps

| | |
|---|---|
| Time step `DT` | 0.2 s |
| Episode `EP_STEPS` | 1200 steps (240 s). At the end every robot gets `terminal = 1` and the map is regenerated (training). An env in recording mode stops instead. |
| Collision grid | 0.25 m cells, at most 96 x 64 m (384 x 256 cells). Per cell: floor obstacle top (`occ`, dm), overhead obstacle bottom (`ovh`, dm), rack index (`rk`), zone kind (`zn`). |
| Navigation grid | 0.5 m cells, three layers (AMR, forklift, person). Obstacles are inflated by 0.55 / 0.95 / 0.3 m. In 2.5D an overhead obstacle lower than 1.6 / 2.3 / 1.9 m also blocks the layer. |
| Routing | Every agent has its own Dijkstra distance field from its goal (8-connected, uint16 decimetres). The waypoint is 4 cells (AMR) or 5 cells (forklift) down the steepest descent. Standing floor pallets (other than the one at the goal) block routes, inflated by 0.5 m. |
| Agents per map | at most 64 agents in total (robots + people; `MAX_AG`). Larger fleets are rejected with a `ValueError`. |

### Map families (procedural, from the env's seed)

| Family | Size (m) | Content |
|---|---|---|
| `hall` (indoor) | 40-50 x 36-44 | Walls 8 m high. Rack rows with 3 levels (0, 1.5, 3.0 m) or 4 levels (0, 1.6, 3.2, 4.8 m): the first row single-deep (1.2 m), later rows back-to-back (2.4 m) with probability 0.7. Aisles between rows are 5.6-6.2 m wide; 1 or 2 cross aisles (4.6 m) split each row (2 when the rack span exceeds 28 m). Each bay (about 2.7 m) gets a station on each aisle face with probability 0.45, at a random level; a single-deep bay gets at most one station (it has only one pallet position). A dock strip of 8 floor stations along the bottom wall. A mezzanine (deck at 2.5-2.8 m) with three conveyor ends (AMR floor stations). Up to two ducts across the first cross aisle (bottom 2.6-3.3 m) and a pipe bridge (3.0-3.6 m). A walkway along the left wall. |
| `yard` (outdoor) | 48-60 x 38-46 | A 2 m fence with an open gate. Up to 7 trailers (bed at 1.2 m, 10.5-13.6 m long) with a station at the rear door. A canopy over the dock apron (bottom 4.6-5.2 m). A pipe bridge (3.2-3.8 m) on columns. Rows of block stacks 1-3 pallets high (1.25 m per pallet), picked from the top. Marshalling and buffer-lane floor stations. A container, light poles and a walkway. |
| `site` | 86-96 x 48-56 | A hall (42-48 % of the width) whose right wall has two 4 m gates with lintels (3.3-3.8 m), next to a yard, with a walkway in front of the gates. |

The generator is `gen_hall` / `gen_yard` / `gen_map` in `csrc/core/map.h`. A map can instead get a fixed
**custom layout** from a YAML file ([LAYOUTS.md](LAYOUTS.md)). It is built from the same elements and goes
through the same rasterisation and station checks below; only its spawns can be limited to spawn zones and
points, and its people goals to goal zones.

When the map is built, stations are dropped from use in these cases:

- the forklift approach point is unreachable;
- the mast at handling height would hit an overhead obstacle there;
- no pre-dock pose fits (see below);
- the station is a floor spot whose pallet would block the approach lane of a rack slot or trailer.

AMRs serve floor stations only. Forklifts serve every remaining kind: rack slot, floor, trailer and block stack.

## Agents

| Agent | Dynamics | Footprint | Speed limit |
|---|---|---|---|
| AMR | Unicycle. The yaw-rate command is slew-limited to 3 rad/s². | 1.0 x 0.7 m, 0.35 m tall. Loaded: 1.2 x 0.8 m, top at 1.5 m. | 1.5 m/s indoors, 2.0 m/s outdoors. Reverse at most 0.3 m/s. |
| Forklift | Three-wheel counterbalance truck. The steered rear wheel is limited to ±1.4 rad (80°) and slews at 2.5 rad/s. The drive axle sits 0.5 m ahead of the body centre, wheelbase 1.4 m. At full lock the truck pivots about the drive axle. | Body 2.2 x 1.1 m, overhead guard 2.15 m. Forks 1.15 m (0.75 m wide) in front of the body. Load 1.2 x 0.9 x 1.0 m, centred 1.75 m ahead of the body centre. | 2.8 m/s indoors, 4.2 m/s outdoors. x0.8 when loaded. At most 1.0 m/s with the forks above 0.5 m. Reverse at most 1.8 m/s, or 0.8 m/s with the forks above 0.5 m. |
| Person | Scripted (see below) | Disc of radius 0.25 m, 1.8 m tall | Wants 1.3 m/s, capped at 1.4 m/s |

"Indoors" means the agent is on an indoor zone. In hall and site maps it also covers the walkway when x < W/2.

### Mast (forklifts)

- Mast top = 2.1 m + max(0, fork_z - 0.15).
- **2D (mode 0):** the forks stay at travel height (0.1 m empty, 0.15 m loaded). Lifting happens only inside the scripted handling sequence.
- **2.5D (mode 1):** the policy commands a mast **set-point** (see the action space). The forks move at 0.4 m/s empty or 0.3 m/s loaded, within 0-5.8 m.
- **Mast interlock** (policy and baselines): the mast does not lift when the mast top + 0.15 m would exceed the overhead clearance above the truck footprint. It also does not move when the forks or load would then collide (for example lifting into a rack).

### People

People are scripted, and they are not part of the observation/action arrays.

- Each person walks toward a random goal on the person nav layer and prefers walkways. A person takes a new goal on arrival, after 600 steps, or after moving less than 0.6 m in 6 s.
- A person stops when a moving vehicle is ahead within the stop distance (1.6 m, or 0.8 m for the 30 % of "careless" people). A person sidesteps a vehicle that is standing.
- A step may not touch a static obstacle or any vehicle footprint, so people walk around parked trucks instead of freezing. A sidestep of 1 rad or more is kept for 2 s.
- A person who keeps walking back the way they came picks another goal.

## Rules

All rules are always on, except the ones marked with their setting (`standoff`, `dock`, `dock_pre`, `assist_lift`, `dispatch`; see [CONFIG.md](CONFIG.md)).

These are the final rules: the round-2 rules of 12 Dec (04:30 and 08:15 UTC snapshots) plus the wide-hall
changes of the final snapshot (12:15/12:20 UTC: wider aisles and halls, one station per single-deep bay,
early end of a blocked back-out, standoff nudge for a robot standing still). See [CHANGELOG.md](../CHANGELOG.md).

- **Solid forks.** The forks and load are solid boxes. While driving they may not enter rack, block-stack or trailer cells.
  - In 2.5D the one exception is forks carried above the top of a block stack. They still hit overhead obstacles there.
  - Only the handling assist inserts the forks into the served slot, and it is not collision-checked.
- **Vertical spans (2.5D).**
  - The body occupies [0, top]. Its top is 2.15 m or the mast top for a forklift, 0.35 m or 1.5 m for an AMR, and 1.8 m for a person.
  - A floor obstacle collides when the span starts below its top.
  - An overhead obstacle (duct, pipe bridge, lintel, mezzanine, canopy) collides when the span ends above its bottom.
  - The mast and a raised load hit overhead obstacles.
- **Collision kinds:** `static`, `agent`, `ped`, `overhead`, `rack` (forks or load in a rack-like cell).
  - A robot that collides is put back to its previous pose and stopped.
  - A contact counts once while it lasts (`coll_flag`). The collision *cost* is paid on every contact step.
  - A person collision counts against the vehicle only if the vehicle moves toward the person at more than 0.1 m/s.
  - Two robots (or a robot and a person) that already touch may move apart. Such a step is neither reverted nor counted again.
- **Pallets.**
  - When an order is handed out, a pallet appears at its pick station.
  - Standing floor pallets are solid for forklift bodies, forks and loads, and for AMR bodies and loads. The exceptions are the robot's own pick while it drives to it, and a pallet the robot is already standing on (`ghost_st`, `last_st`).
  - Occupancy (`Station.pal`) also covers rack slots and stack positions.
  - A robot is never sent to drop onto an occupied target. If its target fills up after the order was handed out, the drop target is swapped for a free one of the same goods flow (`retarget_drop`).
  - A pallet is not set down onto a floor spot that another robot overlaps.
- **Orders.**
  - Each robot gets random (pick, drop) pairs from the stations of its type.
  - A station that is another robot's open pick or drop is not handed out.
  - Forklift orders move goods between storage (rack, block stack) and floor/trailer stations.
  - Optional dispatcher (`dispatch`): an order pool with one open order per robot of the type. `2` takes the nearest pick by route distance, with an ageing bonus of 0.2 m per s of order age. `1` does the same and also re-assigns the robots still driving empty every 25 steps with the Hungarian method (15 m hysteresis).
- **Interact (start a pick/drop).** The robot must be nearly stopped (|v| ≤ 0.3 m/s), and the conditions below must hold.
  - AMR: centre within 0.5 m of the station.
  - Forklift, lenient (default): body within 2.0 m of the approach point (the body pose with the load centre at the station), any heading.
  - Forklift, strict docking (`dock = (r, h)`): within r of the approach point and within h rad of the station face.
  - Forklift, strict + `dock_pre`: on the station axis (lateral offset < r), anywhere from 2 m in front of the approach point to r past it, facing the station within h.
  - 2.5D without `assist_lift`: the forks must already be at the slot level. For a pick that is [z - 0.10, z + 0.20], for a drop [z - 0.05, z + 0.35].
  - Handling does not start in these cases:
    - the drop target holds a pallet;
    - no pre-dock pose is free;
    - the robot yielded to another handling forklift in the last 40 steps.
- **Staged handling assist (forklift).** Stages 1-4 are scripted:
  1. Turn from the current pose onto the station axis at the pre-dock pose P, while the mast goes to the handling level. P is 1.0-3.5 m in front of the approach point, where the truck fits empty, loaded, and in the end state. With `dock_pre` the mast lifts in place first, then the truck turns in.
  2. Insert straight to the approach point at 0.4 m/s.
  3. Lift off or set down: ±0.12 m over 5 steps (2.5D) or 7 steps (2D).
  4. Back straight out to P.

  The truck then has control again, at P facing the slot.
  - Handling level: with `assist_lift` (or in 2D) it is z + 0.05 (pick) or z + 0.15 (drop). Without `assist_lift` in 2.5D it is the current fork height.
  - The assist waits while another agent is in the way of its motion: 0.2 m clearance to moving agents and people, 0.05 m to a standing vehicle.
  - With `standoff` on, a policy forklift that is still turning in (stage 1) reverses out and gives up in two cases. Either it has waited more than 15 steps for another handling (and it is the lower-priority one: the other is not turning in, or both are and this one has the higher index), or it has waited more than 50 steps for anything. It runs stage 1 backwards to its start pose and may not start handling again for 40 steps.
  - **Early end of a blocked back-out** (always on, any controller): a forklift in stage 4 that has been blocked for more than 15 steps (3 s) ends its handling where it stands, if its forks and load are already clear of all static geometry there. The rest of the back-out is ordinary driving.
- **AMR handling:** 10 steps (2 s) at the station.
- **Standoff breaker / make-way** (`standoff`, default on; `--no-standoff` turns it off; applies to policy robots only):
  - Two robots that have both stood still for 30 steps (6 s), outside handling and within 4 m of each other, are in a standoff. One of them gets a 30-step make-way request.
    - It is the one that can actually drive away, or the higher-numbered one if both can.
    - Among straight, arc and turn-on-the-spot motions it takes the one that is free of static obstacles for 1.6 s and ends farthest from the other robot.
  - **Standoff nudge:** a policy robot that has stood still (|v| < 0.02 m/s, outside handling) for 60 steps (12 s), with or without another robot nearby, gets a 15-step make-way manoeuvre away from its own position. This frees, for example, a robot pointing the wrong way in a cross aisle where the guard stops every turn.
  - A standing policy robot that blocks a handling forklift for more than 10 steps gets a 20-step make-way request, and may not start a handling of its own for 60 steps.
  - The make-way motion replaces the robot's action (interact is off). The safety layer and shield still apply. If no motion opens the gap, the robot brakes.
  - **No-progress watchdog** (16:05 snapshot): a policy robot that has not got 0.5 m closer to its target along the route for 150 steps (30 s) gets a 40-step (8 s) **recovery**: its accel and steering commands are replaced by the DWB local planner's (mast and interact stay the policy's), following the route at up to min(speed limit, 1 m/s), as Nav2's recovery behaviours would. Handling, a new target, or being within 1.5 m of the target restarts the 30 s. A make-way manoeuvre takes precedence over a running recovery (whose steps still count down, also during handling).
  - Unshielded robots (shield dropout, `static_only`) keep the full `exact_guard` during make-way and recovery moves: those moves are scripted, not the policy's.
- **Speed caps:** the agent speed limits above (indoor/outdoor, loaded, raised forks), plus the people rules in the shield and the baselines.
- **Site rule (2.5D):** driving a loaded forklift with the forks above 0.6 m at more than 0.3 m/s outside handling costs reward and counts as `highload`.

## Safety layers

| Layer | What it does | Who uses it |
|---|---|---|
| `safety_fields` | **Protective field:** one step with the command, then braking at 0.9 x max decel (AMR 1.5, forklift 2.5 m/s²), must stay clear of other agents with a 0.18 m pad; otherwise full brake. **Warning field:** braking at 0.45 x decel with a 0.45 m pad; on a hit the speed is capped at 0.5 (AMR) / 0.8 (forklift) m/s. **People zone:** cap 0.6 m/s within 3 m of a person, 1.2 m/s within 6 m. Loaded forklift with forks > 0.6 m: cap 0.3 m/s. AMRs do not swing into someone when turning on the spot. | baselines; policy with the shield |
| `static_guard` | The command must leave a static-collision-free braking path. Otherwise it tries 8 steering alternatives at the commanded and at braking acceleration, else it brakes. | baselines; shielded policy; with `keep_static`, unshielded policy robots (the **static-only guard**) |
| `exact_guard` | Exact one-step prediction with the real dynamics against every agent (0.1 m margin, other robots extrapolated one step) and static geometry, plus "can still stop after this step". If that fails it brakes (it allows only motions that open the gap when already in contact). | shielded policy; baselines when the shield flag is on; unshielded policy robots during make-way and recovery moves |
| `exact_guard` v2 (`guard_twist`, opt-in) | Closes the gaps that let shielded robots touch while turning next to a handling forklift. Other agents are predicted with their full last motion, turning and load handling included; robots that already chose their command this step are predicted with that command; the margin is 0.16 m (8 cm per side); the check also covers the pose after the hardest stop (up to 3 steps, until speed and turn rate are gone); and near contact a turn may not swing a corner into the neighbour. A handling forklift keeps its 0.2 m clearance also from a vehicle turning on the spot. | same as `exact_guard`, with `--guard-twist` |
| `static_exact_guard` | The static part of `exact_guard`: exact one-step prediction against static geometry only (racks, stacks, walls, pallets), plus "can still stop clear of it after this step"; otherwise it brakes, keeps the wheel and holds the mast. A robot already touching static geometry may make a move that ends clear of it. Not during handling. | with `keep_static`, unshielded policy robots, after `static_guard` |
| `safe_filter` | Footprint-rollout collision monitor (static map) with steering/speed alternatives | baselines only |
| people governor (`ped_gov`) | For **unshielded** policy robots: never command more than the people speed cap: 0.6 m/s within 3 m, rising linearly to 1.2 m/s at 6 m, then +0.5 m/s per m. The distance used is the smaller of the current one and a 1.6 s constant-velocity prediction. `ped_gov >= 2` also stops when a person is within 1 m ahead of the footprint edge, in a corridor 0.5 m wider than the body on each side, now or 0.6 s ahead. | policy, opt-in |

**Shield (policy).** With `shield` on, a policy robot runs `safety_layer` and then `exact_guard`.
Each intervention costs reward: d = |Δacc|·DT + 0.3·|Δsteer|, and if d > 0.05 the robot pays w_shield · min(d, 1).
Shielded interventions also increment the `shield` statistic.
**Shield dropout** (training) works per robot and episode: a robot drives *unshielded* with probability 1 - `shield_p` (only when 0 < shield_p < 1).
It still pays the cost the shield would have charged (the "virtual shield cost").
With `keep_static` it keeps `static_guard` and `static_exact_guard`, so it never drives into static geometry (16:05 snapshot; before, `static_guard` alone let a few rack and wall contacts through).
**Static-only protocol** (`--static-only`, `SimConfig.static_only`) sets the shield on, shield_p = 1e-6 and keep_static, so every policy robot drives without the people/vehicle fields and the e-stop, but keeps the rack/obstacle guard.

**Near-touch cost** (`--wtouch W`, training only). An unshielded robot also pays W · (0.5 + caution) on every step on
which `exact_guard` would have stopped its command. The virtual shield cost scales with the size of the
intervention, which is tiny for a slow creep into a standing truck, the most common contact without the shield.

## Observation (per robot, `OBS_DIM = 220` float32)

Only robots (AMRs and forklifts) have observations and actions. People are simulated inside C.
Vectors are expressed in the robot's frame: x forward, y to the side.

| Index | Size | Content |
|---|---|---|
| 0-15 | 16 | **Ego** (listed below) |
| 16-27 | 12 | **Task** (listed below) |
| 28-99 | 72 | **Rays:** 24 rays (angle = heading + 2πi/24), 3 height slices each (index 28 + 3i + slice), distance / 12 m. Rays start at 0.3 m and step 0.25 m. Slices: 0.3 m; fork/load height (forklift: fork_z + 0.6 loaded or + 0.08 empty; AMR: 1.0 loaded or 0.3); top of the agent - 0.05 m. In 2.5D a slice hits a cell whose floor obstacle is taller than the slice height or whose overhead bottom is lower; at the forklift's fork slice an open rack slot at that height is free space. In 2D every slice is plain occupancy. |
| 100-107 | 8 | **Overhead clearance** along the route ahead: 8 points about 1 m apart, the minimum overhead bottom within ±0.5 m, / 6 m (1.0 in 2D) |
| 108-219 | 8 x 14 | **Partners:** the 8 nearest agents (robots and people) within 15 m, sorted by distance. Beyond 3 m an agent must be in line of sight (no cell taller than 1.6 m in between). Per partner: relative x, y / 15; cos, sin of relative heading; relative velocity x, y / 4; is AMR; is forklift; is person; footprint length / 4 (forklift includes forks/load); width / 2; loaded; fork_z / 5; distance / 15. Unused slots are all zero. |

**Partner motion block** (`--obs_motion 1` in training; checkpoints trained with it switch it on themselves). The
observation grows to 284 values: indices 220-283 hold 8 more values per partner slot, in the same slot order.

| Offset | Content |
|---|---|
| 0-3 | Gap between the two footprints (forks and load included) now, and predicted 0.4 s, 1 s and 2 s ahead if both keep their last motion (speed and turn rate); / 5 m, capped at 1 |
| 4-5 | The partner's own velocity in the ego frame / 4, measured from its last motion. Unlike partner values 4-5 it is also right while the partner is moved by the load-handling assist (whose vehicle speed reads 0) |
| 6 | Partner's turn rate / 1.2 |
| 7 | Partner is handling a load |

**Ego** (indices 0-15):

| Index | Content |
|---|---|
| 0 | Speed / 4 (forklift: drive-axle speed v·cos(steer)) |
| 1 | Yaw rate / 1.2 |
| 2 | Is AMR |
| 3 | Is forklift |
| 4 | Docking strictness: 1 - min(dock_h/π, 1) when strict docking is on, else 0 |
| 5 | Loaded |
| 6 | Phase (0 going to pick, 1 going to drop) |
| 7 | fork_z / 5 |
| 8 | mast_top / 6 |
| 9 | Mode (0 = 2D, 1 = 2.5D) |
| 10 | Indoor |
| 11 | Speed limit / 4 |
| 12 | Caution |
| 13 | Handling |
| 14 | Stuck time / 50 steps (clipped at 1) |
| 15 | With `ped_obs`: predicted people speed cap / 4 (1.0 when nobody is near). Otherwise constant 1.0. |

**Task** (indices 16-27):

| Index | Content |
|---|---|
| 16-17 | Waypoint in the ego frame / 5 |
| 18 | Remaining route distance / 50 (clipped to [0, 2]) |
| 19-20 | Station position in the ego frame / 5 (forklift: relative to its load centre), clipped to ±3 |
| 21-22 | cos and sin of (station face - heading) |
| 23 | Station z / 5 |
| 24 | (station z - fork_z) / 2 |
| 25 | Station is a rack slot |
| 26 | Station is a trailer or block stack |
| 27 | Within 2 m of the station |

The policy network (`gigalog/policy.py`) uses the same slices: ego+task (28), rays+clearance (80), and partners (8 x 14, a shared encoder with max-pool over non-empty slots).

## Action space: `MultiDiscrete([5, 7, 3, 2])`

`actions[:, k]` is an int32 index into each head:

| Head | Index | AMR | Forklift |
|---|---|---|---|
| 0 accel | 0..4 | -1.5, -0.6, 0, +0.5, +1.0 m/s² | -2.5, -1.0, 0, +0.8, +1.5 m/s², applied to the drive-axle speed |
| 1 steer | 0..6 | yaw-rate target -1.2, -0.6, -0.25, 0, +0.25, +0.6, +1.2 rad/s (slew 3 rad/s²) | yaw-rate target as a fraction of the maximum: -1, -0.5, -0.2, 0, +0.2, +0.5, +1 x (1.0 rad/s empty, 0.8 loaded), slew 1.5 rad/s² |
| 2 mast | 0..2 | ignored | 2.5D only: 0 = lower to travel height (0.1 m empty / 0.2 m loaded), 1 = hold, 2 = go to the handling level of the current station (pick: z + 0.05, drop: z + 0.15). Ignored in 2D. |
| 3 interact | 0..1 | 1 = request pick/drop (starts handling if the interact conditions hold) | same |

Index 2 of accel and 3 of steer are "keep speed / go straight".
The forklift's (axle speed, yaw rate) command works like a `cmd_vel`. A tricycle controller turns it into a rear-wheel angle and wheel speed.
Near standstill (|v| < 0.05 m/s) with a turn command, the wheel goes to full lock (1.4 rad) and the truck pivots about the drive axle.
During handling and make-way the robot's action is ignored; during a no-progress recovery its accel and steer heads are.
Baseline-driven robots (`ctrl != policy`) ignore their action rows too.

## Rewards (per robot and step)

The weights come from `sim_set_weights` / `GigaLogEnv.set_weights` and the setters noted in the table. `caution` ∈ [0, 1] is per robot.

| Term | When | Amount | C default | `train.py` |
|---|---|---|---|---|
| progress | not handling, same target as last step | w_prog · clamp(Φ' - Φ, -1, 1) | w_prog 0.05 | `--wprog` 0.2 |
| collision | every step in contact | -w_coll · (0.5 + caution); with `fault_split`, a robot-robot contact the robot did not drive into costs 10 % of that | w_coll 1.0 | ramp `--coll0` 0.2 -> `--coll1` 2.0, x `lagm` with `--lag_target` |
| fast near people | nearest person < 2.5 m and \|v\| > 0.8 m/s (also counted as `pedviol`) | -w_ped · (0.5 + caution) | w_ped 0.02 | `--wped` 0.02 |
| pick | pick completed | +w_pick (x2 for forklifts) | 1.0 | 1.0 |
| drop (order done) | drop completed | +w_drop (x2 for forklifts) | 2.0 | 2.0 |
| time | every step | -w_time | 0.002 | 0.002 |
| high load (2.5D) | loaded forklift, forks > 0.6 m, \|v\| > 0.3, not handling | -w_high | 0.03 | 0.03 |
| shield | intervention (or virtual intervention when unshielded) | -w_shield · dock_disc · min(d, 1) | `set_shield` w 0.05 | `--wshield` 0.05 (x `lagm` with `--lag_target`) |
| idle | standing still en route (> 1.5 m from goal), nobody within 3 m | -w_idle | 0 | `--widle` 0 |
| people speed (`w_pv`) | policy robot within 10 m of a person, speed above the people cap | -w_pv · (0.5 + caution) · min(excess, 2) (with `pv_stop`: at least pv_stop · max(\|v\|, 0.3) in the stop zone) | 0 | `--wpv` 0 |

The potential Φ is the negative remaining route distance, with these extra terms:

- 2.5D forklifts: -0.8 · |fork_z - want|. The wanted height blends from travel height to the slot level over the last 6 m.
- Strict docking: -0.6 · u · |heading error| over the last 4 m.
- `dock_shape`: a pose cost near the station. In pre-dock mode the route pull fades out and the pose cost centres on the pre-dock pose.

`dock_disc` (default 1) multiplies the shield cost for forklifts within `dock_disc_r` (2.5 m) of their station.

**Fault split** (`fault_split`, default off). For each robot-robot contact the closing motion of each robot is
its displacement this step projected onto the line from its previous position to the other's previous position.
A robot whose closing motion is above 0.1 mm drove into the other; if neither did, both count as at fault. A
robot in a robot-robot contact that is not at fault in any of them pays 0.1 · w_coll · (0.5 + caution).
A robot made colliding only because a reverted robot now overlaps it is not at fault either.

## Statistics (`sim_stats`, 19 counters)

`orders, picks, coll, coll_static, coll_agent, coll_ped, coll_ovh, coll_rack, pedviol, stuck, robsteps, highload,
reward, mindped_sum, mindped_n, episodes, fork_orders, fork_steps, shield`. Two of them need a note:

- `stuck` counts robot steps after a robot has stood still (|v| < 0.05, outside handling) for more than 50 steps (10 s).
- `reward` sums the rewards of policy robots only.

See [EVALUATION.md](EVALUATION.md) for the derived metrics.
