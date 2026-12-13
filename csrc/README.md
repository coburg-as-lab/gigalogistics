# csrc: the C simulation core

A batched simulator for mixed intralogistics traffic (AMRs, forklifts, pedestrians), driven from
Python through ctypes (`gigalog/env.py`). What it simulates is described in
[docs/SIM_RULES.md](../docs/SIM_RULES.md); how it fits into the package in
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).

## Build

```
gcc -O3 -march=native -fopenmp -shared -fPIC -o csrc/libgigalog.so csrc/gigalog.c -lm
```

`gigalog.env.build()` (also `gigalog build`, `make build`) runs exactly this command, and only when
`libgigalog.so` is older than `gigalog.c` or any header under `core/` or `baselines/`.

**Bit-exactness.** Because of `-march=native`, results are bit-exact only for the same CPU and gcc
version; other machines give slightly different floating point and therefore different, statistically
equivalent, numbers (see `tests/golden/` and docs/REPRODUCE.md). For the same reason, code changes that
look harmless can change results: GCC may contract `a * b + c` into an FMA across statements after
inlining, so moving code between functions, changing `inline` / `static`, or replacing a `float`
literal by a `double` constant can change the numbers. Check every C change with
`python tests/golden/check.py` (every case identical); comparing `objdump -d` of the library before and
after is a quick first signal. Splitting a long function into `static` helpers is safe in practice
when every float expression stays as it was (the long functions were split this way with identical
golden results), but gcc's inlining choices move with it, so the golden check is still required.

## Layout

The core is a **unity build**: `gigalog.c` is the only translation unit. It includes the module
headers below in dependency order, so every internal function stays `static` (one compilation unit,
full inlining) and the library exports only the `sim_*` API. The module headers are not standalone
headers: each relies on the ones included before it. Each starts with a comment on its responsibility.

| File | Contents |
|---|---|
| `gigalog.c` | the unity build (module includes) and the exported `sim_*` C API |
| `core/types.h` | constants (DT, grid sizes, observation layout, vehicle geometry), enums, the state structs `Agent`, `Env`, `Sim`, `Ctrl` with every field documented |
| `core/util.h` | xorshift RNG, `clampf` / `wrap` / `sqr`, grid indexing, agent dimensions |
| `core/collide.h` | 0.25 m collision-grid tests with vertical spans (`box_cells`, `cell_hit`), oriented-box overlap (`obb_overlap`), agent footprints (`agent_box`), `static_collision` |
| `core/map.h` | map generator: hall, yard, site (`gen_hall`, `gen_yard`, `gen_map`); rasterisation into the collision grid and the three 0.5 m nav layers, station checks (`map_finish`) |
| `core/layout.h` | custom layouts (docs/LAYOUTS.md): the layout buffer format, its check (`lay_check`), building a map from it (`lay_map`), drawing cells in spawn / goal zones, people goals (`lay_ped_goal`) |
| `core/nav.h` | Dijkstra route fields on the nav grid (`nav_field`), distance lookup and steepest-descent following (`nav_dist_at`, `nav_follow`), `agent_replan` |
| `core/speed.h` | speed limits by zone and vehicle state, people speed cap, people stop zone |
| `core/obs.h` | ray casting at 3 heights, line of sight, the observation vector (`compute_obs`, layout documented there) |
| `core/orders.h` | event recording, random order generator, dispatcher (order pool + Hungarian re-assignment), drop re-targeting |
| `core/dynamics.h` | kinematics: AMR unicycle, 3-wheel forklift with mast (`integrate`); make-way planner (`mk_plan`) |
| `core/peds.h` | pedestrians: goal choice and the walking step |
| `core/handling.h` | when pick / drop is valid (`can_interact`), pre-dock pose search, the staged load-handling assist |
| `core/episode.h` | spawning (`spawn`, and `lay_spawn` from a layout's spawn points / zones) and `env_reset` |
| `baselines/params.h` | the 36 tunable baseline parameters (`BP_*`, defaults, `BP()`) and an overview of the baselines |
| `baselines/motion.h` | rollouts, footprint overlap with prediction, pure pursuit, route lookahead with keep-right offset, re-planning around robots |
| `baselines/dwb.h` | Nav2 DWB-style local planner |
| `baselines/fleet.h` | CTRL_FLEET traffic control (station slots, head-on stand-offs) |
| `baselines/recovery.h` | static footprint filter (`safe_filter`), escape manoeuvre |
| `baselines/docking.h` | forks-in-rack test, overhead clearance, mast command with interlocks |
| `baselines/fleet2.h` | CTRL_FLEET2: space-time reservations, priorities, PIBT-style evasion |
| `baselines/controller.h` | `baseline_ctrl`: back-out, docking state machine (`dock`, `fork_dock`), travel (`travel`) and stuck recovery for all scripted baselines |
| `baselines/safety_layer.h` | protective / warning fields, people zones, static guard (also used by the policy's shield) |
| `core/shield.h` | the exact one-step guard of the shield (`exact_guard`) and its static-only variant for unshielded robots with `keep_static` (`static_exact_guard`) |
| `core/reward.h` | potential-based reward shaping |
| `core/step.h` | `env_step`, an outline over one helper per stage (`standoff_breaker`, `compute_controls`, `move_agents`, `static_collisions`, `agent_collisions`, `resolve_collisions`, `robot_reward`), the no-progress watchdog and its recovery (`no_progress_watchdog`, `recovery_override`), and `env_obs` |

Units throughout: metres, radians, seconds; one step is DT = 0.2 s; the collision grid has 0.25 m
cells, the nav grid 0.5 m cells; grid heights and route distances are stored in decimetres.

Style: `.clang-format` at the repository root (clang-format 18): `clang-format -i csrc/gigalog.c csrc/*/*.h`.
The code compiles without warnings under `-Wall -Wextra`.

## Exported C API

Python binds these in `gigalog/env.py` (`lib()`); `gigalog/config.py` (`SimConfig.apply`) is the one
place that maps settings to the setters. Buffers are numpy arrays owned by Python and must outlive
the `Sim`. Per-robot buffers have `N = n_envs * nrob` rows (robots = AMRs, then forklifts;
pedestrians have no slot). Setters of per-environment settings apply to every environment. Functions that take an environment
index (`sim_reset_env`, `sim_set_record`, `sim_env_t`, `sim_frame`, `sim_events`, `sim_map`, `sim_map_layout`,
`sim_station_lists`) ignore an out-of-range index and return 0.

| Function | Arguments | What it does |
|---|---|---|
| `sim_create` | `n_envs, mode, fam_mask, n_amr, n_fork, n_ped, seed, obs, act, rew, term, ctrl, caution` | Create the simulator (mode 0 = 2d, 1 = 2.5d; `fam_mask` bit 0 hall, 1 yard, 2 site) on the shared buffers `obs [N, OBS_DIM] f32`, `act [N, 4] i32`, `rew [N] f32`, `term [N] u8`, `ctrl [N] i8`, `caution [N] f32`. Reads `GIGALOG_STANDOFF`. Returns NULL, allocating nothing, for a negative count or more than 64 agents per environment. |
| `sim_free` | `S` | Free the simulator. |
| `sim_reset` | `S` | Reset all environments (new maps, agents, orders) and write the observations. |
| `sim_reset_env` | `S, i, seed, family` | Reset environment `i` with a seed and map family (0 hall, 1 yard, 2 site); an invalid `i` or family does nothing. |
| `sim_step` | `S` | Step all environments (OpenMP): read `act` / `ctrl`, write `rew`, `term`, `obs`. A recording environment whose episode has ended gets reward 0 and term 0. |
| `sim_set_ctrl_refresh` | `S` | Re-read the `ctrl` and `caution` buffers into the agents. |
| `sim_set_weights` | `S, w[7]` | Reward weights: collision, people proximity, progress, pick, drop, time, raised load. |
| `sim_set_widle` | `S, w` | Idle cost per step (0 = off). |
| `sim_set_shield` | `S, on, w` | Safety shield under the policy; cost `w` per intervention. |
| `sim_set_shield_p` | `S, p` | Probability that a policy robot is shielded in an episode. |
| `sim_set_keep_static` | `S, on` | Unshielded robots keep the static guard and its exact one-step check against static geometry. |
| `sim_set_fault_split` | `S, on` | Robot-robot collisions: the robot that did not drive into the other pays 10% of the collision cost. |
| `sim_set_fixbuf` | `S, buf` | `[N] i32` buffer for the shield's accel-head labels (distillation). |
| `sim_set_dock_disc` | `S, w, r` | Shield-cost factor `w` for forklifts within `r` m of their slot. |
| `sim_set_ped_gov` | `S, on, p` | People governor for unshielded robots (1 = speed cap, 2 = cap + stop zone), kept by a fraction `p` of robots. |
| `sim_set_pv_stop` | `S, k` | Speed-cost factor for moving toward a person in the stop zone. |
| `sim_set_people` | `S, w_pv, ped_obs` | Cost per m/s above the people speed cap; people-cap observation slot on / off. |
| `sim_set_dock` | `S, r, h` | Strict docking zone: within `r` m of the approach point and `h` rad of the face (r = 0: lenient). |
| `sim_set_dock_shape` | `S, w` | Weight of the docking-pose shaping terms. |
| `sim_set_dock_pre` | `S, on` | Strict docking targets the pre-dock pose. |
| `sim_set_dock_spawn` | `S, p` | Probability that a forklift starts close to its pick station. |
| `sim_set_assist_lift` | `S, on` | 2.5d: the handling assist also moves the forks to the slot level. |
| `sim_set_dispatch` | `S, on` | Order dispatcher: 0 off, 1 pool + Hungarian re-assignment, 2 pool + greedy assignment. |
| `sim_set_standoff` | `S, on` | Make-way requests and the no-progress watchdog for policy robots (overrides `GIGALOG_STANDOFF`). |
| `sim_set_blparams` | `S, ctrl, v, n` | Set the first `n` baseline parameters of controller `ctrl` (1-4). Process-global. |
| `sim_reset_blparams` | | Restore the default baseline parameters. |
| `sim_n_blparams` | | Number of baseline parameters (36). |
| `sim_set_threads` | `n` | OpenMP threads for `sim_reset` / `sim_step` (`omp_set_num_threads`); `n <= 0` does nothing. Process-wide. |
| `sim_obs_dim` | | Floats per observation (`OBS_DIM`). |
| `sim_set_layout` | `S, i, buf, n` | Give environment `i` (-1: every environment) a custom layout buffer of `n` floats (format in `core/layout.h`), built at its next reset instead of the generator; `buf = NULL` removes it. Returns 0, or a negative code for an invalid buffer or index. |
| `sim_map_layout` | `S, i, out, cap` | The current map of environment `i` in the layout buffer format (zones, rects, racks, stations). Returns the floats needed. |
| `sim_station_lists` | `S, i, amr, fork, n` | Station indices AMRs and forklifts can serve after the build checks (`amr`, `fork` of `MAX_ST` ints; counts in `n[2]`). Returns the station count. |
| `sim_stats` | `S, out[19], clear` | Sum the episode statistics of all environments (order: `STAT_KEYS` in env.py); clear them if `clear`. |
| `sim_env_t` | `S, i` | Current step of environment `i` within its episode. |
| `sim_set_record` | `S, i, on` | Event recording for environment `i`; a recording environment stops at the end of its episode. |
| `sim_frame` | `S, i, out` | Replay frame: 13 floats per agent (pose, speed, load, phase, target, collision, forks, mast). Returns the agent count. |
| `sim_events` | `S, i, oi, of, max` | Copy and clear the recorded events (6 ints + 3 floats each). Returns the count. |
| `sim_map` | `S, i, out, cap` | Map export (zones, rects, racks, stations) as floats; Python assembles the JSON. Returns the floats needed. |
