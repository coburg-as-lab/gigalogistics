# Changelog

## Unreleased

- New checkpoints and result set `results/v7/` (`scripts/eval_v7.sh`).
- Exact guard v2 (`SimConfig.guard_twist`, `--guard-twist`): neighbours that turn or handle a load are predicted with
  their full motion. Off by default.
- Training: `--fast` (faster CPU learner), `--vnorm`, `--adv_clip`, `--coll_disc` (large collision costs no longer
  drown the learning signal), `--wtouch` (near-touch cost), `--obs_motion` (partner motion block, stored in the
  checkpoint), `--virt_prot` (experimental).
- All new options default to off; default behaviour and the golden references are unchanged.

## 0.5.0 (2026-12-12)

First public release.

- C simulation core: hall, yard and site maps; AMRs, forklifts and people; 2D and 2.5D (forks at height,
  overhead obstacles); safety shield, static guard, people speed governor, no-progress watchdog.
- Scripted baselines: safety-field vehicle, DWB-style local planner, fleet manager, reservation-based fleet2;
  tunable parameters and central dispatch.
- Python package `gigalog`: `SimConfig`, Gymnasium-style `VectorEnv` and PettingZoo-style `ParallelEnv`,
  `load_policy`, `evaluate`, `run_baselines`, `record_replay`, `train`; `gigalog` command line.
- PPO self-play training with shield dropout, docking, people and safety curricula.
- Custom map layouts in YAML (`layouts/`, [docs/LAYOUTS.md](docs/LAYOUTS.md)): walls with gates, obstacles,
  overhead obstacles, racks, trailers, block stacks, floor stations, spawn zones / points and people goals;
  `SimConfig.layout` and `--layout` for eval, replay and train (round-robin lists, mixed with procedural
  families); `gigalog layout export / check / render`. Procedural maps and published numbers are unchanged.
- three.js replay viewer, evaluation scripts, results for the final checkpoints.
- Docs, examples, pytest suite and bit-exact golden regression checks, CI with ruff, mypy and clang-format.
