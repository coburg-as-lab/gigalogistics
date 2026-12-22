# Training

`gigalog/train.py` is self-play PPO in the CleanRL/PufferLib style and runs on CPU. One shared `Policy` drives every AMR and every forklift. All flags are listed in [CONFIG.md](CONFIG.md#training-flags-python--m-gigalogtrain--gigalog-train).
Maps are procedural (every family) unless `--layout` names custom YAML layouts, alone or mixed with
`procedural:<family>` entries ([LAYOUTS.md](LAYOUTS.md#spawning-and-self-play)).

## What one update does

1. **Rollout.** Collect `--horizon` (64) steps from `--envs` (96) maps x (`--amr` 7 + `--fork` 6) robots. With the defaults that is 1248 robots, so about 80k agent-steps per update. Actions are sampled from the multi-discrete head.
2. **Population.**
   - A fraction `--mixed` (15 %) of the robots is driven by the scripted safety-field or DWB baselines ("other vendors" that do not coordinate). These robots are masked out of the loss.
   - Each robot gets a **caution** value drawn uniformly from [0, 1]. It is part of the observation and scales the collision and people costs (GigaFlow-style reward conditioning). At evaluation caution is 0.5.
   - Controllers and caution are re-drawn whenever an episode ends.
3. **Update.**
   - GAE (γ 0.99, λ 0.95) and 3 epochs of minibatches of 8192.
   - Clipped policy loss (0.2), clipped value loss (±1.0), entropy bonus 0.003, gradient clipping at 0.5.
   - The learning rate decays linearly to 10 % of `--lr` over `--steps`.
   - Optional terms: `--vwarm` (value-only warm-up updates), `--anchor` (KL to the init policy) and `--aux` (shield-distillation loss).
4. **Logging and checkpoints.** Every 5 updates a row goes to `log.csv`: throughput, collisions by kind, stuck, forklift orders, entropy, reward, and the curriculum state. A checkpoint is written every `--save_every` updates.
   - The C library is copied into the run folder at start, so later rebuilds do not affect a running job.
   - Training stops at `--steps` or `--minutes`, whichever comes first.

## Curricula (all linear over `--ramp` x `--steps`, default 60 %)

| Curriculum | Flags | Notes |
|---|---|---|
| Collision weight | `--coll0` -> `--coll1` | Default 0.2 -> 2.0. The final fine-tunes ran at a constant 16. |
| Shield dropout | `--shield 1 --shield_p0 P0 --shield_p1 P1 --keep_static 1` | Fraction of robots *with* the shield. Unshielded robots still pay the virtual shield cost. |
| Shield cost | `--wshield` -> `--wshield1` | |
| Docking tolerance | `--dock_r0/r1 --dock_h0/h1`, or adaptive `--dock_auto THR` | The adaptive version tightens only while forklift throughput stays above THR. |
| People governor dropout | `--ped_gov N --ped_gov_p0 --ped_gov_p1` | |
| People speed cost | `--wpv W --wpv_ramp STEPS` | Ramps over agent-steps, not over the fraction |

**Adaptive cost** (`--lag_target C`, 16:05 snapshot; not a ramp). A Lagrangian-style multiplier `lagm` on the
collision weight and the shield cost (also the virtual one) follows a target collision rate: every log interval
lagm ← lagm · exp(`--lag_eta` · (coll_per_rh / C - 1)), kept within [1, `--lag_max`]. It is logged (`lagm`
column), saved in every checkpoint and continued by `--init` / `--resume` when `--lag_target` is set.
`--fault_split 1` makes a robot that was driven into pay only 10 % of a robot-robot collision cost, so the
collision weight falls mostly on the robot that caused the contact.

## Phase 1 (2D) -> phase 3 (2.5D)

The phase names come from the original build plan. Phase 1 learns driving, traffic and orders in 2D. Phase 3 continues from the phase-1 weights in 2.5D: the observation layout is identical, and only the mast head and the 2.5D observation slots gain meaning.

```bash
# phase 1: 2D from scratch
gigalog train --run runs/phase1 --mode 0 --minutes 80          # = python -m gigalog.train ...
# phase 3: 2.5D, initialised from phase 1
gigalog train --run runs/phase3 --mode 1 --init runs/phase1/model.pt --assist_lift 1
# shield-dropout fine-tune (round-2 recipe)
gigalog train --run runs/p4 --mode 1 --init runs/phase3/model.pt --lr 1.5e-4 \
  --shield 1 --wshield 0.15 --shield_p0 0.7 --shield_p1 0.1 --keep_static 1 \
  --coll0 10 --coll1 16 --wped 0.3 --assist_lift 1
```

These commands show the pattern. They are **not** the exact chain behind the published checkpoints. That chain was a sequence of fine-tunes (v1 5 Dec -> v2 -> v3 -> v4 -> v5 12 Dec), retrained several times as the sim rules changed. Only the last stage's flags are stored in a checkpoint (`args`); see [Recipes](#recipes) below.

| Checkpoint | Maps | Last stage (from its `args`) | Agent-steps of that stage |
|---|---|---|---|
| `v5_25d_final.pt` | wide halls (`results/v6`) | identical file to `v4_25d_final.pt` (no wide-hall fine-tune) | 84.8M |
| `v5_2d_final.pt` | wide halls (`results/v6`) | `runs/w2_2d`: `--init runs/v4_2d_final.pt --lr 1e-4 --minutes 60 --shield_p0 0.05 --shield_p1 0.03`, otherwise the r7 flags | 42.2M |
| `v4_25d_final.pt` | narrow halls | `runs/r6` (recipe below), fine-tuned from the previous v4 2.5D checkpoint | 84.8M |
| `v4_2d_final.pt` | narrow halls | `runs/r7`: r6 with `--mode 0 --amr 7 --fork 6` | 87.3M |

## Recipes

All of them are fine-tunes from an earlier checkpoint (`--init`). Training from scratch uses the defaults ([CONFIG.md](CONFIG.md#training-flags-python--m-gigalogtrain--gigalog-train)).

**Final policies (last stage).** These are the `args` stored in `runs/v4_25d_final.pt` (= `runs/v5_25d_final.pt`) and `runs/v4_2d_final.pt`. The `--init` named there is the previous v4 checkpoint. `v5_2d_final.pt` is one more 2D stage on the wide-hall maps (table above). The v4 checkpoints are intermediate and not shipped; only the files in `runs/` are.
```
python -m gigalog.train --run runs/r6 --mode 1 --init <prev v4_25d> --minutes 100 --threads 2 \
  --lr 1.5e-4 --coll0 16 --coll1 16 --wped 0.3 --widle 0.01 --vwarm 5 --mixed 0.15 \
  --shield 1 --wshield 0.15 --shield_p0 0.1 --shield_p1 0.05 --keep_static 1 --assist_lift 1 \
  --amr 5 --fork 8 --save_every 15
# 2D (v4): --run runs/r7 --mode 0 --amr 7 --fork 6, otherwise identical
# 2D (v5, wide halls): --run runs/w2_2d --mode 0 --init runs/v4_2d_final.pt --lr 1e-4 --minutes 60 \
#   --shield_p0 0.05 --shield_p1 0.03 --amr 7 --fork 6, otherwise identical
```

**Shield dropout** (streams README, round 2). It moves from 30 % to 90 % of robots unshielded:
```
--shield 1 --wshield 0.15 --shield_p0 0.7 --shield_p1 0.1 --keep_static 1 --coll0 10 --coll1 16 --wped 0.3 --assist_lift 1
```

**Strict docking, pre-dock mode** (docking stream, round 1, `dockF`). The truck must line up within 0.35 m / 0.15 rad. Evaluate with `--dock 0.35,0.15 --dock-pre --assist`.
```
python -m gigalog.train --run runs/dockF --mode 1 --init <dockE> --lr 1.5e-4 --coll0 10 --coll1 10 --wped 0.15 \
  --assist_lift 1 --shield 1 --wshield 0.2 --mixed 0.1 --amr 4 --fork 9 --dock_r0 0.35 --dock_r1 0.35 \
  --dock_h0 0.15 --dock_h1 0.15 --dock_shape 1.0 --dock_pre 1 --dock_spawn 0.5
```
The round-2 docking notes found that strict docking needs `--dock_shape` around 3: 1 plateaus and 5 collapses.

**People governor fine-tune** (people stream, `people_gov_25d`, from v4_25d_final, 38M steps). Evaluate with `--static-only --assist --ped-gov 2`.
```
--lr 1e-4 --mixed 0.15 --vwarm 5 --shield 1 --wshield 0.15 --shield_p0 0.1 --shield_p1 0.05 --keep_static 1
--coll0 16 --coll1 16 --wped 0.3 --wpv 0.3 --ped_obs 1 --ped_gov 2 --widle 0.01 --assist_lift 1 --amr 5 --fork 8
```

**Safety fine-tunes** (16:05 snapshot, `scripts/train_safety.sh STAGE MODE`). Continue the final checkpoints
with shield dropout to 3 % (static guard kept), a constant collision weight of 16 with the adaptive multiplier
(`--lag_target 0.5`), and from stage 2 on the fault split; stage 3 lowers the entropy bonus to 0.0005.
Each call trains one 110-minute chunk on 2 threads and continues the run from its `model.pt` (via `--init`).
Evaluate the result with the shield off, rack guard on: `scripts/eval_safe.sh runs/s2_2d/model.pt 2d results/s2_2d`.
```
--lr 1e-4 --coll0 16 --coll1 16 --wped 0.3 --widle 0.01 --vwarm 5 --mixed 0.15 --assist_lift 1 \
--shield 1 --wshield 0.15 --shield_p0 0.03 --shield_p1 0.03 --keep_static 1 --threads 2 --seed 7 --save_every 15 \
--lag_target 0.5 --lag_eta 0.15 --lag_max 6.0 [--fault_split 1] [--ent 0.0005]
```

**v7 checkpoints** (22 Dec, `results/v7/`). Both kinds start from the v5 policies and use the faster CPU learner
(`--fast 1`). Common flags:
```
--fast 1 --threads 2 --envs 96 --horizon 64 --amr 7 --fork 6 --assist_lift 1 --shield 1 --keep_static 1 \
--widle 0.01 --vwarm 5 --lr 2.5e-4 --save_every 25 --resume 1
```
1. *Shield on, stage 1* (130M steps, from `v5_25d_final.pt` / `v5_2d_final.pt`): every robot always shielded, a low shield cost.
   `--shield_p0 1 --shield_p1 1 --wshield 0.05 --coll0 16 --coll1 16 --wped 0.1 --ent 0.002 --mixed 0.1`
2. *Shield off*, fine-tuned from stage 1 with the partner motion block, the near-touch cost and shield dropout to 3 %:
   `--shield_p0 0.3 --shield_p1 0.03 --wshield 0.15 --coll0 8 --coll1 8 --wped 0.3 --ent 0.001 --mixed 0.15
   --fault_split 1 --lag_target 0.3 --lag_max 3 --guard_twist 1 --wtouch 1.0 --obs_motion 1` (20-40M steps), then the same with
   `--shield_p0 0.03 --vnorm 1` (22M), then with `--coll0 10 --coll1 10 --wped 0.6 --lag_target 0.2 --coll_disc 0.95
   --adv_clip 30`. `v7_2d_safe.pt` is the 22M-step checkpoint of the last stage, `v7_25d_safe.pt` the weight average of its
   checkpoints from 9M to 31M steps. Longer training did not lower collisions.
3. *Shield on, stage 2* (2.5D only, 90M steps from stage 1): `--shield_p0 1 --shield_p1 1 --wshield 0.05 --coll0 16 --coll1 16
   --wped 0.15 --ent 0.001 --mixed 0.1 --guard_twist 1 --obs_motion 1 --vnorm 1 --coll_disc 0.95 --adv_clip 30` gives
   `v7_25d_shield.pt`, 3 % more orders than stage 1. In 2D the same stage gained nothing measurable, so `v7_2d_shield.pt`
   is stage 1.

**Final shield-off checkpoints** (1925 snapshot): `runs/r3_25d_safe.pt` and `runs/r3_2d_safe.pt` continue the
stage-3 runs with `--fault_split 1 --ent 0.0005 --lag_target 0.5` and `--lag_max 4` (2.5D) or `6` (2D); the
Results: `results/r3b/` (`scripts/eval_safe_final.sh`).
The experimental observation v2 runs (`--obs-v2`) did not help and were not used.

## Wall-clock on 4 CPUs

- The two final stages above each ran their full 100-minute budget on 2 threads: 85-87M agent-steps, about 14k agent-steps/s.
- A short 2D check for these docs (16 maps, `--threads 1`, shield off) ran at about 7k agent-steps/s, with rollout and update together.
- With `--fast 1` two such runs in parallel (2 threads each) reached 15-18k agent-steps/s each, against about 10k without it, on a CPU with AMX/bfloat16.
- So expect roughly **25M agent-steps per hour on 1 thread and 50M on 2 threads**. Scaling beyond 2 threads was not measured for these docs.
- The baselines stream measured "the whole policy chain is a few hundred M" agent-steps, so a full chain is on the order of a day of CPU time. A typical fine-tune stage is 20-90M steps (0.5-1.5 h).
- On a shared 4-CPU machine, set `OMP_WAIT_POLICY=PASSIVE`.
- Save often (`--save_every`): long runs died when the container restarted. Start long runs with `--resume 1`; to continue, run the same command again ([CONFIG.md](CONFIG.md#training-flags-python--m-gigalogtrain--gigalog-train)). Runs started without it can be continued with `--resume 1` too (fresh optimiser), or as before from the latest `model.pt` with `--init` (and `--dock_u0` for the docking curriculum) in a new run folder.

## Lessons learned (from the workstream notes)

**Shield and safety**

- The ablations in the robustness stream (2.5D, one seed each):
  - **Shield dropout** is what makes shield-off driving workable. Always-shielded training gives about 10x the shield-off collisions and 3x the fast-near-people steps, though it is 17-29 % faster with the shield on.
  - **The virtual shield cost** (unshielded robots pay what the shield would have charged) stops the policy from leaning on the shield. Without it the shield acts in 34 % of steps instead of 12-17 %.
  - **`--keep_static` is essential.** If the rack/obstacle guard is dropped together with the people shield, the policy learns to stand still (79 % stuck, 2 orders/rh): forklift docking cannot be learned without the guard in this budget.
- Even so, the final policy is **not safe without the people/vehicle shield**: 1.4-2.9 collisions/rh and 23-46 fast-near-people steps/rh in `results/v6` (static-only rows). The shield is part of the system.
- Robots learned to park forklifts to dodge collision costs. `--widle` (cost for standing still en route with nobody near) counters it; the final stages used 0.01.

**Shield-off learning signal** (v7 runs, one seed each)

- An always-shielded specialist is much faster with the shield on than one policy for both cases. More steps or γ 0.995 after 130M steps added nothing.
- Raising the collision cost can make learning *worse*. Rare returns of minus hundreds dominate the value loss and the advantage scale, and the policy gradient drowns. `--vnorm 1` fixed most of it. Wedged pairs that pay the full cost on every step do the same to the advantages; use `--coll_disc 0.95 --adv_clip 30` with it.
- The old observation shows a forklift that is handling a load as standing still. `--obs_motion 1` adds each partner's true motion and predicted gap; at equal steps it halved shield-off collisions (0.94 against 1.83 per robot-hour at 23M steps).
- `--virt_prot 1` (no virtual cost for the warning field) raised collisions. Not used.
- Remaining shield-off contacts are mostly forklift pairs that creep into each other in the hall and touch again and again, so collision counts per run are bursty. Neighbouring checkpoints of one run differ by a factor of 3; compare them on several seeds.

**Docking** (docking stream)

- Strict docking with the approach point "forks inside the slot" needs turn-in, lift-before-insert and insertion to be learned at once. Those runs stalled at about 0.65 m / 1.15 rad. Targeting the **pre-dock pose** (`--dock_pre`) and letting the assist insert straight fixed that.
- In the narrow hall aisles of the time (4.0-4.5 m, before the wide-hall maps) the feasible pre-dock window was small and trucks needed a 3-point turn. The route-distance potential parked them crosswise next to the station; pose shaping (`--dock_shape`) broke the stall. Strict docking wants `--dock_shape` around 3 (1 plateaus, 5 collapses).
- Fixed-time curricula tighten faster than the policy learns. The adaptive one (`--dock_auto`) is safer for unattended runs.
- Behaviour cloning of the baselines' docking state machine did not work: mapped to the discrete actions, it never completed a dock. It was dropped.
- Hall was the weak family under strict docking. The tricycle needs room to correct a lateral offset, and the narrow hall aisles did not give it. (Not re-measured on the 5.6-6.2 m aisles of the final maps.)
- A higher forklift pick/drop multiplier (3-4) did not raise forklift orders. A hall-only strict run did not help the hall either (those flags are not in this code base).

**People** (people stream)

- A strong learned speed cost on its own (`--wpv 1.0`) collapses throughput. `--wpv 0.3` without a governor cuts violations 3-5x but costs about 40 % of orders, because robots stop near people.
- Governor dropout works much better. But if the governor fraction reaches 0, the policy drifts back to speeding within about 5M steps, so keep it on about 20 % of training robots.
- Switching on `--ped_obs` alone halved the violations of an unchanged v3 policy.
- Shipping the governor at run time (`--ped-gov 2`) takes fast-near-people and person collisions to 0 without retraining, at 5-11 % below shield-off throughput.

**Robustness and process**

- Training on mixed fleet sizes (`--fleet_mix`) helps in crowds and big fleets: the 2.5D `rob25d_b` halved person collisions at 32 people. It can hurt at the standard size: the 2D variant more than doubled collisions there. A variant started from the cautious checkpoint stalled in big fleets and was rejected.
- Fine-tunes drift under changing sim rules even without new reward terms. Always compare against a control run on the same rules.
- When the rules changed (the 11 Dec 23:55 sim fix), the v3 policies lost most of their margin because they had exploited the old sim. Retrain after rule changes.
- Evaluation noise: 16-map x 1-episode evals swing by about ±2 forklift orders/h between neighbouring checkpoints. Pick checkpoints with 3 or more episodes (`scripts/` and the archived `pick_ckpt.sh` used 16 x 2).
- Greedy (argmax) decoding deadlocks. Evaluate with sampled actions, as trained.
