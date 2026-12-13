# Seeded shield-off comparison (round 3, 12 Dec ~20:30 UTC)

Shield off (static guard only, `GIGALOG_STATIC_ONLY=1 GIGALOG_ASSIST=1 GIGALOG_SHIELD=1`), 16 held-out maps x 3
episodes, torch seed 0 before the eval (the snapshot's `seval.py`: `torch.manual_seed(0)` then `gigalog.eval`).
Seeding makes old vs new checkpoints comparable on identical action samples.

| File | Checkpoint | hall | yard | site |
|---|---|---|---|---|
| `x_a1` | 2D `r3_2d_safe.pt` | 36.3 (0.87) | 32.4 (0.84) | 33.5 (1.03) |
| `x_b1` | 2D `r3b_2d_safe.pt` (= run s7_2d, `--lag_target 0.3`, 65 min) | 37.8 (0.29) | 33.0 (0.12) | 34.1 (0.46) |
| `x_a3` | 2.5D `r3_25d_safe.pt` | 37.2 (0.14) | 33.7 (0.65) | 33.2 (0.99) |
| `x_b3` | 2.5D `r3b_25d_alt.pt` (run s7_25d), within noise, not used | 32.2 (0.43) | 33.5 (0.14) | 32.1 (0.00) |

orders/rh (collisions/rh). Final shield-off checkpoints: 2D `r3b_2d_safe.pt`, 2.5D `r3_25d_safe.pt`.
Reproduce a row with
`gigalog eval --mode 2d --ckpt runs/r3b_2d_safe.pt --ctrls policy --static-only --assist --shield --maps 16 --episodes 3`
after `torch.manual_seed(0)` (the CLI's `--seed 0` seeds at a different point, so it gives other, equally valid samples).
