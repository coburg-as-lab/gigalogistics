# Documentation

## Reading order

1. [README](../README.md): what GigaLogistics is, the final results, install and quick start.
2. [GLOSSARY.md](GLOSSARY.md): the terms (robot, station, handling, shield, robot-hour, ...).
3. [SIM_RULES.md](SIM_RULES.md): what is simulated: maps, agents, rules, safety layers, observation and action layout, rewards.
4. [ARCHITECTURE.md](ARCHITECTURE.md): the C core and the Python layers, what one step does, the C API.
5. [API.md](API.md): the Python API and the `gigalog` command, with examples.
6. [CONFIG.md](CONFIG.md): every setting (SimConfig field, CLI flag, legacy variable) and every training flag.
7. [LAYOUTS.md](LAYOUTS.md): custom map layouts in YAML, how agents are spawned on them, exporting procedural maps.
8. [EVALUATION.md](EVALUATION.md): the evaluation protocol, metric definitions, seeding.
9. [TRAINING.md](TRAINING.md): PPO self-play, curricula, recipes, wall-clock, lessons learned.
10. [REPRODUCE.md](REPRODUCE.md): checkpoints and the scripts behind `results/v7` and `results/v6`.
11. [REPLAY_SCHEMA.md](REPLAY_SCHEMA.md) and [viewer/README.md](../viewer/README.md): replays and the three.js player.
12. [FAQ.md](FAQ.md): build problems, reproducibility, long jobs.
13. [CONTRIBUTING.md](../CONTRIBUTING.md): coding guidelines, tests, how to add an option or a baseline, commit and PR workflow.

## Where each topic lives

Every topic has one home. Other pages link to it instead of repeating it.

| Topic | Home |
|---|---|
| Headline results table | [README](../README.md#results) |
| Terms and definitions | [GLOSSARY.md](GLOSSARY.md) |
| Map generation, agents, rules, safety layers, obs/action layout, rewards, stat counters | [SIM_RULES.md](SIM_RULES.md) |
| Custom map layouts (YAML format, spawn zones, export of procedural maps) | [LAYOUTS.md](LAYOUTS.md) |
| Order of operations in a step, buffers, exported C functions, build command | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Which C file holds what | [csrc/README.md](../csrc/README.md) |
| Python signatures, env semantics (truncation, autoreset), CLI subcommands | [API.md](API.md) |
| Meaning and default of every setting and training flag | [CONFIG.md](CONFIG.md) |
| Evaluation protocol, metric definitions, seeding | [EVALUATION.md](EVALUATION.md) |
| Training loop, curricula, recipes, lessons | [TRAINING.md](TRAINING.md) |
| Checkpoints, final eval script, rerun exactness | [REPRODUCE.md](REPRODUCE.md) |
| Result folders and what produced them | [results/README.md](../results/README.md) |
| Replay JSON format | [REPLAY_SCHEMA.md](REPLAY_SCHEMA.md) |
| Viewer build, videos, stills | [viewer/README.md](../viewer/README.md) |
| Troubleshooting | [FAQ.md](FAQ.md) |
| Coding guidelines, tests, golden references, workflow | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| History of changes | [CHANGELOG.md](../CHANGELOG.md) |

`docs/page/page_template.html` is the template of the results page (`gigalog page`), not documentation.
