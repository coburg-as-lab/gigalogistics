# Contributing to GigaLogistics

This page is the working agreement for changes to this repository: how code is written, tested and
committed. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) first for how the C core and the Python package fit
together, and the [glossary](docs/GLOSSARY.md) for the terms used here.

## The one rule: behaviour changes are deliberate

The published numbers (`results/v6/`) come from the current C core. A refactor, a reformat, a new option or a
cleanup must leave every existing run **bit-identical** on the same machine: the golden check
(`make golden`) proves it. A change that is meant to alter behaviour is its own commit, regenerates the golden
references in that same commit, gets a CHANGELOG entry, and says in the PR which numbers move and why.

## Setup

```bash
pip install -e '.[dev]'      # numpy, torch, matplotlib + pytest, ruff, mypy, pre-commit
make build                 # csrc/libgigalog.so (gcc with OpenMP)
make test                  # pytest (single-threaded)
make golden                # bit-identical regression check (about 1.5 min on 1 thread)
```

Policy tests and golden cases need the final checkpoints. Put them in `runs/` or point
`GIGALOG_CKPT_DIR` at their folder; without them those cases are skipped. On a shared machine keep
`OMP_NUM_THREADS=1` and `OMP_WAIT_POLICY=PASSIVE` (`tests/conftest.py` and the golden check set both; the Makefile exports `OMP_WAIT_POLICY`).

## Python

- **Lint and format with ruff** (configured in `pyproject.toml`: line length 120, rules E, F, W, I, B, UP, N, SIM, RUF). Before committing: `ruff check . && ruff format --check .`; fix with `ruff check --fix .` and `ruff format .`.
- **Type hints on every public function and method**: everything exported from `gigalog/__init__.py`, the `GigaLogEnv` setters, and module-level functions other modules import. Use PEP 604/585 syntax (`int | None`, `list[str]`); the minimum Python is 3.10.
- **Google-style docstrings** on public modules, classes and functions: a one-line summary, then `Args:`, `Returns:`, `Raises:` as needed. Say what a value *means*, not its type again.
- **Units in names or docs.** Physical quantities are SI (m, s, rad, m/s) unless the name says otherwise (`_dm`, `_steps`, `_deg`). A parameter that counts steps says so (`steps`, `*_t` in C is a step counter); 1 step = `DT` = 0.2 s.
- **Configuration has one home.** Simulation settings are `SimConfig` fields (`gigalog/config.py`), and `SimConfig.apply` is the only code that maps them onto `GigaLogEnv` setters. **Do not read environment variables anywhere else.** The legacy `GIGALOG_*` variables are parsed only in `SimConfig.from_environ`; the existing exceptions are `GIGALOG_LIB` (`gigalog/env.py`, which library to load), `GIGALOG_CFLAGS` (`gigalog/env.py`, compiler flags of the build), `GIGALOG_STANDOFF` (read by the C core as the `standoff` default), `GIGALOG_RESULTS` (results folder of `gigalog/page.py`), the test-only `GIGALOG_CKPT_DIR`, and a few in `scripts/`. Do not add new `GIGALOG_*` variables: add a `SimConfig` field and a CLI flag.
- **Never break a command line.** Old flags, old module entry points (`python -m gigalog.eval`, `python -m gigalog.train ...`) and the `GIGALOG_*` variables keep working with the same meaning. A renamed flag keeps its old spelling as an alias (`add_argument("--new-name", "--old_name", dest=...)`). Training flags keep their historical underscore spelling (`--dock_pre`); new eval/replay flags use hyphens (`--dock-pre`).
- **Checkpoints stay loadable.** `{"model": state_dict, "step", "args", "dock_u"}` with the current `Policy` layout. A new training flag must default to the old behaviour, so that `args` of old checkpoints still describe them.
- **Imports stay light.** `import gigalog` must work without torch and without a compiled library: import torch and `gigalog.env.lib()` inside the functions that need them.
- **Randomness is explicit.** Pass seeds; use `np.random.default_rng(seed)`, not the global numpy RNG. Torch's global RNG drives policy sampling; don't consume it in library code between `load_policy` and evaluation ([FAQ](docs/FAQ.md#seeded-policy-runs-do-not-repeat)).

## C

- **Format with clang-format** using the repository's `.clang-format` (clang-format 18; LLVM base, 4-space indent, 120 columns): `make format` (runs `clang-format -i` on every `.c` / `.h` file under `csrc/`, subfolders included; `make lint` checks without changing them). Formatting must not change the golden results; run `make golden` after it.
- **One translation unit.** `csrc/gigalog.c` is the only file given to the compiler; every other C file in `csrc/` is `#include`d by it ([csrc/README.md](csrc/README.md) lists them). Keep it that way:
  - All internal functions are `static`, so the compiler inlines freely across modules, and only the `sim_*` API is exported to ctypes.
  - `gigalog.env.build()` stays a single `gcc` command with no link step or build system.
  - Most importantly, **inlining decides floating-point results**. Moving a function into a separately compiled object changes what gets inlined, and with it which multiply-adds become FMAs. That changes the numbers.
- **Bit-exactness rules** (the core is built with `-O3 -march=native`, and gcc contracts `a*b + c` into a fused multiply-add where the CPU has FMA):
  - Do not reorder or regroup floating-point operations on existing code paths: `a + b + c` is not `a + (b + c)`, and pulling a sub-expression into a variable or helper can change contraction.
  - Do not change float/double types or literals (`0.1f` vs `0.1`), and do not add `-ffast-math`, `-ffp-contract=off` or other flags to `build()`.
  - Do not add, remove or reorder RNG draws (`rnd_f`, `rnd_i`, `rnd_r`) on existing paths: every later random number in that map would shift (map layout, spawns, orders, people).
  - Keep iteration orders: robots by index then people, maps independent. Per-map state lives in `Env`; scratch buffers shared by a thread are `__thread`; nothing a map reads may be written by another map during `sim_step`.
- **New behaviour goes behind a setter that defaults to off.** `Sim` and `Env` are `calloc`ed, so a new field is 0 by default: make 0 mean "old behaviour". A setter changes nothing unless it is called with a non-default value. Then the golden suite stays bit-identical and the change can be evaluated on its own.
- **Comments say why**, with the date or stream when a rule came from an experiment (as in `// wide aisles (12 Dec: 4.0-4.5 m made opposing docking forklifts block each other)`).
- Baseline parameters (`g_blp`, `sim_set_blparams`) are process-global; everything else is per batch (`Sim`) or per map (`Env`). Do not add more global state.

## Testing

| Check | Command | What it proves | When |
|---|---|---|---|
| Unit and API tests | `make test` (`pytest -q tests`) | Shapes, spaces, legacy env vars and flags, API contract, replay schema, determinism of baselines | Every change |
| Golden regression | `make golden` (`python tests/golden/check.py`) | 15 reduced eval runs (2D and 2.5D; policy and every baseline; shield, static-only, tuned, dispatch, fault split, sampling temperature and caution; untrained seeded policies that need no checkpoint) give **bit-identical** stats | Every change that touches `csrc/`, `gigalog/env.py`, `gigalog/config.py`, `gigalog/eval.py` or `gigalog/policy.py` |
| Final-results check | `python tests/golden/check_final.py --mode 0` and `--mode 1` (`--tuned` for tuned baselines) | Baselines match `results/v6` exactly; the policy is within a Poisson band of it | Before a release, after a deliberate behaviour change, on a new machine (`--ctrls ''` there) |
| Lint | `ruff check . && ruff format --check .` | Style | Every change |
| Coverage | `make coverage` (`pytest --cov=gigalog`) | Which lines of `gigalog/` the tests run | When adding tests |

**Writing tests.** Keep each test small and deterministic (pass seeds; 1-2 maps, `threads=1`), write outputs
under pytest's `tmp_path`, and keep the whole suite under about 90 s on one thread. Mark a test that takes more
than about 3 s with `@pytest.mark.slow` (`make test-fast` skips them) and one that loads a final checkpoint with
`@pytest.mark.needs_ckpt` (skipped when the checkpoint is missing). Shared fixtures are in `tests/conftest.py`:
`small_cfg` (a small `SimConfig` factory), `ckpt2d` / `ckpt25d`, and `clean_blparams`, which a test that sets
baseline parameters must use, since they are process-global in the C core. A test that exposes a library bug
is committed as `@pytest.mark.xfail(strict=True, reason="BUG: ...")` and the fix removes the marker.

### Golden regression

The stored references (`tests/golden/ref/*.json`) record the stats of each case and the machine (CPU, gcc)
that produced them. They are bit-exact only on that machine; elsewhere compare against freshly generated
references ([FAQ](docs/FAQ.md#golden-refs-fail-on-a-new-machine)).

**Regenerate the stored references only when behaviour changes on purpose**, never to make a failing
refactor pass:

```bash
python tests/golden/generate.py --ckpt-dir runs          # all cases, from the current tree
python tests/golden/generate.py --ckpt-dir runs --cases m1_v5b_policy   # one case
```

Commit the new references in the same commit as the behaviour change. The FAQ recipe finds the reference
tree as "the last commit that touched `tests/golden/ref`", so that commit must contain the code that made
them. Generate with the checkpoints present, or the policy cases keep stale references. If the published
results move too, rerun `scripts/eval_final.sh` and update `results/`, the README table and the CHANGELOG.

A new case goes into `tests/golden/cases.py` (keep the whole suite under about 2 minutes on one thread),
followed by `generate.py --cases <name>`.

## Recipes

### Add a simulation option end to end

Example: a per-map boolean option `foo`, off by default.

1. **C core.** Add `int foo;` to `Env` (per map; `Sim` for batch-wide values), use it behind `if (e->foo)`, and export a setter next to the others:
   ```c
   void sim_set_foo(Sim *S, int on) { for (int i = 0; i < S->n_envs; i++) S->envs[i].foo = on; }
   ```
2. **ctypes binding** in `gigalog/env.py`: declare the signature in `lib()` (guard with `hasattr(L, "sim_set_foo")` if old library snapshots in run folders must keep loading), and add a typed, documented `GigaLogEnv.set_foo(on: bool = True)`.
3. **SimConfig** in `gigalog/config.py`: a field `foo: bool = False` with a comment, and in `apply()` a call **appended after the existing ones**, made only for a non-default value (`if self.foo: env.set_foo(True)`), so existing runs make exactly the same calls as before.
4. **CLI flag** in `add_config_args`: `--foo/--no-foo` (`argparse.BooleanOptionalAction`, `default=None`), and add `"foo"` to `CONFIG_ARG_NAMES`. If training needs it, add `--foo` (int, default 0) to `gigalog/train.py` and call the setter there.
5. **Docs**: a row in [docs/CONFIG.md](docs/CONFIG.md) (field, flag, default, meaning), the rule itself in [docs/SIM_RULES.md](docs/SIM_RULES.md), a CHANGELOG line.
6. **Tests**: in `tests/test_api.py`, check that the flag reaches the config (`config_from_args`), that the setter is callable, and that turning it on changes what it should. `make golden` must still pass unchanged, since the default is off.

### Add a baseline controller

1. **C core.** Add `CTRL_MYCTRL` to the controller enum (after `CTRL_FLEET2`) and raise `NCTRL`. Implement its travel logic where `baseline_ctrl` dispatches on `a->ctrl`; the shared docking state machine and the safety stack (`safe_filter`, `safety_layer`, `exact_guard`) apply to every baseline automatically. Read tunable constants through `BP(a, BP_...)`; a new parameter is appended to the `BP_*` enum and `BLP_DEF` (appending keeps existing tuned files valid).
2. **Python names.** Add it to `CTRL` in `gigalog/env.py` and `CONTROLLERS` in `gigalog/config.py`. For new parameters, extend `NAMES`, `DEFAULT`, `BOUNDS` and `USED` in `gigalog/blparams.py` in the same order as the C enum.
3. **Tuning** (optional, for a fair comparison): `gigalog tune --ctrl myctrl --mode 1 --out results/tune/myctrl_m1.json`, then merge the validated best into `results/tuned_params.json`.
4. **Evaluate** with `gigalog eval --ctrls myctrl ...` and add it to `scripts/eval_final.sh` if it belongs in the published set.
5. **Docs and tests**: the [glossary](docs/GLOSSARY.md) and README baseline lists; `tests/test_core.py` has a per-controller determinism test to extend; a golden case if it should be guarded.

### Add a document

Each topic has one home; link to it instead of repeating it. The map is in [docs/index.md](docs/index.md).
Use the glossary terms, SI units, sentence-case headings, and relative links. Python examples in docs must run
as written from the repository root with small sizes (1-2 maps, `threads=1`).

## Commits, branches and pull requests

- **Branch** from `main` (`git switch -c area-short-description`); never commit to `main` directly. One topic per branch.
- **Small logical commits.** A reformat, a refactor and a behaviour change are three commits. Each commit builds and passes `make test`.
- **Message style:** `area: imperative summary` in at most about 72 characters (`docs/SIM_RULES: wide-hall map sizes`, `csrc: add sim_set_standoff setter`, `tests/golden: ...`), a blank line, then a body that says *why* and what it does to the numbers (for example "golden 12/12 identical"). Add `Co-Authored-By:` trailers where they apply.
- **Pull requests** say what changed and why, how it was tested (pytest, `make golden` result, eval numbers when they move), and link the CHANGELOG entry for user-visible changes. CI (`.github/workflows/ci.yml`: pytest and the golden check against references rebuilt on the runner) must pass.

## Where outputs go

| What | Where | In git? |
|---|---|---|
| Training runs, checkpoints (`*.pt`), library snapshots, logs | `runs/<name>/` | No (`.gitignore`) |
| Released checkpoints | `runs/*.pt` (small, about 0.9 MB each) | Yes |
| Replays, players, videos, stills | `media/` | No |
| Ad-hoc eval JSONs | `results/eval.json` (ignored) or `scratch/`, `tmp/` | No |
| Published result sets (small JSON and `.out` files) | `results/<set>/`, documented in [results/README.md](results/README.md) | Yes |
| Tuned baseline parameters | `results/tuned_params.json` | Yes |
