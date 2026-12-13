# FAQ and troubleshooting

## Build and install

### The build fails with `omp.h: No such file` or `cannot find -lgomp`

The C core needs gcc with OpenMP. On Debian/Ubuntu: `sudo apt-get install gcc libgomp1`.
On macOS, Apple clang has no OpenMP: install gcc from Homebrew and make it the `gcc` on your `PATH`
(`gigalog.build()` calls `gcc` by name). Then run `gigalog build --force`.

### `OSError: ... libgigalog.so: cannot open shared object file` or `Illegal instruction`

The library is compiled with `-march=native`. A library built on one CPU may use instructions another CPU
lacks, and a copied checkout may carry a stale `.so`. Rebuild on the machine you run on:
`gigalog build --force` (or `make clean build`).

If one library must run on several machines (a cluster with mixed CPUs, a run-folder snapshot you copy
elsewhere), build it for a common target instead: `gigalog build --march x86-64-v3`, or set
`GIGALOG_CFLAGS="-O3 -march=x86-64-v3"` (any flags; used by every automatic build too). The results then
differ from a `-march=native` build in the last bits, like results on another CPU do (see below). The
default stays `-march=native`; the library records non-default flags in `csrc/libgigalog.so.cflags` and is
rebuilt when the flags change.

Also check `GIGALOG_LIB`: if it is set, that file is loaded as it is (nothing is built) instead of
`csrc/libgigalog.so`. Training sets it to a snapshot inside the run folder, and an old snapshot may be missing
newer setters (`sim_set_standoff` raises a clear error then). Unset it before evaluating fresh sources. A
process loads only one library, at its first env: changing `GIGALOG_LIB` afterwards has no effect and
`gigalog.env.lib()` warns (`RuntimeWarning`) that the new path is ignored.

### Can I `pip install` a wheel?

No. Only the editable install from a checkout (`pip install -e '.[dev]'`) is supported: `gigalog/env.py` builds
the library from `csrc/` next to the package, which a wheel does not contain. To use a prebuilt library, set
`GIGALOG_LIB`.

## Reproducibility

### Numbers differ on another machine

Expected. `-march=native` lets gcc pick different vector instructions (and FMA contraction) on another CPU,
and another gcc version can do the same. Floating-point results then differ in the last bits, and a
closed-loop simulation turns that into different trajectories. The results are statistically equivalent, not
identical. Bit-exactness holds for the same code, CPU and compiler, at any thread count.

To compare against the published numbers on a new machine, use the statistical check of the policy rows
(the baseline rows are compared exactly, so leave them out with `--ctrls ''`):

```bash
python tests/golden/check_final.py --mode 1 --ckpt-dir runs --episodes 1 --ctrls ''
```

### Golden refs fail on a new machine

The stored refs in `tests/golden/ref/` are valid only on the machine that made them (recorded in each file
under `"machine"`). On any other machine, regenerate them from the reference commit and compare against
those. The reference commit is the one that last regenerated the stored refs:

```bash
REF=$(git log -1 --format=%h -- tests/golden/ref)
git worktree add --detach /tmp/golden_ref "$REF"
GIGALOG_CKPT_DIR=$PWD/runs python tests/golden/check.py --ref-tree /tmp/golden_ref
git worktree remove /tmp/golden_ref
```

Without the checkpoints the policy cases are skipped. When and how to regenerate the stored refs is in
[CONTRIBUTING.md](../CONTRIBUTING.md#golden-regression).

### Seeded policy runs do not repeat

Policy actions are sampled from torch's global RNG. Building a `Policy` (inside `load_policy`) draws from
that RNG for the weight initialisation, so `torch.manual_seed(0)` **before** `load_policy` gives different
samples from seeding after it. Seed after loading, or let `evaluate(..., seed=0)` / `gigalog eval --seed 0` do
it: they seed right before every (family, controller) run.

Two more things change sampled actions: the torch thread count (`evaluate` sets it from `config.threads`) and
running several rows in one process without a seed (each row continues the RNG stream).

### Can I reproduce `results/v6` bit for bit?

The baseline rows, yes, on the same CPU and gcc (they are deterministic). The policy rows no: they were
produced unseeded. See [REPRODUCE.md](REPRODUCE.md#how-exact-is-a-rerun).

## Running jobs

### How do I run long jobs in the background?

Training and the final evaluation take one hour or more. Detach them from the shell and log to a file:

```bash
nohup gigalog train --run runs/my_run --mode 1 --init runs/v5_25d_final.pt --minutes 60 --threads 2 \
  > runs/my_run.log 2>&1 &
```

- Keep the total thread count (`--threads` of all jobs) at or below the number of cores, and set `OMP_WAIT_POLICY=PASSIVE` (the Makefile does) so idle OpenMP threads do not spin.
- Checkpoints are written every `--save_every` updates. If a job dies, restart from the run's latest `model.pt` with `--init` (and `--dock_u0` for the docking curriculum).
- A running training job loads its own copy of the library (`GIGALOG_LIB` in the run folder), so you can rebuild the sources while it runs.
- The C core is shared-nothing per map, and the tests already run on 1 thread (`tests/conftest.py`).

### Evaluation with `--greedy` gets stuck

Greedy (argmax) decoding makes robots deadlock: two robots that each wait for the other never break the
symmetry. The policy is evaluated with sampled actions, as it was trained.

### `ParallelEnv.step` raises `KeyError: missing action`

Every live policy robot needs an action. Only robots driven by a baseline controller may be left out.
After the 1200-step time limit `agents` is empty and `step` raises until you call `reset()`.

## Viewer

### `viewer/build.py` fails

It needs Node.js and npm: the first run calls `npm install` for esbuild and three.js. Videos and stills also
need Playwright, a Chrome/Chromium and ffmpeg ([viewer/README.md](../viewer/README.md)).
