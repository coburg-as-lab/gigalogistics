"""Shared fixtures. Keeps everything single-threaded (the machine/CI runner is shared).

Markers (registered in pyproject.toml):
    slow        the test takes more than about 3 s; deselect with ``-m "not slow"``.
    needs_ckpt  the test loads a final checkpoint; skipped when it is not in GIGALOG_CKPT_DIR (or runs/).
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pytest  # noqa: E402

CKPT_NAMES = {0: "v5_2d_final.pt", 1: "v5_25d_final.pt"}


def ckpt_path(mode):
    d = os.environ.get("GIGALOG_CKPT_DIR") or os.path.join(ROOT, "runs")
    if not os.path.isabs(d):
        d = os.path.join(ROOT, d)
    return os.path.join(d, CKPT_NAMES[mode])


def pytest_collection_modifyitems(config, items):
    """Skip ``needs_ckpt`` tests when a final checkpoint is missing."""
    missing = [p for p in map(ckpt_path, CKPT_NAMES) if not os.path.exists(p)]
    if not missing:
        return
    skip = pytest.mark.skip(reason=f"checkpoint {missing[0]} not found (set GIGALOG_CKPT_DIR)")
    for item in items:
        if "needs_ckpt" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _no_legacy_env(monkeypatch):
    """Tests start from a clean GIGALOG_* environment (except the checkpoint dir)."""
    for k in list(os.environ):
        if k.startswith("GIGALOG_") and k != "GIGALOG_CKPT_DIR":
            monkeypatch.delenv(k)


@pytest.fixture(scope="session")
def lib():
    from gigalog.env import lib as _lib

    return _lib()


def _ckpt_or_skip(mode):
    p = ckpt_path(mode)
    if not os.path.exists(p):
        pytest.skip(f"checkpoint {p} not found (set GIGALOG_CKPT_DIR)")
    return p


@pytest.fixture
def ckpt2d():
    """Path of the final 2D checkpoint (skips the test when it is missing)."""
    return _ckpt_or_skip(0)


@pytest.fixture
def ckpt25d():
    """Path of the final 2.5D checkpoint (skips the test when it is missing)."""
    return _ckpt_or_skip(1)


@pytest.fixture
def clean_blparams(lib):
    """Restore the process-global baseline parameters of the C core after the test."""
    yield
    lib.sim_reset_blparams()


@pytest.fixture
def small_cfg():
    """Factory for a small, single-threaded SimConfig (2D, hall maps, 2 maps)."""
    from gigalog.config import SimConfig

    def make(**kw):
        d = dict(mode="2d", families=("hall",), n_envs=2, threads=1)
        d.update(kw)
        return SimConfig(**d)

    return make
