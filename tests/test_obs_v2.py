"""Experimental partner observation v2 (1925 snapshot): config, CLI and C setter wiring."""

from __future__ import annotations

import numpy as np

from gigalog.config import SimConfig, add_config_args, config_from_args


def test_obs_v2_from_environ() -> None:
    assert SimConfig.from_environ({}).obs_v2 is False
    assert SimConfig.from_environ({"GIGALOG_OBS2": "1"}).obs_v2 is True
    assert SimConfig.from_environ({"GIGALOG_OBS2": "0"}).obs_v2 is False


def test_obs_v2_cli_flag() -> None:
    import argparse

    p = argparse.ArgumentParser()
    add_config_args(p)
    assert config_from_args(p.parse_args(["--obs-v2"]), base=SimConfig()).obs_v2 is True
    assert config_from_args(p.parse_args([]), base=SimConfig()).obs_v2 is False


def test_obs_v2_changes_partner_slot() -> None:
    import gigalog

    def first_obs(flag: bool) -> np.ndarray:
        env = gigalog.make_env(SimConfig(n_envs=1, families=("hall",), threads=1, obs_v2=flag))
        try:
            obs, _ = env.reset(seed=900000)
            return obs.copy()
        finally:
            env.close()

    a, b = first_obs(False), first_obs(True)
    assert a.shape == b.shape
    assert not np.array_equal(a, b)
