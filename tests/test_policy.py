"""Policy network and checkpoint loading (gigalog/policy.py, gigalog.load_policy)."""

import pickle

import numpy as np
import pytest
import torch

import gigalog
from gigalog.policy import ACT_NVEC, OBS_DIM, LoadedPolicy, Policy, layer, policy_fn


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Policy().eval()


def _obs(n, seed=0):
    return np.random.default_rng(seed).normal(size=(n, OBS_DIM)).astype(np.float32)


def test_obs_layout_constants():
    assert OBS_DIM == 220 and ACT_NVEC == [5, 7, 3, 2]


def test_layer_init():
    torch.manual_seed(0)
    lin = layer(8, 4, std=1.0)
    assert lin.weight.shape == (4, 8) and torch.all(lin.bias == 0)
    w = lin.weight.detach()
    assert torch.allclose(w @ w.T, torch.eye(4), atol=1e-5)  # orthogonal rows


@pytest.mark.parametrize("batch", [1, 7])
def test_forward_shapes(model, batch):
    x = torch.from_numpy(_obs(batch))
    logits, v = model(x)
    assert logits.shape == (batch, sum(ACT_NVEC)) and v.shape == (batch,)
    heads = Policy.split(logits)
    assert [h.shape[-1] for h in heads] == ACT_NVEC
    assert model.features(x).shape == (batch, 256)


def test_hidden_width():
    torch.manual_seed(0)
    m = Policy(hidden=32)
    assert m.features(torch.zeros(2, OBS_DIM)).shape == (2, 32)


def test_no_partners_is_finite(model):
    x = torch.from_numpy(_obs(3))
    x[:, OBS_DIM - 8 * 14 :] = 0  # every partner slot empty
    logits, v = model(x)
    assert torch.isfinite(logits).all() and torch.isfinite(v).all()


def test_act_shapes_and_ranges(model):
    x = torch.from_numpy(_obs(64))
    torch.manual_seed(1)
    a, logp, ent, v = model.act(x)
    assert a.shape == (64, 4) and logp.shape == (64,) and ent.shape == (64,) and v.shape == (64,)
    assert (a >= 0).all() and (a < torch.tensor(ACT_NVEC)).all()
    assert (logp <= 0).all() and (ent >= 0).all()


def test_act_sampling_follows_torch_seed(model):
    x = torch.from_numpy(_obs(32))
    torch.manual_seed(5)
    a1 = model.act(x)[0]
    torch.manual_seed(5)
    a2 = model.act(x)[0]
    assert torch.equal(a1, a2)


def test_greedy_is_argmax_for_motion_and_mast(model):
    x = torch.from_numpy(_obs(32))
    logits, _ = model(x)
    want = torch.stack([h.argmax(-1) for h in Policy.split(logits)[:3]], -1)
    for seed in (0, 1):
        torch.manual_seed(seed)
        a = model.act(x, greedy=True)[0]
        assert torch.equal(a[:, :3], want)  # the interact head is still sampled


def test_policy_fn_samples_by_default(model):
    obs = torch.from_numpy(_obs(64))
    torch.manual_seed(5)
    a = policy_fn(model)(obs.numpy())
    torch.manual_seed(5)
    b = model.act(obs, greedy=False)[0].numpy()
    torch.manual_seed(5)
    g = model.act(obs, greedy=True)[0].numpy()
    assert np.array_equal(a, b) and not np.array_equal(a, g)


def test_policy_fn(model):
    f = policy_fn(model, greedy=True)
    a = f(_obs(5))
    assert a.shape == (5, 4) and a.dtype == np.int32


def _save_ckpt(path, args):
    torch.manual_seed(0)
    torch.save({"model": Policy().state_dict(), "step": 0, "args": args, "dock_u": 0.0}, path)


@pytest.mark.parametrize(
    "args,ped_obs", [({"ped_obs": 1, "mode": 0}, True), ({"ped_obs": 0}, False), ({}, False), (None, False)]
)
def test_load_policy_ped_obs_from_args(tmp_path, args, ped_obs):
    path = str(tmp_path / "m.pt")
    if args is None:
        torch.save({"model": Policy().state_dict()}, path)
    else:
        _save_ckpt(path, args)
    pol = gigalog.load_policy(path)
    assert isinstance(pol, LoadedPolicy)
    assert pol.ped_obs is ped_obs and pol.model.ped_obs is ped_obs
    assert pol.path == path and pol.greedy is None and pol.args == (args or {})
    assert not pol.model.training and pol.eval() is pol


def test_loaded_policy_call(tmp_path):
    path = str(tmp_path / "m.pt")
    _save_ckpt(path, {})
    pol = gigalog.load_policy(path, greedy=True)
    obs = _obs(6).astype(np.float64)  # converted to float32
    a = pol(obs)
    assert a.shape == (6, 4) and a.dtype == np.int32
    assert np.array_equal(a[:, :3], pol(obs)[:, :3])
    a2 = pol.act(torch.from_numpy(_obs(6)), greedy=True)[0]
    assert a2.shape == (6, 4)


def test_load_checkpoint_on_cpu(tmp_path, monkeypatch):
    """Checkpoints load onto the CPU with weights_only (a GPU-saved checkpoint must load without CUDA)."""
    from gigalog import policy as P

    path = tmp_path / "m.pt"
    _save_ckpt(str(path), {"ped_obs": 1, "init": None, "lr": 5e-4, "run": "runs/x"})
    seen = []
    orig = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: seen.append(k) or orig(*a, **k))
    pol = gigalog.load_policy(path)  # an os.PathLike works too
    assert pol.path == str(path) and pol.ped_obs is True
    assert seen == [{"map_location": "cpu", "weights_only": True}]
    ck = P.load_checkpoint(path)
    assert all(t.device.type == "cpu" for t in ck["model"].values())


def test_load_checkpoint_rejects_arbitrary_objects(tmp_path):
    from gigalog import policy as P

    path = tmp_path / "evil.pt"
    torch.save({"model": {}, "args": {"x": np.random.default_rng(0)}}, path)
    with pytest.raises(pickle.UnpicklingError):
        P.load_checkpoint(path)


def test_loaded_policy_wrong_architecture(tmp_path):
    path = str(tmp_path / "m.pt")
    torch.save({"model": Policy(hidden=32).state_dict(), "args": {}}, path)
    with pytest.raises(RuntimeError):
        gigalog.load_policy(path)


@pytest.mark.needs_ckpt
@pytest.mark.parametrize("mode,ped_obs", [(0, False), (1, False)])
def test_load_final_checkpoints(mode, ped_obs):
    from conftest import ckpt_path

    pol = gigalog.load_policy(ckpt_path(mode))
    assert pol.args["mode"] == mode and pol.ped_obs is ped_obs
    a = pol(_obs(4))
    assert ((a >= 0) & (a < np.array(ACT_NVEC))).all()


def test_evaluate_matches_act(model):
    x = torch.from_numpy(_obs(16))
    torch.manual_seed(2)
    a, logp, ent, v = model.act(x)
    logp2, ent2, v2 = model.evaluate(x, a)
    assert torch.allclose(logp, logp2) and torch.allclose(ent, ent2) and torch.allclose(v, v2)


@pytest.mark.slow
def test_golden_tiny_checkpoint_is_deterministic(tmp_path):
    """The golden case m1_tiny_policy builds its checkpoint at run time; it must be the same every time."""
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden"))
    try:
        import cases as G
    finally:
        sys.path.pop(0)
    case = G.CASES["m1_tiny_policy"]
    assert case["ckpt"] == G.TINY and G.is_policy(case) and G.missing_ckpt(case, str(tmp_path)) is None
    # only run-time checkpoint cases carry the key, so the case definitions of the older refs stay valid
    assert all(c.get("ckpt", G.TINY) == G.TINY for c in G.CASES.values())
    assert "ckpt" not in G.CASES["m0_v5b_policy"] and "setters" not in G.CASES["m0_v5b_policy"]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    a, b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    G.write_tiny_ckpt(root, a)
    G.write_tiny_ckpt(root, b)
    sa, sb = gigalog.load_policy(a).model.state_dict(), gigalog.load_policy(b).model.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
