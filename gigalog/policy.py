"""Policy network shared by every AMR and forklift, and a loader for trained checkpoints.

Architecture (GigaFlow / PufferDrive style):

* ego + task encoder: MLP over the robot's own state and its current order;
* rays + clearance encoder: MLP over the ray casts at three heights and the overhead clearance ahead;
* partner encoder: one shared MLP per nearby agent, max-pooled (empty slots are masked out);
* a 256-unit trunk, a multi-discrete action head (accel 5, steer 7, mast 3, interact 2) and a value head.

The observation layout constants mirror ``csrc/core/types.h`` and ``csrc/core/obs.h``;
docs/SIM_RULES.md lists every index.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

# Observation layout (csrc/core/types.h, csrc/core/obs.h, docs/SIM_RULES.md).
OBS_EGO = 16  # ego state
OBS_TASK = 12  # current order
NRAY = 24  # rays around the robot
NSLICE = 3  # height slices per ray
NCLR = 8  # overhead clearance points along the route ahead
NPART = 8  # nearest partners (robots and people)
OBS_PART = 14  # features per partner
OBS_MOTION = 8  # extra features per partner with the partner motion block (--obs_motion), after OBS_DIM
I_TASK = OBS_EGO
I_RAY = OBS_EGO + OBS_TASK
I_CLR = I_RAY + NRAY * NSLICE
I_PART = I_CLR + NCLR
OBS_DIM = I_PART + NPART * OBS_PART
"""Observation size per robot (220)."""
ACT_NVEC = [5, 7, 3, 2]
"""Action heads: accel, steer, mast, interact."""

_RELU_GAIN = np.sqrt(2)  # orthogonal-init gain for ReLU layers (CleanRL convention)


def layer(in_dim: int, out_dim: int, std: float = _RELU_GAIN) -> nn.Linear:
    """Linear layer with orthogonal weights (gain ``std``) and zero bias."""
    lin = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


class Policy(nn.Module):
    """Actor-critic network over batched observations ``(B, OBS_DIM)``.

    The submodule names (``ego``, ``ray``, ``part``, ``trunk``, ``pi``, ``v``) are the state_dict keys of
    every checkpoint; do not rename them.
    """

    def __init__(self, hidden: int = 256, obs_motion: bool = False) -> None:
        """Build the network (draws the initial weights from torch's global RNG).

        Args:
            hidden: Width of the shared trunk.
            obs_motion: The observation has the partner motion block (``OBS_DIM + NPART * OBS_MOTION``).
        """
        super().__init__()
        self.obs_motion = obs_motion
        self.ego = nn.Sequential(layer(OBS_EGO + OBS_TASK, 128), nn.ReLU(), layer(128, 128), nn.ReLU())
        self.ray = nn.Sequential(layer(NRAY * NSLICE + NCLR, 128), nn.ReLU(), layer(128, 128), nn.ReLU())
        self.part = nn.Sequential(
            layer(OBS_PART + (OBS_MOTION if obs_motion else 0), 64), nn.ReLU(), layer(64, 128), nn.ReLU()
        )
        self.trunk = nn.Sequential(layer(384, hidden), nn.ReLU(), layer(hidden, hidden), nn.ReLU())
        self.pi = layer(hidden, sum(ACT_NVEC), std=0.01)
        self.v = layer(hidden, 1, std=1.0)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Trunk features ``(B, hidden)`` of observations ``x`` ``(B, OBS_DIM)``."""
        ego = self.ego(x[:, :I_RAY])
        rays = self.ray(x[:, I_RAY:I_PART])
        partners, valid_slot = self.partner_inputs(x)
        valid = valid_slot.unsqueeze(-1).float()
        # Empty partner slots get a large negative value so the max-pool ignores them; with no partner at
        # all the clamp turns the pooled features into zeros.
        pf = self.part(partners) * valid - (1 - valid) * 1e3
        pf = pf.max(1).values.clamp(min=0)
        return self.trunk(torch.cat([ego, rays, pf], -1))

    def partner_inputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inputs of the partner encoder ``(B, NPART, features)`` and the mask of used slots ``(B, NPART)``."""
        partners = x[:, I_PART:OBS_DIM].reshape(-1, NPART, OBS_PART)
        valid = partners.abs().sum(-1) > 0
        if self.obs_motion:
            partners = torch.cat([partners, x[:, OBS_DIM:].reshape(-1, NPART, OBS_MOTION)], -1)
        return partners, valid

    def load_weights(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load a checkpoint's weights; a policy with the motion block also takes one trained without it.

        The new partner inputs then start with zero weights, so the policy behaves exactly like the old one
        until it is trained further.
        """
        state = dict(state)
        w = state["part.0.weight"]
        if self.obs_motion and w.shape[1] == OBS_PART:
            state["part.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], OBS_MOTION)], 1)
        self.load_state_dict(state)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the concatenated action logits ``(B, sum(ACT_NVEC))`` and the value ``(B,)``."""
        h = self.features(x)
        return self.pi(h), self.v(h).squeeze(-1)

    @staticmethod
    def split(logits: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Split concatenated logits into one tensor per action head."""
        return torch.split(logits, ACT_NVEC, dim=-1)

    def act(
        self, x: torch.Tensor, greedy: bool = False, temp: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Choose actions for observations ``x``.

        Args:
            x: Observations ``(B, OBS_DIM)``.
            greedy: Take the argmax of the motion and mast heads. The binary interact head is still
                sampled, so a robot at its station with p(interact) < 0.5 does not wait forever.
            temp: Evaluation-time sampling temperature of the motion and mast heads (their logits are
                divided by it; < 1 is closer to greedy). 1 leaves the logits untouched, as in training.
                Log-prob and entropy are those of the tempered distributions.

        Returns:
            ``(actions (B, 4) long, log_prob (B,), entropy (B,), value (B,))``, with log-prob and entropy
            summed over the heads. Sampling draws from torch's global RNG.
        """
        logits, v = self.forward(x)
        acts: list[torch.Tensor] = []
        logps: list[torch.Tensor] = []
        ents: list[torch.Tensor] = []
        for k, lg in enumerate(self.split(logits)):
            if temp != 1.0 and k < 3:  # eval-time temperature on the motion/mast heads
                lg = lg / temp
            d = torch.distributions.Categorical(logits=lg)
            a = lg.argmax(-1) if (greedy and len(acts) < 3) else d.sample()
            acts.append(a)
            logps.append(d.log_prob(a))
            ents.append(d.entropy())
        return torch.stack(acts, -1), torch.stack(logps, -1).sum(-1), torch.stack(ents, -1).sum(-1), v

    def evaluate(self, x: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Log-prob ``(B,)`` and entropy ``(B,)`` of actions ``a`` ``(B, 4)``, and the value ``(B,)``."""
        logits, v = self.forward(x)
        logps, ents = [], []
        for k, lg in enumerate(self.split(logits)):
            d = torch.distributions.Categorical(logits=lg)
            logps.append(d.log_prob(a[:, k]))
            ents.append(d.entropy())
        return torch.stack(logps, -1).sum(-1), torch.stack(ents, -1).sum(-1), v


def load_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a training checkpoint onto the CPU.

    Tensors saved from a GPU load on a CPU-only machine (``map_location="cpu"``), and only tensors and
    plain Python values are unpickled (``weights_only=True``): a checkpoint is
    ``{"model": state_dict, "step": int, "args": {flag: value}, "dock_u": float}``.

    Args:
        path: The ``.pt`` file.

    Returns:
        The checkpoint dict.
    """
    return torch.load(path, map_location="cpu", weights_only=True)


def policy_fn(
    model: Policy | LoadedPolicy, greedy: bool = False, temp: float = 1.0
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a model as a numpy function ``obs (N, OBS_DIM) float32 -> actions (N, 4) int32`` (no autograd).

    Args:
        model: The policy.
        greedy: Argmax of the motion and mast heads (see :meth:`Policy.act`). The default samples, as the
            policy was trained and as everything else in the package defaults to; greedy driving deadlocks.
        temp: Sampling temperature of the motion and mast heads (see :meth:`Policy.act`; 1 = as trained).

    Returns:
        The wrapped function; sampling draws from torch's global RNG.
    """

    def f(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            # temp only when set, so models whose act() has no temp argument keep working
            kw = {"temp": temp} if temp != 1.0 else {}
            a, _, _, _ = model.act(torch.from_numpy(obs), greedy=greedy, **kw)
        return a.numpy().astype(np.int32)

    return f


class LoadedPolicy:
    """A trained checkpoint ready for evaluation: callable ``obs (N, OBS_DIM) float32 -> actions (N, 4) int32``.

    It also has ``act()`` and ``eval()`` like :class:`Policy`, so it can be passed wherever a Policy model is
    expected.

    Attributes:
        model: The :class:`Policy` module (in eval mode).
        ped_obs: The checkpoint was trained with the people-cap observation (``--ped_obs``).
        greedy: None = follow ``SimConfig.greedy``; True / False = force greedy / sampled actions.
        temperature: None = follow ``SimConfig.temperature``; a number forces that sampling temperature.
        args: Training arguments stored in the checkpoint.
        path: Checkpoint path, if loaded from a file.
    """

    def __init__(
        self,
        model: Policy,
        ped_obs: bool = False,
        greedy: bool | None = None,
        args: Mapping[str, Any] | None = None,
        path: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self.model = model
        self.ped_obs = bool(ped_obs)
        self.greedy = greedy
        self.temperature = temperature
        self.args = dict(args or {})
        self.obs_motion = bool(getattr(model, "obs_motion", False))
        self.path = path

    @classmethod
    def load(
        cls, path: str | os.PathLike[str], greedy: bool | None = None, temperature: float | None = None
    ) -> LoadedPolicy:
        """Load a checkpoint written by :mod:`gigalog.train` (``{"model": state_dict, "args": {...}, ...}``).

        The weights are loaded onto the CPU (see :func:`load_checkpoint`).
        """
        path = os.fspath(path)
        ck = load_checkpoint(path)
        args = ck.get("args", {})
        model = Policy(obs_motion=bool(args.get("obs_motion", 0)))
        model.load_state_dict(ck["model"])
        model.eval()
        # SimConfig.apply reads .ped_obs from whatever model it is given, including the bare Policy.
        ped_obs = bool(args.get("ped_obs", 0))
        model.ped_obs = ped_obs  # type: ignore[assignment]  # plain attribute on the nn.Module
        return cls(model, ped_obs, greedy, args, path, temperature)

    def act(
        self, x: torch.Tensor, greedy: bool = False, temp: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same as :meth:`Policy.act`."""
        return self.model.act(x, greedy=greedy, temp=temp)

    def eval(self) -> LoadedPolicy:
        """Return self; the model is already in eval mode (mirrors ``nn.Module.eval``)."""
        return self

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Actions ``(N, 4)`` int32 for observations ``(N, OBS_DIM)``; greedy only if ``greedy`` is True, at
        ``temperature`` if set (else 1)."""
        temp = 1.0 if self.temperature is None else float(self.temperature)
        with torch.no_grad():
            a, _, _, _ = self.model.act(
                torch.from_numpy(np.ascontiguousarray(obs, np.float32)), greedy=bool(self.greedy), temp=temp
            )
        return a.numpy().astype(np.int32)
