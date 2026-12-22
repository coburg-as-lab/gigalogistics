"""Faster CPU rollout inference and PPO updates for :mod:`gigalog.train` (``--fast 1``).

Same losses, same network and same checkpoint format as the default learner, with four changes:

* each minibatch is split into cache-sized chunks whose gradients are accumulated;
* the chunks run on ``--threads`` data-parallel Python threads (PyTorch releases the GIL inside its
  operators) with one intra-op thread each, instead of intra-op parallelism on one large batch;
* the encoders and the trunk run in bfloat16 where the CPU has native support (AMX or AVX512-BF16); the
  action logits, the value and all losses stay in float32;
* the actions are drawn with one Gumbel-max per head instead of ``torch.distributions``.

A run is therefore statistically equivalent, not bit-identical, to one with the default learner, which is
why it is opt-in. ``--aux`` and ``--anchor`` are not supported.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

from .policy import ACT_NVEC, I_PART, I_RAY, Policy

CHUNK = 1024
"""Samples per forward/backward pass (fits the activations into the L2 cache)."""


def has_native_bf16() -> bool:
    """True if the CPU multiplies bfloat16 matrices in hardware (otherwise emulation is slower than float32)."""
    try:
        with open("/proc/cpuinfo") as f:
            flags = f.read()
    except OSError:
        return False
    return "amx_bf16" in flags or "avx512_bf16" in flags


def features(model: Policy, x: torch.Tensor) -> torch.Tensor:
    """:meth:`Policy.features` with a cheaper partner pooling (equal up to rounding).

    The partner encoder ends in a ReLU, so its outputs are >= 0 and masking an empty slot with 0 before the
    max gives the same pooled features as the large negative fill and clamp of the original. Slots that are
    empty for the whole chunk are skipped (partners fill the slots from the front).
    """
    ego = model.ego(x[:, :I_RAY])
    rays = model.ray(x[:, I_RAY:I_PART])
    partners, valid = model.partner_inputs(x)
    k = max(1, int(valid.sum(1).max()))
    pooled = model.part(partners[:, :k]).masked_fill(~valid[:, :k].unsqueeze(-1), 0.0).max(1).values
    return model.trunk(torch.cat([ego, rays, pooled], -1))


class FastLearner:
    """Data-parallel policy inference and PPO updates on CPU threads."""

    def __init__(self, model: Policy, threads: int, bf16: bool | None = None) -> None:
        """Create the worker threads and one gradient replica of ``model`` per thread.

        Args:
            model: The policy that is trained in place.
            threads: Worker threads.
            bf16: Run the encoders and the trunk in bfloat16 (None = if the CPU supports it natively).
        """
        self.model = model
        self.threads = max(1, threads)
        self.bf16 = has_native_bf16() if bf16 is None else bf16
        self.pool = ThreadPoolExecutor(self.threads, initializer=torch.set_num_threads, initargs=(1,))
        self.replicas = [copy.deepcopy(model) for _ in range(self.threads)]
        for r in self.replicas:  # the replicas share the weights and only own their gradients
            for p, q in zip(r.parameters(), model.parameters(), strict=True):
                p.data = q.data

    def close(self) -> None:
        """Stop the worker threads."""
        self.pool.shutdown()

    def _forward(self, model: Policy, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=self.bf16):
            h = features(model, x)
        h = h.float()
        return model.pi(h), model.v(h).squeeze(-1)

    def _map(self, fn: Callable[[int, int, int], Any], n: int) -> list[Any]:
        """Run ``fn(worker, start, end)`` over ``n`` samples, one contiguous part per worker."""
        cuts = [n * k // self.threads for k in range(self.threads + 1)]
        return list(self.pool.map(fn, range(self.threads), cuts[:-1], cuts[1:]))

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions; returns ``(actions (N, 4) long, log_prob (N,), value (N,))``."""
        noise = -torch.log(-torch.log(torch.rand(obs.shape[0], sum(ACT_NVEC)).clamp(1e-10, 1 - 1e-7)))

        def part(k: int, i: int, j: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            with torch.no_grad():
                logits, v = self._forward(self.model, obs[i:j])
                acts, logp = [], torch.zeros(j - i)
                for lg, g in zip(Policy.split(logits), Policy.split(noise[i:j]), strict=True):
                    a = (lg + g).argmax(-1, keepdim=True)
                    logp += torch.log_softmax(lg, -1).gather(1, a).squeeze(1)
                    acts.append(a)
                return torch.cat(acts, 1), logp, v

        act, logp, v = zip(*self._map(part, obs.shape[0]), strict=True)
        return torch.cat(act), torch.cat(logp), torch.cat(v)

    def update(
        self, opt: torch.optim.Optimizer, a: argparse.Namespace, batch: Sequence[torch.Tensor], value_only: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """The PPO update of :func:`gigalog.train.ppo_update` (clipped policy and value loss, entropy bonus).

        Returns:
            Policy loss, value loss and mean entropy of the last minibatch, or None without samples.
        """
        fo, fa, fl, fadv, fret, fv = batch[:6]
        if a.adv_clip > 0:  # a few huge collision advantages would otherwise set the scale of all the others
            lim = a.adv_clip * float(fadv.abs().median())
            fadv = fadv.clamp(-lim, lim)
        # --vnorm: value loss in units of the return variance, so that rare large collision costs do not make its
        # gradient drown the policy gradient in the shared trunk and in the global norm clipping
        vscale = 1.0 / max(1.0, float(fret.var())) if a.vnorm else 1.0
        n_samples = fo.shape[0]
        out = None
        for _ in range(a.epochs):
            perm = torch.randperm(n_samples)
            for s in range(0, n_samples, a.minibatch):
                idx = perm[s : s + a.minibatch]
                out = self._minibatch(opt, a, [x[idx] for x in (fo, fa, fl, fadv, fret, fv)], value_only, vscale)
        return out

    def _minibatch(
        self, opt: torch.optim.Optimizer, a: argparse.Namespace, mb: list[torch.Tensor], value_only: bool, vscale: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mo, ma, ml, mad, mret, mv = mb
        n = mo.shape[0]
        mad = (mad - mad.mean()) / (mad.std() + 1e-8)

        def work(k: int, i0: int, i1: int) -> torch.Tensor:
            m = self.replicas[k]
            m.zero_grad(set_to_none=True)
            tot = torch.zeros(3)
            for i in range(i0, i1, CHUNK):
                c = slice(i, min(i + CHUNK, i1))
                logits, v = self._forward(m, mo[c])
                nl = torch.zeros(v.shape[0])
                ent = torch.zeros(v.shape[0])
                for h, lg in enumerate(Policy.split(logits)):
                    lp = torch.log_softmax(lg, -1)
                    nl = nl + lp.gather(1, ma[c, h : h + 1]).squeeze(1)
                    ent = ent - (lp.exp() * lp).sum(-1)
                ratio = (nl - ml[c]).exp()
                ad = mad[c]
                pl = torch.max(-ad * ratio, -ad * ratio.clamp(1 - a.clip, 1 + a.clip)).sum() / n
                vclip = float("inf") if a.vnorm else a.clip * 5
                vcl = mv[c] + (v - mv[c]).clamp(-vclip, vclip)
                vl = 0.5 * torch.max((v - mret[c]) ** 2, (vcl - mret[c]) ** 2).sum() / n
                en = ent.sum() / n
                (0.5 * vscale * vl if value_only else pl + 0.5 * vscale * vl - a.ent * en).backward()
                tot += torch.stack([pl, vl, en]).detach()
            return tot

        tot = torch.stack(self._map(work, n)).sum(0)
        for p, *reps in zip(self.model.parameters(), *(r.parameters() for r in self.replicas), strict=True):
            grads = [r.grad for r in reps if r.grad is not None]
            p.grad = torch.stack(grads).sum(0) if grads else None
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        opt.step()
        return tot[0], tot[1], tot[2]
