# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q/K norm rebalancing: what lets a packed KV cache go without boundary layers.

A QK-norm attention layer's key is RMS-normalized and then multiplied by
``k_norm``'s gain, so a channel the gain makes large is large on every token.
On Qwen3-4B that is layer 0 alone -- its ``k_norm`` gain peaks at 44 against a
median of 1.95, max/median 22.6 where no other layer passes 7.5 -- and it is
all that boundary protection buys there: TurboQuant with no layer native loses
9.0 points on GSM8K (1319, 5-shot), and 1.0 rebalanced, against 2.1 with its
stock first/last-two layers native (vllm-untwisted docs/kv-formats.md).

Scaling Q's gain by ``d`` and K's by ``1/d`` leaves every q.k as it was, and
``d = sqrt(k_gain / q_gain)`` makes the two equal, flattening K's channels
before they are quantized. ``d`` is uniform within a RoPE pair -- the pair's
RMS -- so it commutes with the rotation. ManifoldKV (vllm#72859) does this in
its kernels (``compute_postrope_cs_precond``); folded into the norm weights
once at load it costs nothing at runtime, for any KV cache.

Engaged by giving up boundary protection entirely (``boundary:0`` with no layer
listed native, ``CacheConfig.kv_qk_balance``): it is what makes that pay. Not
yet for FlashInfer's fp8 or NVFP4 caches: against each as served it cost GSM8K
2.8 and 3.3 points (1319) where NVFP4 gained 4.4 on 32K needles, for reasons
not yet known.
"""

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm

logger = init_logger(__name__)

#: How far a pair's magnitude may move between Q and K: ManifoldKV's bound,
#: and the better of 4 and 16 measured with TurboQuant (GSM8K -2.2 against
#: -4.4, Qwen3-4B, 500 items).
CLAMP = 4.0


def _pair_rms(g: torch.Tensor, rotary_dim: int, neox: bool) -> torch.Tensor:
    """Each channel's gain, replaced within the rotary dims by its RoPE pair's
    RMS: the two channels of a pair rotate into each other, so they must share
    one factor. NeoX pairs channel i with i + rotary_dim / 2, GPT-J with i ^ 1."""
    out = g.abs().clone()
    idx = torch.arange(rotary_dim, device=g.device)
    mate = (idx + rotary_dim // 2) % rotary_dim if neox else idx ^ 1
    out[:rotary_dim] = torch.sqrt(0.5 * (g[:rotary_dim] ** 2 + g[mate] ** 2))
    return out


def _spread(g: torch.Tensor) -> float:
    g = g.abs()
    return float(g.max() / g.median().clamp_min(1e-12))


@torch.no_grad()
def balance_qk_norms(model: nn.Module, clamp: float = CLAMP) -> int:
    """Rebalance every attention module's ``q_norm``/``k_norm`` gains in place.

    A module qualifies with both norms over one head dimension and a
    ``rotary_emb`` to say how its channels pair; Gemma-style norms (Qwen3.5,
    Qwen3-Next) hold their gain as ``1 + weight``. Returns how many were
    rebalanced. A model with none -- no QK-norm -- is left as it was, and the
    log says that its unprotected layers stay so.
    """
    done: list[tuple[str, float, float]] = []
    for name, mod in model.named_modules():
        qn, kn = getattr(mod, "q_norm", None), getattr(mod, "k_norm", None)
        rope = getattr(mod, "rotary_emb", None)
        qw, kw = getattr(qn, "weight", None), getattr(kn, "weight", None)
        if qw is None or kw is None or rope is None or qw.shape != kw.shape:
            continue
        dim = kw.numel()
        if dim != getattr(mod, "head_dim", dim):
            continue  # a norm over all heads at once: no one pairing to keep
        rotary_dim = int(getattr(rope, "rotary_dim", dim) or dim)
        if rotary_dim > dim or rotary_dim % 2:
            continue
        neox = bool(getattr(rope, "is_neox_style", True))
        offset = 1.0 if isinstance(kn, GemmaRMSNorm) else 0.0
        gq, gk = qw.float() + offset, kw.float() + offset
        d = torch.sqrt(
            _pair_rms(gk, rotary_dim, neox).clamp_min(1e-6)
            / _pair_rms(gq, rotary_dim, neox).clamp_min(1e-6)
        ).clamp(1.0 / clamp, clamp)
        qw.copy_((gq * d - offset).to(qw.dtype))
        kw.copy_((gk / d - offset).to(kw.dtype))
        done.append((name, _spread(gk), _spread(gk / d)))
    if done:
        worst = max(done, key=lambda t: t[1])
        logger.info(
            "Q/K norm rebalancing for a cache without boundary layers: %d "
            "attention layers; the widest K gain, %s's, max/median %.1f -> %.1f",
            len(done), worst[0], worst[1], worst[2],
        )
    else:
        logger.warning(
            "boundary:0 asked for Q/K norm rebalancing, but the model has no "
            "QK-norm attention to rebalance: its layers stay unprotected"
        )
    return len(done)
