# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q/K norm rebalancing (turboquant.qk_balance): every attention score kept,
K's widest channel brought down, and engaged only with protection given up."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.engine.arg_utils import _wants_qk_balance
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.quantization.turboquant.qk_balance import (
    balance_qk_norms,
)

DIM, HEADS = 16, 3


def _norm(w: torch.Tensor, gemma: bool) -> nn.Module:
    # A norm that only holds its weight: the rebalancing reads and writes the
    # weight, and the class says how the gain is held.
    cls = GemmaRMSNorm if gemma else nn.Module
    n = cls.__new__(cls)
    nn.Module.__init__(n)
    n.weight = nn.Parameter(w)
    return n


def _attention(gemma: bool, neox: bool, rotary_dim: int = DIM, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    offset = 1.0 if gemma else 0.0
    kgain = torch.rand(DIM, generator=g) + 0.5
    kgain[3] = 40.0  # a channel large on every token, as Qwen3-4B's layer 0
    attn = nn.Module()
    attn.head_dim = DIM
    attn.q_norm = _norm(torch.rand(DIM, generator=g) + 0.5 - offset, gemma)
    attn.k_norm = _norm(kgain - offset, gemma)
    attn.rotary_emb = SimpleNamespace(rotary_dim=rotary_dim, is_neox_style=neox)
    model = nn.Module()
    model.attn = attn
    q = torch.randn(5, HEADS, DIM, generator=g)
    k = torch.randn(7, HEADS, DIM, generator=g)
    return model, q, k, offset


def _rope(x, pos, rotary_dim, neox):
    rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rotary_dim // 2
    ang = pos[:, None, None] / (10000 ** (torch.arange(half) / half))
    if neox:
        a, b = rot[..., :half], rot[..., half:]
        out = torch.cat([a * ang.cos() - b * ang.sin(), b * ang.cos() + a * ang.sin()], -1)
    else:
        a, b = rot[..., 0::2], rot[..., 1::2]
        out = torch.stack([a * ang.cos() - b * ang.sin(), b * ang.cos() + a * ang.sin()], -1)
        out = out.flatten(-2)
    return torch.cat([out, rest], -1)


def _scores(model, q, k, offset, rotary_dim, neox):
    def norm(x, w):
        return x / x.pow(2).mean(-1, keepdim=True).sqrt() * (w + offset)

    a = model.attn
    qr = _rope(norm(q, a.q_norm.weight), torch.arange(q.shape[0]).float(), rotary_dim, neox)
    kr = _rope(norm(k, a.k_norm.weight), torch.arange(k.shape[0]).float() + 3, rotary_dim, neox)
    return torch.einsum("qhd,khd->hqk", qr, kr), kr


@pytest.mark.parametrize("gemma", [False, True])
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("rotary_dim", [DIM, DIM // 2])
def test_every_score_kept_and_k_flattened(gemma, neox, rotary_dim):
    model, q, k, offset = _attention(gemma, neox, rotary_dim)
    with torch.no_grad():
        before, k0 = _scores(model, q, k, offset, rotary_dim, neox)
        assert balance_qk_norms(model, clamp=16.0) == 1
        after, k1 = _scores(model, q, k, offset, rotary_dim, neox)
    torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-4)
    assert k1.abs().max() < k0.abs().max() / 2


def test_a_module_whose_channels_cannot_be_paired_is_left_alone():
    model, *_ = _attention(gemma=False, neox=True)
    del model.attn.rotary_emb  # nothing says how its channels pair
    k = model.attn.k_norm.weight.detach().clone()
    assert balance_qk_norms(model) == 0
    torch.testing.assert_close(model.attn.k_norm.weight.detach(), k)


def test_the_clamp_bounds_the_factor():
    model, *_ = _attention(gemma=False, neox=True)
    k = model.attn.k_norm.weight.detach().clone()
    balance_qk_norms(model, clamp=4.0)
    ratio = k / model.attn.k_norm.weight.detach()
    assert ratio.max() <= 4.0 + 1e-5 and ratio.min() >= 0.25 - 1e-5


@pytest.mark.parametrize(
    "boundary_n, skip, wanted",
    [
        (0, [], True),  # protection given up entirely
        (0, ["sliding_window"], True),  # a type name is not protection
        (0, ["0"], False),  # layer 0 kept native: protection, as before
        (None, [], False),  # stock boundary layers
        (2, [], False),
    ],
)
def test_engaged_only_with_protection_given_up(boundary_n, skip, wanted):
    assert _wants_qk_balance(boundary_n, skip) is wanted
