# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""BF16 inference for the fixed 192-wide G2 checkpoint, with FP32 reductions."""

import torch
import triton
import triton.language as tl


@triton.jit
def _residual_norm(X, Y, W, B, H, Z, EPS: tl.constexpr):
    j = tl.arange(0, 256)
    mask = j < 192
    idx = tl.program_id(0) * 192 + j
    x = tl.load(X + idx, mask, 0.0).to(tl.float32) + tl.load(Y + idx, mask, 0.0).to(tl.float32)
    centered = tl.where(mask, x - tl.sum(x, 0) / 192.0, 0.0)
    inv = tl.rsqrt(tl.sum(centered * centered, 0) / 192.0 + EPS)
    w = tl.load(W + j, mask, 0.0).to(tl.float32)
    b = tl.load(B + j, mask, 0.0).to(tl.float32)
    if H is not None:
        tl.store(H + idx, x, mask)
    tl.store(Z + idx, centered * inv * w + b, mask)


@triton.jit
def _neighbors(X, Adj, Z, N: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 256)
    total = tl.full((256,), 0.0, tl.float32)
    count = 0
    for i in tl.static_range(K):
        src = tl.load(Adj + (row % N) * K + i)
        total += tl.load(X + ((row // N) * N + src) * 192 + j, (j < 192) & (src >= 0), 0.0).to(tl.float32)
        count += (src >= 0).to(tl.int32)
    tl.store(Z + row * 192 + j, total / count, j < 192)


def trunk(net, features, neighbors):
    """Gather one world's fixed joint graph per replica and fuse both residual normalizations."""
    x = net.input_encoder(features.bfloat16())
    block = net.blocks[0]
    mean = torch.empty_like(x)
    _neighbors[(len(x),)](block.norm1(x), neighbors, mean, *neighbors.shape, num_warps=1)
    h, z = torch.empty_like(x), torch.empty_like(x)
    norm = block.norm2
    _residual_norm[(len(x),)](x, block.projection(mean), norm.weight, norm.bias, h, z, norm.eps, num_warps=1)
    fc = block.mlp[0]
    expanded = torch._addmm_activation(fc.bias, z, fc.weight.T, use_gelu=True)
    norm = net.output_norm
    _residual_norm[(len(x),)](h, block.mlp[2](expanded), norm.weight, norm.bias, None, z, norm.eps, num_warps=1)
    return z
