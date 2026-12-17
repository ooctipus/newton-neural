# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""BF16 inference for the fixed 192-wide G2 checkpoint, with FP32 reductions."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _residual_norm(X, Y, W, B, H, Z, EPS: tl.constexpr):
    j = tl.arange(0, 256)
    mask = j < 192
    idx = tl.program_id(0) * 192 + j
    x = tl.load(X + idx, mask, 0.0).to(tl.float32)
    if Y is not None:
        x += tl.load(Y + idx, mask, 0.0).to(tl.float32)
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
    h, z = torch.empty_like(x), torch.empty_like(x)
    norm = block.norm1
    _residual_norm[(len(x),)](x, None, norm.weight, norm.bias, None, z, norm.eps, num_warps=1)
    _neighbors[(len(x),)](z, neighbors, mean, *neighbors.shape, num_warps=1)
    norm = block.norm2
    _residual_norm[(len(x),)](x, block.projection(mean), norm.weight, norm.bias, h, z, norm.eps, num_warps=1)
    fc = block.mlp[0]
    expanded = torch._addmm_activation(fc.bias, z, fc.weight.T, use_gelu=True)
    norm = net.output_norm
    _residual_norm[(len(x),)](h, block.mlp[2](expanded), norm.weight, norm.bias, None, z, norm.eps, num_warps=1)
    return z


@triton.jit
def _rms(G, Indices, RMS, NV: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    dof = tl.load(Indices + (row % GROUPS) * BLOCK + i)
    x = tl.load(G + (row // GROUPS) * NV + dof, dof >= 0, 0.0)
    peak = tl.maximum(tl.max(tl.abs(x), 0), 1.1754943508222875e-38)
    scaled = x / peak
    rms = peak * tl.sqrt(tl.sum(scaled * scaled, 0) / tl.sum((dof >= 0).to(tl.int32), 0))
    tl.store(RMS + row, tl.maximum(rms, 1.1754943508222875e-38))


@triton.jit
def _pack(G, History, Logs, RMS, Layout, Out, N: tl.constexpr, NV: tl.constexpr, GROUPS: tl.constexpr):
    row = tl.program_id(0)
    w = row // N
    j = tl.arange(0, 64)
    slot = j % 6
    channel = j // 6
    base = Layout + row % N * 8
    dof = tl.load(base + slot)
    group = tl.load(base + 6 + tl.where(j >= 48, j % 2, slot // 3))
    idx = w * NV + dof
    scale = w * GROUPS + group
    valid = (dof >= 0) & (j < 42)
    grad = tl.load(G + idx, valid & (channel == 0), 0.0)
    hist = tl.load(History + idx * 6 + channel - 1, valid & (channel > 0), 0.0)
    value = tl.where(channel == 0, grad, hist)
    norm = tl.load(RMS + scale, valid, 1.0)
    value = tl.where((channel == 0) | (channel % 2 == 1), value / norm, value)
    log = tl.load(Logs + scale, (group >= 0) & (j >= 48), -9.21034037)
    value = tl.where(j >= 48, (log + 9.21034037) / 2.30258509, value)
    value = 10.0 * libdevice.tanh(value / 10.0)
    value = tl.where((j >= 42) & (j < 48), (dof >= 0).to(tl.float32), value)
    tl.store(Out + row * 50 + j, value, j < 50)


@triton.jit
def _pool(H, Starts, Out, N: tl.constexpr, TREES: tl.constexpr):
    row = tl.program_id(0)
    first = tl.load(Starts + row % TREES)
    end = tl.load(Starts + row % TREES + 1)
    j = tl.arange(0, 256)
    x = tl.full((256,), 0.0, tl.float32)
    for i in range(first, end):
        x += tl.load(H + ((row // TREES) * N + i) * 192 + j, j < 192, 0.0).to(tl.float32)
    tl.store(Out + row * 192 + j, x * (1.0 / (end - first)).to(tl.bfloat16).to(tl.float32), j < 192)


@triton.jit
def _head(X, W, B, Out, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 256)
    x = tl.load(X + row * 192 + j, j < 192, 0.0).to(tl.float32)
    v = (x * tl.sigmoid(x)).to(tl.bfloat16).to(tl.float32)
    for i in tl.static_range(WIDTH):
        w = tl.load(W + i * 192 + j, j < 192, 0.0).to(tl.float32)
        tl.store(Out + row * WIDTH + i, tl.sum(w * v, 0) + tl.load(B + i).to(tl.float32))


def _decode(head, features):
    x = head[0](features)
    last = head[2]
    out = x.new_empty((len(x), last.out_features))
    _head[(len(x),)](x, last.weight, last.bias, out, last.out_features, num_warps=1)
    return out


class G2Inference:
    """Cache the joint, scale and pooling layout shared by all replicas of a G2 solver."""

    def __init__(self, optimizer, edges, slots):
        device = optimizer.log.device
        nodes = optimizer.nodes

        def table(rows):
            width = triton.next_power_of_2(max(map(len, rows)))
            return torch.tensor([r + [-1] * (width - len(r)) for r in rows], device=device, dtype=torch.int32)

        neighbors = [[] for _ in range(nodes)]
        for src, dst in edges:
            neighbors[dst].append(src)
        self.neighbors = table(neighbors)
        starts = [0]
        layout = [[-1] * 8 for _ in range(nodes)]
        groups = []
        for owner in optimizer.embodiments:
            mapping = [-1, -1]
            for unit in owner.active_units:
                mapping[unit] = len(groups)
                groups.append([])
            for j in range(starts[-1], starts[-1] + len(owner.joints)):
                layout[j][6:] = mapping
            starts.append(starts[-1] + len(owner.joints))
        for dof, slot in enumerate(slots):
            node, axis = divmod(slot, 6)
            layout[node][axis] = dof
            groups[layout[node][6 + axis // 3]].append(dof)
        self.indices = table(groups)
        self.layout = torch.tensor(layout, device=device, dtype=torch.int32)
        self.starts = torch.tensor(starts, device=device, dtype=torch.int32)
        optimizer.weights.bfloat16()

    def __call__(self, opt, gradient):
        batch, nv = gradient.shape
        nodes = opt.nodes
        trees = len(opt.embodiments)
        rms = torch.empty_like(opt.log)
        features = gradient.new_empty((batch * nodes, 50), dtype=torch.bfloat16)
        _rms[(rms.numel(),)](gradient, self.indices, rms, nv, *self.indices.shape, num_warps=1)
        _pack[(batch * nodes,)](
            gradient, opt.history, opt.log, rms, self.layout, features, nodes, nv, rms.shape[1], num_warps=1
        )
        hidden = trunk(opt.weights, features, self.neighbors)
        direction = _decode(opt.weights.direction_head, hidden).view(batch, -1).index_select(1, opt.slots).tanh()
        pooled = hidden.new_empty((batch * trees, 192))
        _pool[(batch * trees,)](hidden, self.starts, pooled, nodes, trees, num_warps=1)
        logs = _decode(opt.weights.scale_head, pooled).view(batch, -1).index_select(1, opt._selection)
        return direction.float(), logs.float()
