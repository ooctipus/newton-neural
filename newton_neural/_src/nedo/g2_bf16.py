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
    x += tl.load(Y + idx, mask, 0.0).to(tl.float32)
    centered = tl.where(mask, x - tl.sum(x, 0) / 192.0, 0.0)
    inv = tl.rsqrt(tl.sum(centered * centered, 0) / 192.0 + EPS)
    w = tl.load(W + j, mask, 0.0).to(tl.float32)
    b = tl.load(B + j, mask, 0.0).to(tl.float32)
    if H is not None:
        tl.store(H + idx, x, mask)
    tl.store(Z + idx, centered * inv * w + b, mask)


@triton.jit
def _norm_mean(X, Adj, W, B, Z, EPS: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 256)
    mask = j < 192
    w = tl.load(W + j, mask, 0.0).to(tl.float32)
    b = tl.load(B + j, mask, 0.0).to(tl.float32)
    total = tl.full((256,), 0.0, tl.float32)
    count = 0
    for i in tl.static_range(K):
        src = tl.load(Adj + (row % N) * K + i)
        if src >= 0:
            x = tl.load(X + ((row // N) * N + src) * 192 + j, mask, 0.0).to(tl.float32)
            centered = tl.where(mask, x - tl.sum(x, 0) / 192.0, 0.0)
            inv = tl.rsqrt(tl.sum(centered * centered, 0) / 192.0 + EPS)
            total += (centered * inv * w + b).to(tl.bfloat16).to(tl.float32)
            count += 1
    tl.store(Z + row * 192 + j, total / count, mask)


@triton.jit
def _linear192(x0, x1, x2, w):
    v = tl.dot(x0, tl.trans(tl.load(w)))
    v = tl.dot(x1, tl.trans(tl.load(w + 64)), v)
    return tl.dot(x2, tl.trans(tl.load(w + 128)), v)


@triton.jit
def _mlp(X, A, B, C, D, Y, ROWS, M: tl.constexpr, H: tl.constexpr):
    r = tl.program_id(0) * M + tl.arange(0, M)
    k = tl.arange(0, 64)
    x = X + r[:, None] * 192 + k[None, :]
    x0 = tl.load(x, r[:, None] < ROWS, 0.0)
    x1 = tl.load(x + 64, r[:, None] < ROWS, 0.0)
    x2 = tl.load(x + 128, r[:, None] < ROWS, 0.0)
    y0 = tl.full((M, 64), 0.0, tl.float32)
    y1 = tl.full((M, 64), 0.0, tl.float32)
    y2 = tl.full((M, 64), 0.0, tl.float32)
    # Stream the expansion through the down projection without storing a 768-wide activation.
    for i in range(768 // H):
        h = i * H + tl.arange(0, H)
        a = A + h[:, None] * 192 + k[None, :]
        c = C + h[:, None] * 192 + k[None, :]
        v = _linear192(x0, x1, x2, a)
        v = v + tl.load(B + h)[None, :]
        z = (v * 0.5 * (1.0 + tl.erf(v * 0.70710678))).to(tl.bfloat16)
        y0 = tl.dot(z, tl.load(c), y0)
        y1 = tl.dot(z, tl.load(c + 64), y1)
        y2 = tl.dot(z, tl.load(c + 128), y2)
    y = Y + r[:, None] * 192 + k[None, :]
    tl.store(y, y0 + tl.load(D + k)[None, :], r[:, None] < ROWS)
    tl.store(y + 64, y1 + tl.load(D + k + 64)[None, :], r[:, None] < ROWS)
    tl.store(y + 128, y2 + tl.load(D + k + 128)[None, :], r[:, None] < ROWS)


@triton.jit
def _encode(X, W, B, Y, ROWS, M: tl.constexpr, N: tl.constexpr):
    r = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, 64)
    x = tl.load(X + r[:, None] * 64 + k[None, :], r[:, None] < ROWS, 0.0)
    w = tl.load(W + c[:, None] * 64 + k[None, :])
    z = (tl.dot(x, tl.trans(w)) + tl.load(B + c)[None, :]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + r[:, None] * 192 + c[None, :], z * tl.sigmoid(z), r[:, None] < ROWS)


def trunk(net, features, layout):
    """Gather one world's fixed joint graph per replica and fuse both residual normalizations."""
    encoded = features.new_empty((len(features), 192))
    _encode[(triton.cdiv(len(features), 128), 3)](
        features, layout.encoder, net.input_encoder[0].bias, encoded, len(features), 128, 64, num_warps=4
    )
    x = net.input_encoder[2](encoded)
    neighbors = layout.neighbors
    block = net.blocks[0]
    scratch = torch.empty_like(x)
    h, z = torch.empty_like(x), torch.empty_like(x)
    norm = block.norm1
    _norm_mean[(len(x),)](x, neighbors, norm.weight, norm.bias, scratch, norm.eps, *neighbors.shape, num_warps=1)
    norm = block.norm2
    _residual_norm[(len(x),)](x, block.projection(scratch), norm.weight, norm.bias, h, z, norm.eps, num_warps=1)
    fc = block.mlp[0]
    _mlp[(triton.cdiv(len(x), 64),)](
        z, fc.weight, fc.bias, layout.down, block.mlp[2].bias, scratch, len(x), 64, 32, num_warps=4, num_stages=3
    )
    norm = net.output_norm
    _residual_norm[(len(x),)](h, scratch, norm.weight, norm.bias, None, z, norm.eps, num_warps=1)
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
    tl.store(Out + row * 64 + j, tl.where(j < 50, value, 0.0))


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
def _decode_tile(X, W, B, V, D, Y, ROWS, O: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    r = tl.program_id(0) * M + tl.arange(0, M)
    k = tl.arange(0, 64)
    o = tl.arange(0, 16)
    x = X + r[:, None] * 192 + k[None, :]
    x0 = tl.load(x, r[:, None] < ROWS, 0.0)
    x1 = tl.load(x + 64, r[:, None] < ROWS, 0.0)
    x2 = tl.load(x + 128, r[:, None] < ROWS, 0.0)
    acc = tl.full((M, 16), 0.0, tl.float32)
    for i in range(192 // N):
        c = i * N + tl.arange(0, N)
        w = W + c[:, None] * 192 + k[None, :]
        z = _linear192(x0, x1, x2, w)
        z = (z + tl.load(B + c)[None, :]).to(tl.bfloat16).to(tl.float32)
        a = (z * tl.sigmoid(z)).to(tl.bfloat16)
        v = tl.load(V + o[:, None] * 192 + c[None, :], o[:, None] < O, 0.0)
        acc = tl.dot(a, tl.trans(v), acc)
    tl.store(
        Y + r[:, None] * O + o[None, :],
        acc + tl.load(D + o, o < O, 0.0)[None, :],
        (o[None, :] < O) & (r[:, None] < ROWS),
    )


def _decode(head, features):
    first, last = head[0], head[2]
    rows, width = len(features), last.out_features
    out = features.new_empty((rows, width))
    tile, stages = (32, 3) if width == 6 else (64, 2)
    _decode_tile[(triton.cdiv(rows, 128),)](
        features,
        first.weight,
        first.bias,
        last.weight,
        last.bias,
        out,
        rows,
        width,
        128,
        tile,
        num_warps=4,
        num_stages=stages,
    )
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
        self.encoder = torch.nn.functional.pad(optimizer.weights.input_encoder[0].weight, (0, 14))
        self.down = optimizer.weights.blocks[0].mlp[2].weight.T.contiguous()

    def __call__(self, opt, gradient):
        batch, nv = gradient.shape
        nodes = opt.nodes
        trees = len(opt.embodiments)
        rms = torch.empty_like(opt.log)
        features = gradient.new_empty((batch * nodes, 64), dtype=torch.bfloat16)
        _rms[(rms.numel(),)](gradient, self.indices, rms, nv, *self.indices.shape, num_warps=1)
        _pack[(batch * nodes,)](
            gradient, opt.history, opt.log, rms, self.layout, features, nodes, nv, rms.shape[1], num_warps=1
        )
        hidden = trunk(opt.weights, features, self)
        direction = _decode(opt.weights.direction_head, hidden).view(batch, -1).index_select(1, opt.slots).tanh()
        pooled = hidden.new_empty((batch * trees, 192))
        _pool[(batch * trees,)](hidden, self.starts, pooled, nodes, trees, num_warps=1)
        logs = _decode(opt.weights.scale_head, pooled).view(batch, -1).index_select(1, opt._selection)
        return direction.float(), logs.float()
