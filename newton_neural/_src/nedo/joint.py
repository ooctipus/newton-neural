# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Apply one shared rigid-style network to reduced joint nodes in the native MJWarp solve."""

import math

import torch
import warp as wp
from torch import nn

from newton_neural._src.nedo.network import NeDONetwork

from .reduced import NeDOReduced, NeuralReducedOptimizer

_SLOTS = {"free": (0, 1, 2, 3, 4, 5), "ball": (3, 4, 5), "hinge": (3,), "slide": (0,)}


A8_BUDGETS = (1, 1, 2, 2, 4, 5, 5, 5, 10, 10, 20, 30)


class DirectOptimizer(NeDOReduced):
    """Keep accepted steps and synchronized budgets for either batched architecture."""

    def bind(self, solver):
        super().bind(solver)
        self.history = self.log.new_zeros(len(self.log), solver.mj_model.nv, 3, 2)
        for e in self.embodiments:
            e.history = self.history[:, e._vstart : e._vstart + e.nv]

    def initialize(self, qpos):
        super().initialize(qpos)
        if self.budgets is not None:
            self.budget_counts.scatter_add_(0, self.budgets, torch.ones_like(self.budgets))

    def sample_budgets(self, seed):
        """Draw one A8 budget per training world and renew it only on a world reset."""
        self.generator = torch.Generator(device=self.log.device).manual_seed(seed)
        self.choices = torch.tensor(A8_BUDGETS, device=self.log.device)
        self.budgets = torch.empty(len(self.log), device=self.log.device, dtype=torch.long)
        self.budget_counts = torch.zeros(31, device=self.log.device, dtype=torch.long)
        self.reset()

    def reset(self, world_mask=None):
        super().reset(world_mask)
        if self.budgets is not None:
            idx = torch.randint(len(self.choices), self.budgets.shape, generator=self.generator, device=self.log.device)
            draws = self.choices[idx]
            if world_mask is None or not len(world_mask):
                self.budgets.copy_(draws)
            else:
                mask = world_mask if torch.is_tensor(world_mask) else wp.to_torch(world_mask)
                self.budgets.copy_(torch.where(mask[: len(draws)].bool(), draws, self.budgets))

    def commit_direct(self, applied, logs):
        h = self.history
        if self.active is not None:
            # Keep each world's last valid iterate while other worlds finish their budgets.
            self.log.copy_(torch.where(self.active[:, None], logs, self.log))
            pair = torch.stack((self.previous, applied), dim=-1).unsqueeze(2)
            shifted = torch.cat((pair, h[:, :, :2]), dim=2)
            h.copy_(torch.where(self.active[:, None, None, None], shifted, h))
            return
        self.log.copy_(logs)
        h[:, :, 2].copy_(h[:, :, 1])
        h[:, :, 1].copy_(h[:, :, 0])
        h[:, :, 0, 0].copy_(self.previous)
        h[:, :, 0, 1].copy_(applied)


class SharedJointOptimizer(DirectOptimizer):
    """Keep state per tree and share all trainable parameters across joints and worlds."""

    def __init__(
        self,
        trees,
        checkpoint=None,
        *,
        width=192,
        scale_by="world",
        absolute_scale=False,
        previous_scale=False,
        log_rms=False,
        bf16=False,
    ):
        if scale_by == "world" and (absolute_scale or previous_scale or log_rms):
            raise ValueError("The world baseline uses relative scales without optional inputs")
        if previous_scale and log_rms:
            raise ValueError("Choose one pair of articulation features")
        self.absolute_scale = absolute_scale
        self.previous_scale = previous_scale
        self.log_rms = log_rms
        inputs = 50 if previous_scale or log_rms else 48
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(394327)
            owners = [NeuralReducedOptimizer(tree, width=width) for tree in trees]
            super().__init__(owners, scale_by=scale_by, history_at_step_start="carry")
            del self.scales
            self.weights = NeDONetwork(
                48,
                width,
                6,
                2,
                history_window=3,
                initial_rotational_scale=1e-4,
                scale_carry_ratio=1e8,
                scale_response="log_reciprocal",
            )
            for head in (self.weights.direction_head, self.weights.scale_head):
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
            if absolute_scale:
                nn.init.constant_(self.weights.scale_head[-1].bias, math.log(1e-4))
            if inputs > 48:
                # Match the baseline trunk at initialization, including the RNG stream.
                encoder = self.weights.input_encoder[0]
                encoder.weight = nn.Parameter(nn.functional.pad(encoder.weight.detach(), (0, inputs - 48)))
                encoder.in_features = self.weights.input_size = inputs
        self.bf16 = bf16
        self.frozen = None
        self.budgets = None
        self.active = None
        self.weights.root_weights = "shared"
        self.weights.metadata = {
            "version": 7,
            "embodied": "joint",
            "layout": (inputs, width, 4 * width, width, 6),
            "step_rule": "direct",
            "step_history": "carry",
            "scale_carry_ratio": 1e8,
            "log_rms": False,
            "normalization": "articulation",
            "scale_prediction": "relative",
            "weight_sharing": "all_joints",
            "graph_depth": 1,
        }
        if scale_by == "embodiment":
            self.weights.metadata.update(
                version=8,
                scale_prediction="absolute" if absolute_scale else "relative",
                scale_carry_ratio=None if absolute_scale and not previous_scale else 1e8,
                previous_scale=previous_scale,
                log_rms=log_rms,
            )
        if checkpoint:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            expected = {**self.weights.metadata, "root_weights": "shared", "scope": scale_by}
            if any(saved.get(k) != v for k, v in expected.items()):
                raise ValueError("Incompatible shared joint checkpoint")
            self.weights.load_state_dict(saved["network"], strict=True)

    def bind(self, solver):
        super().bind(solver)
        mj = solver.mj_model
        device = self.log.device
        batch = len(self.log)
        joints = [kind for e in self.embodiments for kind in e.joints]
        self.nodes = len(joints)
        # Native DOF order defines both the input scatter and the output gather.
        slots = [6 * j + slot for j, kind in enumerate(joints) for slot in _SLOTS[kind]]
        self.slots = torch.tensor(slots, device=device)
        self.padded = self.log.new_zeros(batch, 6 * self.nodes, 7)
        self.features = self.log.new_zeros(batch, self.nodes, self.weights.input_size)
        mask = self.log.new_zeros(6 * self.nodes)
        mask.index_fill_(0, self.slots, 1.0)
        self.features[:, :, 42:48].copy_(mask.reshape(self.nodes, 6))

        # RMS sees only real DOFs, grouped by tree and physical unit. A tree can lack a unit.
        keys = [2 * i + u for i, e in enumerate(self.embodiments) for u in e.units]
        groups = torch.tensor(keys, device=device)
        self.groups = groups.expand(batch, -1)
        self.counts = groups.bincount(minlength=2 * len(self.embodiments)).clamp_min(1).to(self.log.dtype)

        if self.scale_by == "embodiment":
            # Average the latent vectors inside each tree, using one shared decoder.
            ids = [i for i, e in enumerate(self.embodiments) for _ in e.joints]
            self.tree_ids = torch.tensor(ids, device=device)
            pool = self.log.new_zeros(len(self.embodiments), self.nodes)
            pool[self.tree_ids, torch.arange(self.nodes, device=device)] = 1
            self.pool = pool / pool.sum(1, keepdim=True)
            self.active_units = groups.bincount(minlength=len(self.counts)) > 0

        # The parent DOF of a joint's first DOF skips welded bodies and stays in the same tree.
        edges = [(j, j) for j in range(self.nodes)]
        for j, first in enumerate(mj.jnt_dofadr):
            parent = int(mj.dof_parentid[first])
            if parent >= 0:
                other = int(mj.dof_jntid[parent])
                edges.extend(((j, other), (other, j)))
        if self.bf16:
            from .g2_bf16 import trunk  # noqa: PLC0415 - Triton is optional for FP32 inference.

            neighbors = [[] for _ in joints]
            for src, dst in edges:
                neighbors[dst].append(src)
            degree = max(map(len, neighbors))
            self.neighbors = torch.tensor(
                [row + [-1] * (degree - len(row)) for row in neighbors], device=device, dtype=torch.int32
            )
            self.weights.bfloat16()
            self.pool = self.pool.bfloat16()
            self.bf16_trunk = trunk
            return
        edges = torch.tensor(sorted(edges, key=lambda e: e[1]), device=device)
        offsets = self.nodes * torch.arange(batch, device=device)
        self.source, self.target = (edges[None] + offsets[:, None, None]).flatten(0, 1).T.contiguous()
        self.inv_degree = self.target.bincount(minlength=batch * self.nodes).float().reciprocal()[:, None]

    def sample_budgets(self, seed):
        self.frozen = torch.zeros(len(self.log), dtype=torch.bool, device=self.log.device)
        super().sample_budgets(seed)

    def reset(self, world_mask=None):
        super().reset(world_mask)
        if self.frozen is not None:
            if world_mask is None or not len(world_mask):
                self.frozen.zero_()
            else:
                mask = world_mask if torch.is_tensor(world_mask) else wp.to_torch(world_mask)
                self.frozen.masked_fill_(mask[: len(self.log)].bool(), False)

    def freeze_invalid(self, invalid):
        # Keep the original iteration budget until the native rollout resets this world.
        self.frozen.logical_or_(invalid)
        self.active.logical_and_(~invalid)
        self.history.masked_fill_(invalid[:, None, None, None], 0.0)
        self.log.masked_fill_(invalid[:, None], math.log(1e-4))

    def forward(self, gradient):
        self.previous = gradient
        batch = len(gradient)
        tiny = torch.finfo(gradient.dtype).tiny
        zeros = gradient.new_zeros(batch, len(self.counts))
        peaks = zeros.scatter_reduce(1, self.groups, gradient.abs(), "amax").clamp_min(tiny)
        scaled = gradient / peaks.gather(1, self.groups)
        rms = peaks * (zeros.scatter_add(1, self.groups, scaled.square()) / self.counts).sqrt()
        if self.previous_scale or self.log_rms:
            if self.previous_scale:
                # Restore empty slots for trees with only one active physical unit.
                decades = (self.log.detach() - math.log(1e-4)) / math.log(10)
                units = zeros.index_copy(1, self._selection, decades)
            else:
                units = torch.where(self.active_units, rms.log10(), 0.0)
            feedback = 10 * torch.tanh(units / 10)
            self.features[:, :, 48:].copy_(feedback.view(batch, -1, 2).index_select(1, self.tree_ids))
        rms = rms.gather(1, self.groups).clamp_min(tiny)
        pairs = torch.stack((self.history[..., 0] / rms.unsqueeze(-1), self.history[..., 1]), -1)
        values = torch.cat(((gradient / rms).unsqueeze(-1), pairs.flatten(2)), 2)
        self.padded.index_copy_(1, self.slots, 10 * torch.tanh(values / 10))
        self.features[:, :, :42].view(batch, self.nodes, 7, 6).copy_(
            self.padded.view(batch, self.nodes, 6, 7).transpose(2, 3)
        )
        net = self.weights
        features = self.features.flatten(0, 1)
        if self.bf16:
            hidden = self.bf16_trunk(net, features, self.neighbors)
        else:
            hidden = net.trunk(features, self.source, self.target, self.inv_degree)
        direction = net.direction_head(hidden).view(batch, -1).index_select(1, self.slots).tanh()
        nodes = hidden.view(batch, self.nodes, -1)
        if self.scale_by == "embodiment":
            pooled = torch.bmm(self.pool.expand(batch, -1, -1), nodes)
            raw = net.scale_head(pooled).flatten(1).index_select(1, self._selection)
        else:
            raw = net.scale_head(nodes.mean(1)).index_select(1, self._selection)
        if self.absolute_scale:
            return direction.float(), raw.float()
        # Preserve the unit derivative at zero for the initially zero scale decoder.
        response = torch.log1p(torch.log1p(torch.where(raw >= 0, raw, -raw)))
        return direction, self.log + torch.where(raw >= 0, response, -response)
