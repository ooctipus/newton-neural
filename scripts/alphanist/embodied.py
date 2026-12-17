# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Train fixed AlphaNIST optimizers in one batch and take direct steps on the native MJWarp objective."""

import math

import torch
import warp as wp
from pilot import PilotSolver
from torch import nn
from torch.nn import functional as F

from newton_neural._src.nedo.joint import DirectOptimizer
from newton_neural.nedo import NeuralReducedOptimizer

OWNERS = ("table", "board", "franka", "fixture", "held")
DEFAULT_LATENT_SIZE = 96


def inertia_features(mass, com, principal, quaternion):
    """Express inertia about the COM in body axes. MuJoCo stores the inertial rotation in wxyz order."""
    w, x, y, z = quaternion.unbind(-1)
    rotation = torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).unflatten(-1, (3, 3))
    tensor = (rotation * principal.unsqueeze(-2)) @ rotation.mT
    entries = torch.stack([tensor[..., i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], -1)
    # Use fixed SI references. Preserve the sign and relative magnitude across assets.
    return torch.asinh(torch.cat((mass.unsqueeze(-1) / 0.1, com / 0.01, entries / 1e-5), -1))


class OwnerLinear(nn.Module):
    """Keep the leading matrix index independent across owners, including during optimization."""

    def __init__(self, inputs, outputs, *, zero=False):
        super().__init__()
        bound = 1 / math.sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(len(OWNERS), outputs, inputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(len(OWNERS), 1, outputs))
        if zero:
            nn.init.zeros_(self.weight)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight.mT)


class OwnerNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(len(OWNERS), 1, width))
        self.bias = nn.Parameter(torch.zeros_like(self.gain))

    def forward(self, x):
        return F.layer_norm(x, (self.gain.shape[-1],)) * self.gain + self.bias


class DenseOwners(nn.Module):
    """Row e of every parameter belongs to owner e. Only worlds share the same parameters."""

    root_weights = "separate"

    def __init__(self, mode, width, *, carry=False, log_rms=False, absolute_scale=False):
        super().__init__()
        layout = (128 if carry else 64, width, 256, width, 16)
        self.metadata = {"version": 2, "owners": OWNERS, "layout": layout, "embodied": mode, "step_rule": "direct"}
        self.encoder = OwnerLinear(64, width)
        if carry:
            self.metadata.update(version=3, step_history="carry", scale_carry_ratio=1e8, log_rms=log_rms)
            # Preserve the old initial function and RNG stream. Start the optional columns at zero.
            self.encoder.weight = nn.Parameter(F.pad(self.encoder.weight.detach(), (0, 64)))
        self.norm = OwnerNorm(width)
        self.up = OwnerLinear(width, 256)
        self.down = OwnerLinear(256, width)
        self.output_norm = OwnerNorm(width)
        self.decoder = OwnerLinear(width, 16, zero=True)
        if absolute_scale:
            self.metadata.update(version=5, scale_prediction="absolute", scale_carry_ratio=None)
            # Learn the log scale in each owner's two decoder biases. No runtime scale factor.
            nn.init.constant_(self.decoder.bias[:, :, 9:11], math.log(1e-4))

    def forward(self, features):
        x = F.silu(self.encoder(features))
        x = x + self.down(F.gelu(self.up(self.norm(x))))
        return self.decoder(self.output_norm(x))


class FixedOwner(NeuralReducedOptimizer):
    """The batch executor handles forward and commit for these separate state slices."""

    def __init__(self, name, width):
        super().__init__(["hinge"] * 7 + ["slide"] * 2 if name == "franka" else ["free"], width=width)
        self.name = name


class EmbodiedOptimizer(DirectOptimizer):
    """Gather all tangent features into five rows, then scatter proposals in native DOF order."""

    def __init__(
        self,
        mode,
        checkpoint=None,
        *,
        latent_size=DEFAULT_LATENT_SIZE,
        history="clear",
        log_rms=False,
        absolute_scale=False,
        previous_scale=False,
    ):
        if history not in ("clear", "carry") or (
            (absolute_scale or log_rms or previous_scale) and (mode != "plain" or history != "carry")
        ):
            raise ValueError("Scale and RMS inputs require plain carry")
        if latent_size < 1:
            raise ValueError("Expected a positive latent size")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(394327)
            super().__init__([FixedOwner(name, latent_size) for name in OWNERS], history_at_step_start=history)
            del self.scales  # Both independent scales are channels of the batched decoder.
            self.weights = DenseOwners(
                mode, latent_size, carry=history == "carry", log_rms=log_rms, absolute_scale=absolute_scale
            )
        self.absolute_scale = absolute_scale
        self.previous_scale = previous_scale
        if previous_scale:
            self.weights.metadata.update(version=6 if absolute_scale else 4, previous_scale=True, scale_carry_ratio=1e8)
        self.log_rms = log_rms
        self.budgets = None
        self.active = None
        self.inertia = mode == "inertia"
        if checkpoint:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if any(saved.get(k) != v for k, v in self.weights.metadata.items()):
                raise ValueError(
                    "Incompatible owners, inertia, layout, history, log RMS, scale prediction or step rule"
                )
            self.weights.load_state_dict(saved["network"], strict=True)

    def bind(self, solver):
        super().bind(solver)
        device = self.log.device
        self.groups = self.scale_groups.expand(len(self.log), -1)
        self.counts = self.scale_groups.bincount(minlength=10).to(self.log.dtype)
        self.features = self.log.new_zeros(5, len(self.log), self.weights.metadata["layout"][0])
        self.sections = []
        self.free = []
        mj = solver.mj_model
        for i, e in enumerate(self.embodiments):
            section = slice(e._vstart, e._vstart + e.nv)
            self.sections.append(section)
            if e.nv == 6:
                self.free.append((i, int(mj.jnt_bodyid[mj.dof_jntid[e._vstart]])))
        if self.inertia:
            model = solver.mjw_model
            ids = torch.tensor([body for _, body in self.free], device=device)
            self.fields = []
            for name in ("body_mass", "body_ipos", "body_inertia", "body_iquat"):
                value = wp.to_torch(getattr(model, name))
                worlds = torch.arange(len(self.log), device=device) % value.shape[0]
                self.fields.append((value, worlds[:, None], ids))

    def initialize(self, qpos):
        if self.history_at_step_start == "carry":
            # Parent transports both angular channels of each free owner and bounds incoming log scales.
            super().initialize(qpos)
        else:
            self.log.fill_(math.log(1e-4))
            self.history.zero_()
        if self.inertia:
            physical = inertia_features(*(value[w, b] for value, w, b in self.fields))
            for j, (i, _) in enumerate(self.free):
                self.features[i, :, 42:52].copy_(physical[:, j])

    def forward(self, gradient):
        self.previous = gradient
        tiny = torch.finfo(gradient.dtype).tiny
        zeros = torch.zeros_like(self.log)
        peaks = zeros.scatter_reduce(1, self.groups, gradient.abs(), "amax").clamp_min(tiny)
        scaled = gradient / peaks.gather(1, self.groups)
        rms = peaks * (zeros.scatter_add(1, self.groups, scaled.square()) / self.counts).sqrt()
        if self.log_rms:
            # One force and one torque RMS per owner. The limit at zero is -10.
            magnitude = 10 * torch.tanh(rms.log10() / 10)
            self.features[:, :, 64:66].copy_(magnitude.view(len(gradient), 5, 2).transpose(0, 1))
        if self.previous_scale:
            # Read the incoming scales before this iteration predicts their multipliers.
            decades = (self.log.detach() - math.log(1e-4)) / math.log(10)
            feedback = 10 * torch.tanh(decades / 10)
            self.features[:, :, 66:68].copy_(feedback.view(len(gradient), 5, 2).transpose(0, 1))
        rms = rms.gather(1, self.groups).clamp_min(tiny)
        pairs = torch.stack((self.history[..., 0] / rms.unsqueeze(-1), self.history[..., 1]), -1)
        values = torch.cat(((gradient / rms).unsqueeze(-1), pairs.flatten(2)), 2)
        values = 10 * torch.tanh(values / 10)
        for i, section in enumerate(self.sections):
            self.features[i, :, : 7 * (section.stop - section.start)].copy_(values[:, section].flatten(1))
        output = self.weights(self.features)
        direction = torch.cat([o[:, : e.nv] for o, e in zip(output.unbind(), self.embodiments, strict=True)], 1)
        raw = output[:, :, 9:11].transpose(0, 1).flatten(1)
        if self.absolute_scale:
            # An optional input can see the previous log, but there is no additive recurrence.
            return direction.tanh(), raw
        response = torch.log1p(torch.log1p(torch.where(raw >= 0, raw, -raw)))
        return direction.tanh(), self.log + torch.where(raw >= 0, response, -response)


class DirectSolver(PilotSolver):
    """Use one coupled objective evaluation per learned update after initialization."""

    def _iterate(self, optimizer, rejections, *, trainer=None, observer=None):
        self._start(optimizer)
        dt2 = wp.to_torch(self.mjw_model.opt.timestep).reshape(-1, 1).square()
        a = self._acceleration
        g, cost = self._objective()
        limit = self.neural_iterations
        if optimizer.budgets is not None:
            # Eager training only. All workers must take the same number of collective steps.
            maximum = optimizer.budgets.max()
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(maximum, op=torch.distributed.ReduceOp.MAX)
            limit = min(int(maximum), trainer.target - len(trainer.metrics))
        for iteration in range(1, limit + 1):
            before, previous = a.clone(), g.clone()
            training = trainer is not None and not trainer.complete
            if optimizer.budgets is not None:
                optimizer.active = optimizer.budgets >= iteration
                if getattr(optimizer, "frozen", None) is not None:
                    optimizer.active.logical_and_(~optimizer.frozen)
            if training:
                old = cost.clone()
                # Trainer.propose has already advanced a and evaluated the new native gradient.
                proposal, logs = trainer.propose(self, previous, dt2)
                scale = logs.exp().index_select(1, optimizer.scale_groups)
                g, cost = self.last_residual, self.last_cost
                if proposal is None:
                    # No parameter or scheduler step. Keep valid worlds, restore frozen ones.
                    a.copy_(torch.where(optimizer.frozen[:, None], before, a))
                    g, cost = self._objective()
                else:
                    trainer.accepted(a, before, cost, old, g)
            else:
                direction, logs = optimizer(previous)
                scale = logs.exp().index_select(1, optimizer.scale_groups)
                a.add_(direction * scale / dt2)
                g, cost = self._objective()
            optimizer.commit_direct((a - before) * dt2 / scale, logs)
            if observer:
                observer(optimizer, iteration, g, cost)
        if optimizer.budgets is None:
            self.mjw_data.solver_niter.fill_(self.neural_iterations)
        else:
            wp.to_torch(self.mjw_data.solver_niter).view(-1).copy_(optimizer.budgets.clamp_max(limit))
