# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MJWarp binding for NeDO. Replace the direction of the acceleration solve and keep coupled native rows."""

import contextlib
import hashlib
from itertools import groupby
from pathlib import Path

import newton
import torch
import warp as wp
from newton.solvers import SolverMuJoCo

from ..core.graph import GraphedWork
from ..nedo.joint import SharedJointOptimizer
from ..nedo.reduced import NeDOReduced

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _direct_gradient(
    ma: wp.array2d[float],
    smooth: wp.array2d[float],
    constraint: wp.array2d[float],
    gradient: wp.array2d[float],
):
    world, dof = wp.tid()
    gradient[world, dof] = ma[world, dof] - smooth[world, dof] - constraint[world, dof]


@wp.kernel
def _objective_value_gradient(
    sparse: bool,
    ne: wp.array[int],
    nf: wp.array[int],
    nefc: wp.array[int],
    rownnz: wp.array2d[int],
    rowadr: wp.array2d[int],
    colind: wp.array3d[int],
    jac: wp.array3d[float],
    diagonal: wp.array2d[float],
    aref: wp.array2d[float],
    friction: wp.array2d[float],
    mass_rowadr: wp.array[int],
    mass_col: wp.array[int],
    mass_adr: wp.array[int],
    mass: wp.array2d[float],
    acceleration: wp.array2d[float],
    ma: wp.array2d[float],
    smooth: wp.array2d[float],
    constraint: wp.array2d[float],
    gradient: wp.array2d[float],
    cost: wp.array[wp.float64],
):
    world, lane = wp.tid()
    energy = wp.float64(0.0)
    for dof in range(lane, acceleration.shape[1], wp.block_dim()):
        gradient[world, dof] = ma[world, dof] - smooth[world, dof] - constraint[world, dof]
        product = wp.float64(0.0)
        for k in range(mass_rowadr[dof], mass_rowadr[dof + 1]):
            product += wp.float64(mass[world, mass_adr[k]]) * wp.float64(acceleration[world, mass_col[k]])
        a = wp.float64(acceleration[world, dof])
        energy += wp.float64(0.5) * a * product - a * wp.float64(smooth[world, dof])
    for row in range(lane, wp.min(nefc[world], diagonal.shape[1]), wp.block_dim()):
        r = -wp.float64(aref[world, row])
        if sparse:
            for k in range(rowadr[world, row], rowadr[world, row] + rownnz[world, row]):
                r += wp.float64(jac[world, 0, k]) * wp.float64(acceleration[world, colind[world, 0, k]])
        else:
            for dof in range(acceleration.shape[1]):
                r += wp.float64(jac[world, row, dof]) * wp.float64(acceleration[world, dof])
        weight = wp.float64(diagonal[world, row])
        value = wp.float64(0.5) * weight * r * r
        if row >= ne[world] and row < ne[world] + nf[world]:
            f = wp.float64(friction[world, row])
            if wp.abs(weight * r) > f:
                value = f * (wp.abs(r) - wp.float64(0.5) * f / weight)
        elif row >= ne[world] + nf[world] and r >= wp.float64(0.0):
            value = wp.float64(0.0)
        energy += value
    total = wp.tile_reduce(wp.add, wp.tile(energy, preserve_type=True))[0]
    if lane == 0:
        cost[world] = total


class SolverNeDOReduced(SolverMuJoCo):
    """Solve the MJWarp acceleration objective with one reduced optimizer per moving tree.

    Pass an explicit trained optimizer. Fresh direction heads give zero displacement.
    Uses CUDA, implicitfast and pyramidal rows. All trees share the physical warm start, constraint evaluation
    and one native line search per world. The solver uses private MJWarp interfaces. The caller can capture the
    step after warm-up. No numerical fallback runs during deployment.

    Args:
        model: Rigid Newton model with identical joint layouts across worlds.
        optimizer: Ordered per-tree optimizers or "alphanist_g2" for direct shared-joint updates.
        precision: "fp32" or "bf16" for the bundled G2 network on CUDA with Triton.
        neural_iterations: Fixed number of learned directions per substep.
        use_cuda_graph: Cache the learned iterations after warm-up. External capture also works when disabled.
        **kwargs: Options for Newton's SolverMuJoCo.
    """

    def __init__(
        self,
        model: newton.Model,
        *,
        optimizer: NeDOReduced | str,
        neural_iterations: int = 10,
        precision: str = "fp32",
        use_cuda_graph: bool = True,
        **kwargs,
    ) -> None:
        from mujoco_warp._src import forward, smooth, solver, types

        if not isinstance(optimizer, NeDOReduced) and optimizer != "alphanist_g2":
            raise TypeError("Pass NeDOReduced with one NeuralReducedOptimizer per tree")
        if precision != "fp32" and (precision != "bf16" or optimizer != "alphanist_g2"):
            raise ValueError("Only the bundled alphanist_g2 optimizer supports bf16 alongside fp32")
        if model.particle_count or not model.device.is_cuda:
            raise ValueError("SolverNeDOReduced requires rigid bodies on CUDA")
        if neural_iterations < 1:
            raise ValueError("neural_iterations must be positive")
        kwargs.setdefault("integrator", "implicitfast")
        kwargs.setdefault("cone", "pyramidal")
        kwargs.setdefault("solver", "newton")
        kwargs.setdefault("use_mujoco_contacts", False)
        super().__init__(model, **kwargs)
        m, d = self.mjw_model, self.mjw_data
        if self.use_mujoco_cpu or self._use_speculative_contacts:
            raise ValueError("Reduced NeDO requires ordinary MJWarp contacts")
        if (
            m.opt.integrator != types.IntegratorType.IMPLICITFAST
            or m.opt.cone != types.ConeType.PYRAMIDAL
            or m.opt.solver != types.SolverType.NEWTON
        ):
            raise ValueError("Reduced NeDO requires implicitfast, pyramidal friction and Newton rows")
        if m.opt.enableflags or m.opt.noslip_iterations or m.nsensor or m.callback.control:
            raise ValueError("Enabled optional flags, sensors, callbacks and noslip are unsupported")
        self.neural_iterations = neural_iterations
        self.use_cuda_graph = use_cuda_graph
        self._work = GraphedWork(self._solve, self.device, use_cuda_graph=use_cuda_graph)
        if optimizer == "alphanist_g2":
            # Group joints after MuJoCo compilation so welded bodies and shared fixtures follow native order.
            mj = self.mj_model
            roots = mj.body_rootid[mj.jnt_bodyid]
            kinds = ("free", "ball", "slide", "hinge")
            trees = [
                tuple(kinds[mj.jnt_type[j]] for j in indices)
                for _, indices in groupby(range(mj.njnt), roots.__getitem__)
            ]
            checkpoint = Path(__file__).parents[1] / "nedo/weights/alphanist_g2_500k.pt"
            if (
                hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                != "5ecbf139c4a7e0e70d237a9b655db65f79c9b65d9dbcc5aac9706f9a71981510"
            ):
                raise ValueError("Invalid AlphaNIST G2 checkpoint")
            optimizer = SharedJointOptimizer(
                trees,
                checkpoint,
                scale_by="embodiment",
                absolute_scale=True,
                previous_scale=True,
                bf16=precision == "bf16",
            )
        self.optimizer = optimizer
        self._native = solver
        self._forward = forward
        self._smooth = smooth
        self._gradient = wp.empty_like(d.qacc)
        self._cost = wp.empty(d.nworld, dtype=wp.float64, device=self.device)
        self.last_residual = wp.to_torch(self._gradient)
        self.last_cost = wp.to_torch(self._cost)
        self._acceleration = wp.to_torch(d.qacc)
        self.rejections = self._acceleration.new_zeros(d.nworld, dtype=torch.long)
        warm = not (m.opt.disableflags & types.DisableBit.WARMSTART)
        with wp.ScopedDevice(self.device), self._torch_on_warp_stream():
            if hasattr(solver, "create_solver_context"):
                self._context = solver.create_solver_context(m, d)
                self._init_dof = solver._solve_init_dof(warm, m.is_sparse, not smooth.skip_qacc_smooth(m, d))
            else:
                # The branch's locked MJWarp 3.17 always computes the smooth acceleration.
                self._context = solver._create_solver_context(m, d)
                self._init_dof = solver._solve_init_dof(warm, m.is_sparse)
            optimizer.bind(self)

    @contextlib.contextmanager
    def _torch_on_warp_stream(self):
        warp_stream = wp.get_stream(self.device)
        caller = torch.cuda.current_stream(wp.device_to_torch(self.device))
        stream = wp.stream_to_torch(warp_stream)
        fence = not warp_stream.is_capturing and caller.cuda_stream != warp_stream.cuda_stream
        if fence:
            stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            if fence:
                caller.wait_stream(stream)

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        with torch.no_grad(), self._torch_on_warp_stream():
            super().step(state_in, state_out, control, contacts, dt, observables=observables)

    def reset(self, state, world_mask=None, flags=None):
        with torch.no_grad(), self._torch_on_warp_stream():
            super().reset(state, world_mask, flags)
            self.optimizer.reset(world_mask)

    def _mujoco_warp_step(self):
        m, d = self.mjw_model, self.mjw_data
        self._forward.fwd_position(m, d, factorize=False)
        self._forward.fwd_velocity(m, d)
        self._forward.fwd_actuation(m, d)
        self._forward.fwd_acceleration(m, d, factorize=True)
        self._work.run()
        if m.opt.run_rne_postconstraint:
            self._smooth.rne_postconstraint(m, d)
        self._forward.implicit(m, d)

    def _refresh_constraints(self):
        """Refresh Ma and the native constraint forces at the current acceleration."""
        m, d, ctx = self.mjw_model, self.mjw_data, self._context
        # Reuse the skip mask on MJWarp 4. The older runtime only exposes the combined initializer.
        if hasattr(self._native, "_mul_jac_vec"):
            self._native._mul_jac_vec(m, d, ctx, d.qacc, ctx.Jaref, ctx.done, subtract_aref=True)
            self._native._mul_m_compact_aware(m, d, ctx, d.efc.Ma, d.qacc, ctx.done)
            self._native._update_constraint(m, d, ctx)
        else:
            self._native.init_context(m, d, ctx, grad=False)

    def _objective(self):
        self._refresh_constraints()
        m, d = self.mjw_model, self.mjw_data
        wp.launch(
            _objective_value_gradient,
            dim=(d.nworld, 128),
            block_dim=128,
            inputs=[
                m.is_sparse,
                d.ne,
                d.nf,
                d.nefc,
                d.efc.J_rownnz,
                d.efc.J_rowadr,
                d.efc.J_colind,
                d.efc.J,
                d.efc.D,
                d.efc.aref,
                d.efc.frictionloss,
                m.M_mulm_rowadr,
                m.M_mulm_col,
                m.M_mulm_madr,
                d.M,
                d.qacc,
                d.efc.Ma,
                d.qfrc_smooth,
                d.qfrc_constraint,
                self._gradient,
                self._cost,
            ],
            device=self.device,
        )
        return self.last_residual, self.last_cost

    def _start(self, optimizer):
        d = self.mjw_data
        wp.launch(
            self._init_dof,
            dim=self._acceleration.shape,
            inputs=[d.nefc, d.qacc_warmstart, d.qacc_smooth],
            outputs=[d.qacc, d.qfrc_constraint],
            device=self.device,
        )
        if hasattr(self._native, "launch_inertia_scale"):
            self._context.done.zero_()
            self._native.launch_inertia_scale(self.mjw_model, d.M, self._context.inertia_scale, d)
        optimizer.initialize(wp.to_torch(d.qpos))

    def _search(self, p):
        ctx = self._context
        # A learned direction may change even if the native active set did not.
        ctx.search_unchanged.zero_()
        wp.to_torch(ctx.search).copy_(p)
        wp.to_torch(ctx.search_dot).copy_(p.square().sum(-1))
        wp.to_torch(ctx.done).copy_(~p.any(dim=1))
        ctx.alpha.zero_()
        self._native._linesearch(self.mjw_model, self.mjw_data, ctx)
        ctx.done.zero_()
        return wp.to_torch(ctx.alpha)

    def _solve(self):
        optimizer = self.optimizer
        if not isinstance(optimizer, SharedJointOptimizer):
            self._iterate(optimizer, self.rejections)
            return
        self._start(optimizer)
        dt2 = wp.to_torch(self.mjw_model.opt.timestep).reshape(-1, 1).square()
        a = self._acceleration
        d = self.mjw_data
        for _ in range(self.neural_iterations):
            self._refresh_constraints()
            wp.launch(
                _direct_gradient,
                dim=a.shape,
                inputs=[d.efc.Ma, d.qfrc_smooth, d.qfrc_constraint],
                outputs=[self._gradient],
                device=self.device,
            )
            before = a.clone()
            direction, logs = optimizer(self.last_residual)
            scale = logs.exp().index_select(1, optimizer.scale_groups)
            a.add_(direction * scale / dt2)
            optimizer.commit_direct((a - before) * dt2 / scale, logs)
        self._refresh_constraints()
        self.mjw_data.solver_niter.fill_(self.neural_iterations)

    def _iterate(self, optimizer, rejections, *, trainer=None, observer=None):
        self._start(optimizer)
        dt2 = wp.to_torch(self.mjw_model.opt.timestep).reshape(-1, 1).square()
        a = self._acceleration
        g, cost = self._objective()
        if observer:
            observer(optimizer, 0, g, cost)
        for iteration in range(1, self.neural_iterations + 1):
            before = a.clone()
            previous = g.clone()
            old_cost = cost.clone()
            training = trainer is not None and not trainer.complete
            if training:
                direction, logs = trainer.propose(self, previous, dt2)
                a.copy_(before)
                self._objective()
            else:
                direction, logs = optimizer(previous)
            scale = logs.exp().index_select(1, optimizer.scale_groups)
            p = direction * scale / dt2
            bad = ~torch.isfinite(p.square().sum(-1)) | (scale <= 0).any(-1)
            alpha = self._search(p.masked_fill(bad[:, None], 0.0))
            g, cost = self._objective()
            reject = bad | (cost > old_cost) | ~torch.isfinite(cost) | ~torch.isfinite(alpha)
            a.copy_(torch.where(reject[:, None], before, a))
            rejections.add_(reject)
            optimizer.commit((a - before) * dt2 / scale, logs, reject)
            # Restore reactions and row states after rollback, before integration or another proposal.
            g, cost = self._objective()
            if training:
                trainer.accepted(a, before, cost, old_cost, g)
            if observer:
                observer(optimizer, iteration, g, cost)
        self.mjw_data.solver_niter.fill_(self.neural_iterations)
