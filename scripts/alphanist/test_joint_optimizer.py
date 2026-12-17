# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check shared weights, topology, history and packing across distinct MuJoCo trees."""

import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
import warp as wp
from pilot import Trainer

from newton_neural._src.nedo.joint import SharedJointOptimizer


def build(trees, checkpoint=None, *, device="cpu", worlds=2, **options):
    import mujoco

    bodies = []
    for tree in trees:
        bodies.extend(f'<body><joint type="{kind}"/><geom type="sphere" size="0.05"/>' for kind in tree)
        bodies.append("</body>" * len(tree))
    mj = mujoco.MjModel.from_xml_string("<mujoco><worldbody>" + "".join(bodies) + "</worldbody></mujoco>")
    net = SharedJointOptimizer(trees, checkpoint, **options)
    net.bind(SimpleNamespace(device=wp.get_device(device), mj_model=mj, mjw_data=SimpleNamespace(nworld=worlds)))
    q = torch.tensor(mj.qpos0, dtype=torch.float32, device=device).repeat(worlds, 1)
    net.initialize(q)
    return net, q


class TestSharedJoint(unittest.TestCase):
    @torch.no_grad()
    def test_reject_invalid_training_step(self):
        distributed = int(os.getenv("WORLD_SIZE", "1")) > 1
        if distributed:
            dist.init_process_group("gloo")
            self.addCleanup(dist.destroy_process_group)
        net, _ = build([("hinge", "slide")])
        net.sample_budgets(43)
        net.active = torch.ones(2, dtype=torch.bool)
        net.history.fill_(1)
        trainer = Trainer(net.weights, 1)
        gradient = torch.ones(2, 2)
        cost = torch.ones(2, dtype=torch.float64)
        solver = SimpleNamespace(optimizer=net, _cost=wp.from_torch(cost), _acceleration=torch.zeros(2, 2))
        solver._objective = lambda: (gradient, cost)
        inject = not distributed or dist.get_rank() == 0
        if inject:
            gradient[1, 0] = torch.inf
        proposal, _ = trainer.propose(solver, torch.ones_like(gradient), torch.ones(1, 1))
        self.assertIsNone(proposal)
        self.assertEqual(net.frozen.tolist(), [False, inject])
        self.assertEqual(bool(net.history[1].any()), not inject)
        self.assertEqual(trainer.skipped, 1)
        self.assertEqual(len(trainer.metrics), 0)
        self.assertTrue(all(s.last_epoch == 0 for s in trainer.schedules))
        net.reset(torch.tensor([False, True]))
        self.assertFalse(net.frozen.any())
        net.active.fill_(True)
        gradient.fill_(1)
        proposal, _ = trainer.propose(solver, gradient.clone(), torch.ones(1, 1))
        self.assertIsNotNone(proposal)
        self.assertTrue(trainer.complete)
        self.assertTrue(all(s.last_epoch == 1 for s in trainer.schedules))

    def test_scatter_and_mask(self):
        net, _ = build([("free",), ("hinge", "hinge", "slide"), ("ball",)])
        self.assertEqual(net.counts.tolist(), [3, 3, 1, 2, 1, 3])
        self.assertEqual(net.slots.tolist(), [0, 1, 2, 3, 4, 5, 9, 15, 18, 27, 28, 29])
        self.assertEqual(net.log.shape, (2, 2))
        self.assertEqual(sum(p.numel() for p in net.parameters()), sum(p.numel() for p in net.weights.parameters()))
        g = torch.ones(2, 12)
        g[0, 6:9] = torch.tensor([3, 4, 20])
        g[1] = 0
        with torch.no_grad():
            net.weights.direction_head[-1].bias.copy_(torch.arange(6) * 0.1)
        direction, logs = net(g)
        expected = 10 * torch.tanh(torch.tensor([3, 4]) / math.sqrt(12.5) / 10)
        torch.testing.assert_close(net.features[0, 1:3, 3], expected)
        torch.testing.assert_close(net.features[0, 3, 0], 10 * torch.tensor(0.1).tanh())
        self.assertTrue((net.features[1, :, :42] == 0).all())
        self.assertEqual(net.features[1, :, 42:].flatten().nonzero().flatten().tolist(), net.slots.tolist())
        torch.testing.assert_close(direction[0], ((net.slots % 6) * 0.1).tanh())
        self.assertTrue((net.source // 5 == net.target // 5).all())
        self.assertEqual(set(net.source[net.target == 2].tolist()), {1, 2, 3})
        self.assertEqual(set(net.source[net.target == 0].tolist()), {0})
        (direction.sum() + logs.sum()).backward()
        torch.testing.assert_close(net.weights.scale_head[-1].bias.grad, torch.full((2,), 2.0))

    def test_history_and_transfer(self):
        net, q = build([("free", "hinge", "ball")])
        net.history[:, [3, 6, 7]] = 1
        q[0, 8:12] = torch.tensor([1, 0, 0, 1]) / math.sqrt(2)
        net.initialize(q)
        torch.testing.assert_close(net.history[0, 8], -torch.ones(3, 2))
        torch.testing.assert_close(net.history[0, [3, 6]], torch.ones(2, 3, 2))
        net.reset(torch.tensor([False, True]))
        self.assertEqual(net.history[1].count_nonzero(), 0)
        with TemporaryDirectory() as path:
            ckpt = Path(path) / "joint.pt"
            torch.save(
                {
                    **net.weights.metadata,
                    "network": net.weights.state_dict(),
                    "scope": "world",
                    "root_weights": "shared",
                },
                ckpt,
            )
            other, _ = build([("hinge",), ("hinge",)], ckpt)
            d, l = other(torch.ones(2, 2))
            self.assertEqual(d.shape, (2, 2))
            self.assertEqual(l.shape, (2, 1))
            self.assertEqual(other._selection.tolist(), [1])
            torch.testing.assert_close(other.weights.state_dict(), net.weights.state_dict())

    def test_articulation_scales(self):
        trees = [("free",), ("hinge", "hinge"), ("slide",)]
        net, _ = build(trees, scale_by="embodiment")
        baseline, _ = build(trees)
        torch.testing.assert_close(net.weights.state_dict(), baseline.weights.state_dict())
        self.assertEqual(net._selection.tolist(), [0, 1, 3, 4])
        self.assertEqual(net.scale_groups.tolist(), [0, 0, 0, 1, 1, 1, 2, 2, 3])
        self.assertEqual(net.log.shape, (2, 4))
        with torch.no_grad():
            net.weights.scale_head[-1].weight.fill_(0.01)
        g = torch.randn(2, 9)
        _, logs = net(g)
        h = net.weights.trunk(net.features.flatten(0, 1), net.source, net.target, net.inv_degree).view(2, 4, -1)
        pooled = torch.stack((h[:, 0], h[:, 1:3].mean(1), h[:, 3]), 1)
        raw = net.weights.scale_head(pooled).flatten(1)[:, [0, 1, 3, 4]]
        torch.testing.assert_close(logs, net.log + raw.sign() * torch.log1p(torch.log1p(raw.abs())))
        logs.sum().backward()
        self.assertTrue(torch.isfinite(net.weights.scale_head[-1].weight.grad).all())
        g[:, 6:8].neg_()
        _, changed = net(g)
        torch.testing.assert_close(logs[:, [0, 1, 3]], changed[:, [0, 1, 3]])
        self.assertFalse(torch.equal(logs[:, 2], changed[:, 2]))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
    @torch.no_grad()
    def test_g2_bf16_inference(self):
        trees = [("free",), ("hinge", "hinge", "slide"), ("free",)]
        checkpoint = Path(__file__).resolve().parents[2] / "newton_neural/_src/nedo/weights/alphanist_g2_500k.pt"
        opts = {"device": "cuda:0", "scale_by": "embodiment", "absolute_scale": True, "previous_scale": True}
        with self.assertRaisesRegex(ValueError, "192-wide"):
            build(trees, width=128, bf16=True, **opts)
        # Exercise both full and partial 64- and 128-row tiles in the trunk and both heads.
        worlds = 45
        reference, _ = build(trees, checkpoint, worlds=worlds, **opts)
        fast, _ = build(trees, checkpoint, bf16=True, worlds=worlds, **opts)
        gradient = torch.linspace(-1, 1, worlds * 15, device="cuda:0").view(worlds, 15)
        direction, logs = fast(gradient)
        expected, expected_logs = reference(gradient)
        torch.testing.assert_close(direction, expected, atol=0.025, rtol=0.02)
        torch.testing.assert_close(logs, expected_logs, atol=0.1, rtol=0.005)
        gradient[0].neg_()
        changed, scales = fast(gradient)
        self.assertFalse(torch.equal(direction[0], changed[0]))
        torch.testing.assert_close(changed[1:], direction[1:])
        torch.testing.assert_close(scales[1:], logs[1:])

    def test_absolute_features(self):
        trees = [("hinge", "hinge"), ("slide",), ("free",)]
        for previous in (False, True):
            opts = {
                "scale_by": "embodiment",
                "absolute_scale": True,
                "previous_scale": previous,
                "log_rms": not previous,
            }
            net, _ = build(trees, **opts)
            g = torch.tensor([[3.0, 4.0, 0.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0]]).repeat(2, 1)
            net.log.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]).log() - math.log(1e4))
            _, logs = net(g)
            torch.testing.assert_close(logs, torch.full_like(logs, math.log(1e-4)))
            units = [1.0, 2.0, 3.0, 4.0] if previous else [math.sqrt(12.5), 0.0, 1.0, 10.0]
            a, b, c, d = torch.tensor(units).log10()
            expected = 10 * torch.tanh(torch.tensor([[0, a], [0, a], [b, 0], [c, d]]) / 10)
            torch.testing.assert_close(net.features[0, :, 48:], expected)
            self.assertTrue(net.features.isfinite().all())
            self.assertEqual(net.features[0, :, 42:48].flatten().nonzero().flatten().tolist(), net.slots.tolist())
            with TemporaryDirectory() as path:
                ckpt = Path(path) / "joint.pt"
                torch.save(
                    {
                        **net.weights.metadata,
                        "network": net.weights.state_dict(),
                        "scope": "embodiment",
                        "root_weights": "shared",
                    },
                    ckpt,
                )
                other, _ = build([("slide",), ("ball",)], ckpt, **opts)
                self.assertEqual(other.log.shape, (2, 2))
                with self.assertRaises(ValueError):
                    build(trees, ckpt, scale_by="embodiment")
