# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check carried optimizer state, reset isolation and the two magnitude inputs on CPU."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp
from embodied import EmbodiedOptimizer

from newton_neural._src.nedo.joint import A8_BUDGETS


def bound_optimizer(log_rms, absolute_scale=False, previous_scale=False):
    wp.init()
    net = EmbodiedOptimizer(
        "plain", history="carry", log_rms=log_rms, absolute_scale=absolute_scale, previous_scale=previous_scale
    )
    mj = SimpleNamespace(
        nv=33,
        jnt_type=[0, 0] + [3] * 7 + [2, 2, 0, 0],
        jnt_bodyid=np.arange(13),
        body_rootid=np.array([0, 1] + [2] * 9 + [3, 4]),
        jnt_qposadr=[0, 7, *range(14, 23), 23, 30],
        jnt_dofadr=[0, 6, *range(12, 21), 21, 27],
        dof_jntid=[0] * 6 + [1] * 6 + list(range(2, 11)) + [11] * 6 + [12] * 6,
    )
    net.bind(SimpleNamespace(device=wp.get_device("cpu"), mj_model=mj, mjw_data=SimpleNamespace(nworld=3)))
    return net


class TestCarry(unittest.TestCase):
    def test_transport_and_reset(self):
        net = bound_optimizer(False)
        net.sample_budgets(43)
        qpos = torch.zeros(3, 37)
        qpos[:, [3, 10, 26, 33]] = 1
        net.initialize(qpos)
        net.history[:, [0, 3, 12], :, :] = 1
        net.log.fill_(-5)
        net.log[2, :2] = torch.tensor([100.0, -100.0])
        qpos[0, 3:7] = torch.tensor([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2)
        net.initialize(qpos)
        torch.testing.assert_close(net.history[0, 4], -torch.ones(3, 2))
        torch.testing.assert_close(net.history[0, 3], torch.zeros(3, 2))
        torch.testing.assert_close(net.history[0, [0, 12]], torch.ones(2, 3, 2))
        torch.testing.assert_close(net.log[2, :2], torch.tensor([math.log(1e4), math.log(1e-12)]))
        old = net.budgets.clone()
        net.reset(torch.tensor([False, True, False, True]))
        self.assertTrue(set(net.budgets.tolist()).issubset(A8_BUDGETS))
        self.assertTrue(torch.equal(old[[0, 2]], net.budgets[[0, 2]]))
        self.assertTrue((net.history[1] == 0).all())
        self.assertTrue((net.log[1] == math.log(1e-4)).all())
        self.assertTrue((net.log[0] == -5).all())
        self.assertTrue((net.history[2, 3] == 1).all())

    def test_budget_freeze(self):
        net = bound_optimizer(False)
        net.history.fill_(2.0)
        net.previous = torch.ones(3, 33)
        net.active = torch.tensor([True, False, True])
        net.commit_direct(torch.zeros(3, 33), torch.full((3, 10), -5.0))
        self.assertTrue((net.log[1] == math.log(1e-4)).all())
        self.assertTrue((net.history[1] == 2).all())
        self.assertTrue((net.history[0, :, 0, 0] == 1).all())
        self.assertTrue((net.history[0, :, 0, 1] == 0).all())
        self.assertTrue((net.history[2, :, 1:] == 2).all())

    def test_absolute_scale(self):
        net = bound_optimizer(False, True)
        g = torch.ones(3, 33)
        direction, logs = net(g)
        torch.testing.assert_close(logs.exp(), torch.full_like(logs, 1e-4), atol=1e-10, rtol=0)
        self.assertTrue((direction == 0).all())
        target = torch.linspace(-14, -5, 10)
        with torch.no_grad():
            net.weights.decoder.bias[:, :, 9:11].copy_(target.view(5, 1, 2))
            net.log.uniform_(-20, 7)
        _, logs = net(g)
        torch.testing.assert_close(logs, target.expand(3, -1))
        logs.sum().backward()
        torch.testing.assert_close(net.weights.decoder.bias.grad[:, :, 9:11], torch.full((5, 1, 2), 3.0))
        net.commit_direct(torch.zeros_like(g), logs.detach())
        torch.testing.assert_close(net(g)[1], logs)
        with TemporaryDirectory() as root:
            path = Path(root) / "net.pt"
            torch.save({**net.weights.metadata, "network": net.weights.state_dict()}, path)
            EmbodiedOptimizer("plain", path, history="carry", absolute_scale=True)
            with self.assertRaises(ValueError):
                EmbodiedOptimizer("plain", path, history="carry")
            control = bound_optimizer(False)
            torch.save({**control.weights.metadata, "network": control.weights.state_dict()}, path)
            with self.assertRaises(ValueError):
                EmbodiedOptimizer("plain", path, history="carry", absolute_scale=True)

    def test_previous_scale(self):
        on, off = bound_optimizer(False, previous_scale=True), bound_optimizer(False)
        torch.testing.assert_close(on.weights.state_dict(), off.weights.state_dict(), rtol=0, atol=0)
        g = torch.ones(3, 33)
        off(g)
        on(g)
        self.assertTrue((on.features[:, :, 64:] == 0).all())
        decades = torch.linspace(-8, 8, 30).view(3, 10)
        incoming = math.log(1e-4) + decades * math.log(10)
        for net in (on, off):
            net.commit_direct(torch.zeros_like(g), incoming)
        torch.testing.assert_close(on(g), off(g), rtol=0, atol=0)
        expected = 10 * torch.tanh(decades.view(3, 5, 2).transpose(0, 1) / 10)
        torch.testing.assert_close(on.features[:, :, 66:68], expected)
        self.assertTrue((on.features[:, :, 64:66] == 0).all())
        self.assertTrue((on.features[:, :, 68:] == 0).all())
        on.reset(torch.tensor([False, True, False]))
        on(g)
        expected[:, 1] = 0
        torch.testing.assert_close(on.features[:, :, 66:68], expected)
        with TemporaryDirectory() as root:
            path = Path(root) / "net.pt"
            torch.save({**on.weights.metadata, "network": on.weights.state_dict()}, path)
            EmbodiedOptimizer("plain", path, history="carry", previous_scale=True)
            with self.assertRaises(ValueError):
                EmbodiedOptimizer("plain", path, history="carry")
            torch.save({**off.weights.metadata, "network": off.weights.state_dict()}, path)
            with self.assertRaises(ValueError):
                EmbodiedOptimizer("plain", path, history="carry", previous_scale=True)
        with self.assertRaises(ValueError):
            EmbodiedOptimizer("plain", previous_scale=True)

    def test_log_rms(self):
        on, off = bound_optimizer(True), bound_optimizer(False)
        torch.testing.assert_close(on.weights.state_dict(), off.weights.state_dict(), rtol=0, atol=0)
        g = torch.zeros(3, 33)
        g[1] = torch.where(on.scale_groups % 2 == 0, 10.0, 0.01)
        g[2, 12:19] = 100.0
        g[2, 19:21] = 0.1
        torch.testing.assert_close(on(g), off(g), rtol=0, atol=0)
        self.assertTrue((off.features[:, :, 64:] == 0).all())
        self.assertTrue((on.features[:, 0, 64:66] == -10).all())
        torch.testing.assert_close(on.features[:, 1, 64:66], 10 * torch.tensor([0.1, -0.2]).tanh().expand(5, -1))
        torch.testing.assert_close(on.features[2, 2, 64:66], 10 * torch.tensor([-0.1, 0.2]).tanh())
        self.assertTrue((on.features[:, :, 66:] == 0).all())
        with TemporaryDirectory() as root:
            path = Path(root) / "net.pt"
            torch.save({**on.weights.metadata, "network": on.weights.state_dict()}, path)
            EmbodiedOptimizer("plain", path, history="carry", log_rms=True)
            with self.assertRaises(ValueError):
                EmbodiedOptimizer("plain", path, history="carry")
            with self.assertRaises(ValueError):
                EmbodiedOptimizer("plain", path)


if __name__ == "__main__":
    unittest.main()
