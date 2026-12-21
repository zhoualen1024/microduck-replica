"""Integration checks against the local HD1910 walk policy."""

import unittest

import torch

from scripts.dribble_walk import DribbleWalk, MAX_DELTA, SCALE, WALK_FILE


@unittest.skipUnless(WALK_FILE.exists(), "local HD1910 walk model required")
class TestDribbleWalk(unittest.TestCase):
    def setUp(self):
        self.gait = DribbleWalk()
        self.obs = torch.zeros(2, 61)
        self.obs[:, 5] = -1
        self.obs[:, 48] = .18
        self.obs[:, 34:48] = .01 * SCALE

    def test_base_contract(self):
        obs = self.obs.clone()
        obs[:, 50:] = .2
        expected = self.obs[:1].clone()
        expected[:, 34:48] = .01
        raw = self.gait.policy.run(None, {self.gait.name: expected.numpy()})[0]
        base = self.gait(obs)
        torch.testing.assert_close(base, torch.from_numpy(raw).expand(2, -1) * SCALE)
        torch.testing.assert_close(base, self.gait(obs, torch.zeros_like(base)))
        self.assertTrue((obs[:, 50:] == .2).all())

    def test_residual_bound(self):
        base = self.gait(self.obs)
        delta = torch.tensor([[100.], [-100.]]).expand_as(base)
        target = self.gait(self.obs, delta)
        torch.testing.assert_close(target - base, delta.sign() * MAX_DELTA)
