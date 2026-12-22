"""Offline tests. The motion cycle uses locally installed walk weights."""
import unittest
import hashlib

import numpy as np

from scripts.hd1910_sim import CROUCH, WALK, Duck, friction, load_policy, options


class CpuSimulation(unittest.TestCase):
    def setUp(self):
        self.duck = Duck(options([]))

    def test_command_delay_and_reset(self):
        x = self.duck
        goal = x.encoder()
        for _ in range(x.args.delay):
            x.substep(goal[x.policy_indices] + .2)
            np.testing.assert_allclose(x.goal, goal)
        x.substep(goal[x.policy_indices] + .2)
        expected = goal.copy()
        expected[x.policy_indices] += .2
        np.testing.assert_allclose(x.goal, expected)
        np.testing.assert_allclose(x.d.qfrc_actuator[x.v], x.d.ctrl)
        x.reset()
        np.testing.assert_allclose(x.encoder(), goal)
        np.testing.assert_allclose(x.current, 0)
        self.assertEqual(x.voltage, x.args.voltage)

    def test_encoder_and_friction(self):
        x = self.duck
        x.d.qpos[x.bq] = .01
        np.testing.assert_allclose(x.encoder(), x.servo_home + .01)
        self.assertAlmostEqual(friction(x.p, 0., 0., 0.),
                               x.p.friction_base + x.p.friction_stribeck)
        self.assertGreater(friction(x.p, 0., .2, -.2), friction(x.p, 0., .2, .2))

    def test_unassisted_crouch(self):
        x = self.duck
        path = x.args.walk
        if not path.exists():
            self.skipTest("Local walk weights required for the full motion cycle")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), WALK["sha256"])
        policies = {"crouch": load_policy(CROUCH), "walk": load_policy(path)}
        for mode, height in [("stand", .117), ("crouch", .063), ("stand", .117)]:
            for _ in range(150):
                x.tick(policies, mode)
                self.assertGreater(x.d.xmat[x.trunk, 8], .6)
                self.assertTrue(7 <= x.voltage <= x.args.voltage)
            self.assertAlmostEqual(x.d.qpos[2], height, delta=.015)
            if mode == "stand":
                left, right = [x.d.site(side + "_foot").xmat for side in ("left", "right")]
                rolls = np.degrees([np.arctan2(r[7], r[8]) for r in (left, right)])
                self.assertLess(abs(rolls.sum()), 3.)
                self.assertLess(max(abs(rolls)), 9.)
        self.assertAlmostEqual(x.d.time, 9.)
