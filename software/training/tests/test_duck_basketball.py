"""Regression for the unassisted stationary basketball experiment."""
import unittest

import mujoco as mj
import numpy as np

from scripts.duck_actions import ROOT, Actions, library, options
from scripts.duck_basketball import BALL_RADIUS, PICKUP, basketball_model
from scripts.hd1910_sim import ROBOT


class BasketballTests(unittest.TestCase):
    def test_no_ball_constraint_or_extra_actuators(self):
        model = basketball_model()
        original = mj.MjModel.from_xml_path(str(ROBOT / 'microduck/scene_backlash.xml'))
        self.assertEqual(model.neq, original.neq)
        self.assertEqual(model.nu, original.nu)
        self.assertEqual(model.nq, original.nq + 7)
        self.assertEqual(model.nv, original.nv + 6)
        self.assertEqual(model.joint('basketball_free').type[0],
                         mj.mjtJoint.mjJNT_FREE)
        self.assertGreater(model.geom('basketball_geom').contype[0], 0)
        self.assertGreater(model.geom('basketball_geom').conaffinity[0], 0)

    def test_physical_contact_failure_and_restart(self):
        bundle = ROOT / '.venv/hd1910-r17.tar.gz'
        if not bundle.exists():
            self.skipTest('R17 bundle not installed')
        a = Actions(options([]), library(bundle))
        a.select('3')
        b = a.basketball
        min_upright = 1.
        for _ in range(245):
            a.step()
            min_upright = min(min_upright, b.d.xmat[b.duck.trunk, 8])
            self.assertTrue(np.isfinite(b.d.qpos).all())
            self.assertFalse(np.any(b.d.qfrc_applied[b.v:b.v+6]))
            self.assertFalse(np.any(b.d.xfrc_applied[b.ball]))
        # The closed original beak touches/rolls the ball, but cannot grip it.
        self.assertTrue(b.handled)
        self.assertIn('jaw', b.contact_parts)
        self.assertFalse(b.picked or b.released or b.scored)
        self.assertLess(b.peak, BALL_RADIUS+.01)
        self.assertGreater(np.linalg.norm(b.d.qpos[b.q:b.q+2]-PICKUP[:2]), .02)
        self.assertGreater(min_upright, .8)
        a.select('3')
        self.assertFalse(b.picked or b.released or b.scored or b.handled)
        np.testing.assert_allclose(b.d.qpos[b.q:b.q+3], PICKUP)
        a.select('S')
        self.assertIs(a.m, a.duck.m)
