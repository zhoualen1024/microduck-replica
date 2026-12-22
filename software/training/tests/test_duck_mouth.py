"""Regression for the physical mouth in the base-motion simulation."""
import unittest

import mujoco as mj
import numpy as np

from scripts.duck_actions import Actions, ROOT, library, options
from scripts.hd1910_sim import Duck, ROBOT
from scripts.duck_mouth import MOUTH_CLOSED, MOUTH_OPEN


class MouthTests(unittest.TestCase):
    def test_base_model_preserves_legacy_policy_layout(self):
        duck = Duck(options([]))
        model = duck.m
        original = mj.MjModel.from_xml_path(str(ROBOT / 'microduck/scene_backlash.xml'))
        self.assertEqual(model.neq, original.neq)
        self.assertEqual(model.nu, 15)
        self.assertEqual(model.nq, original.nq + 2)
        self.assertEqual(model.nv, original.nv + 2)
        self.assertEqual(model.actuator(14).name, 'mouth')
        self.assertEqual([model.actuator(i).name for i in range(14)],
                         [original.actuator(i).name for i in range(14)])
        np.testing.assert_allclose(model.joint('mouth').range, [MOUTH_CLOSED, MOUTH_OPEN])
        self.assertEqual(model.joint('passive_mouth_backlash').type[0],
                         mj.mjtJoint.mjJNT_HINGE)
        self.assertEqual(model.body('jaw').parentid[0], model.body('jaw_soft').id)
        self.assertAlmostEqual(model.body('jaw').mass[0] + model.body('jaw_soft').mass[0],
                               original.body('jaw_soft').mass[0], places=8)
        np.testing.assert_allclose(np.delete(model.key('STAND').qpos, [25, 26]),
                                   original.key('STAND').qpos)
        self.assertGreater(model.geom('upper_beak_pad').contype[0], 0)
        self.assertGreater(model.geom('lower_beak_pad').contype[0], 0)
        self.assertEqual(duck.observe([0, 0, 0]).shape, (61,))
        self.assertEqual(duck.home.shape, (14,))
        self.assertEqual(duck.encoder().shape, (15,))

    def test_ground_pick_mouth_and_recovery(self):
        bundle = ROOT / '.venv/hd1910-r17.tar.gz'
        if not bundle.exists():
            self.skipTest('R17 bundle not installed')
        actions = Actions(options([]), library(bundle))
        duck = actions.duck
        for _ in range(100):
            actions.step()
        actions.select('G')
        angles = []
        for _ in range(210):
            actions.step()
            self.assertIs(actions.m, duck.m)
            self.assertTrue(np.isfinite(duck.d.qpos).all())
            self.assertGreater(duck.d.xmat[duck.trunk, 8], .8)
            angles.append(np.rad2deg(duck.encoder()[duck.mouth_index]))
        self.assertGreater(max(angles), 25.)
        self.assertLess(min(angles), -2.)
        self.assertEqual(actions.key, 'S')
        self.assertGreater(duck.d.xmat[duck.trunk, 8], .98)
        self.assertFalse(np.any(duck.d.xfrc_applied))
        self.assertFalse(np.any(duck.d.qfrc_applied))
        actions.select('O')
        self.assertIs(actions.duck, actions.dance_duck)
        self.assertEqual(actions.m.nu, 14)
        actions.select('S')
        self.assertIs(actions.duck, duck)
        self.assertEqual(actions.m.nu, 15)
