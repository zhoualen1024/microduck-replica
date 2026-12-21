"""Local sensor and command invariants. No R17 archive or GL context required."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.duck_dribbler_v2 import DribblerV2


class DribblerV2Tests(unittest.TestCase):
    def setUp(self):
        self.p = DribblerV2(0)
        self.p.age = 20

    def observe(self, x=.14, y=.042, distance=.63):
        p = self.p
        p.age += 1
        p.track.seen = p.track.goal_seen = p.age
        p.track.position = np.array([x, y])
        p.track.goal = np.array([x+distance, y])
        return p.decide()

    def test_no_brake_or_foot_swap_on_small_errors(self):
        for _ in range(15):
            self.observe()
        for y in (.0071, .0069, -.002, .005, .01):
            previous = self.p.cmd.copy()
            action, cmd = self.observe(y=y)
            self.assertEqual(action, 'walk')
            self.assertEqual(self.p.side, 1)
            self.assertGreater(cmd[0], 0.)
            self.assertTrue(np.all(abs(cmd-previous) <= np.array([.0251, .0251, .1601])))

    def test_no_periodic_goal_scan(self):
        p = self.p
        self.observe()
        pitch = []
        for _ in range(350):
            p.age += 1
            p.track.seen = p.age
            pitch.append(p.look('walk'))
        self.assertAlmostEqual(max(pitch), .28, places=2)
        self.assertTrue(np.all(np.diff(pitch[30:]) <= 0.))
        self.assertEqual(p.look('kick_left'), 0.)

    def test_lower_shot_heading_is_local_and_foot_specific(self):
        for lane in (0, 1):
            self.assertEqual(DribblerV2(lane).shot_heading_bias(0.), 0.)
        p = DribblerV2(-1)
        p.side = 1
        self.assertEqual(p.shot_heading_bias(.34), 0.)
        self.assertAlmostEqual(p.shot_heading_bias(.08), .23)
        self.assertGreater(p.shot_heading_bias(.21), 0.)
        p.side = -1
        self.assertAlmostEqual(p.shot_heading_bias(.08), .14)

    def test_no_blind_shot_and_search_after_ball_loss(self):
        p = self.p
        for _ in range(15):
            self.observe()
        p.track.position[0] = .08
        for _ in range(45):
            p.age += 1
            if p.age - p.track.seen > 5:
                self.assertEqual(p.decide()[0], 'walk')
        self.assertAlmostEqual(p.cmd[0], 0.)
        self.assertGreater(p.cmd[2], 0.)
        self.assertFalse(p.side)
        p.track.seen = p.age
        p.track.goal_seen = p.age - 201
        self.assertEqual(p.decide()[0], 'walk')

    def test_ball_departure_and_recovery(self):
        p = self.p
        for _ in range(15):
            self.observe(x=.06, y=-.042)
        p.age += 5

        def camera(*_):
            p.track.seen = p.age
            p.track.position = np.array([.082, -.042])

        with patch.object(p.track, 'update', side_effect=camera):
            p.image(None)
        self.assertTrue(p.outgoing)
        self.assertEqual(p.decide()[0], 'walk')
        p.age += 5
        with patch.object(p.track, 'update', side_effect=camera):
            p.image(None)
        self.assertFalse(p.outgoing)
        p.cmd[0] = -.10
        self.assertEqual(p.decide()[0], 'walk')

    def test_kick_runs_to_completion_even_when_ball_disappears(self):
        for side, foot in [(1, 'kick_left'), (-1, 'kick_right')]:
            p = self.p = DribblerV2(0)
            p.age = 20
            for _ in range(12):
                self.observe(y=side*.042)
            self.assertEqual(self.observe(.08, side*.042)[0], foot)
            p.track.position = p.track.goal = None
            for _ in range(64):
                p.age += 1
                self.assertEqual(p.decide()[0], foot)
            self.assertEqual(p.decide()[0], 'walk')

    def test_stall_retries_are_bounded(self):
        p = self.p
        for _ in range(350):
            self.observe(distance=1.2)
            if p.restart_requested:
                break
        self.assertTrue(p.restart_requested)
        self.assertEqual(p.attempts, 3)
