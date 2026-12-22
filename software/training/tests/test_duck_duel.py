"""Dual soccer controller and shared-physics referee regression tests."""
import os
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from scripts.duck_duel import Duel, DuelPlayer
from scripts.duel_tactics import Tactics, DRIBBLE_SPEED, RUN_SPEED, FRONT_ENTER, FRONT_EXIT, CLEARANCE
from scripts.pitch_dimensions import SIDE
from scripts.duck_match import END, BALL, HZ
from scripts.duck_vision import sample, H, W
from scripts.duck_actions import Actions, ROOT, library, options, studio_camera_mode


class DuelTests(unittest.TestCase):
    def test_independent_team_tracks_and_attack_directions(self):
        game = Duel(options([]))
        self.assertEqual(game.m.nu, 28)
        self.assertEqual(len(game.players), 2)
        self.assertEqual([p.team for p in game.players], [0, 1])
        self.assertIsNot(game.players[0].track, game.players[1].track)
        self.assertIsNot(game.players[0].fk, game.players[1].fk)
        for team, root in enumerate(game.roots):
            yaw = game.d.qpos[root+3:root+7]
            angle = 2*np.arctan2(yaw[3], yaw[0])
            sign = 1 if team == 0 else -1
            np.testing.assert_allclose(game.players[team].attack,
                                       sign*np.array([np.cos(angle), -np.sin(angle)]))
        old = game.players.copy()
        self.assertLess(np.linalg.norm(game.d.qpos[game.roots[0]:game.roots[0]+2]),
                        np.linalg.norm(game.d.qpos[game.roots[1]:game.roots[1]+2]))
        game.kickoff()
        self.assertLess(np.linalg.norm(game.d.qpos[game.roots[1]:game.roots[1]+2]),
                        np.linalg.norm(game.d.qpos[game.roots[0]:game.roots[0]+2]))
        self.assertTrue(all(a is not b for a,b in zip(old, game.players)))
        cameras = []
        def render(cam):
            cameras.append(cam)
            return np.zeros((H, W, 3), dtype=np.uint8)
        sample(game, render)
        self.assertEqual(cameras, [game.m.camera(n).id for n in ('head_camera', 'red_head_camera')])

    def test_loose_ball_and_no_blind_shot(self):
        for team in (0, 1):
            player = DuelPlayer(team)
            player.age = player.track.seen = 50
            player.track.position = np.array([.3, 0.])
            self.assertGreater(player.decide()[1][0], 0.)
            player.track.position[:] = [.08, .042]
            player.cmd[0] = .2
            self.assertEqual(player.decide()[0], 'walk')
            player.track.goal = np.array([.6, .042])
            player.track.goal_seen = player.age
            player.side = 1
            player.cmd[0] = .2
            self.assertEqual(player.decide()[0], 'kick_left')
            player.track.position = player.track.goal = None
            for _ in range(64):
                player.age += 1
                self.assertEqual(player.decide()[0], 'kick_left')

    def test_wrong_side_orbits_and_retry_takes_priority(self):
        player = DuelPlayer(0)
        player.age = player.track.seen = player.track.goal_seen = 50
        player.track.position = np.array([.13, .02])
        player.track.goal = np.array([-.9, 0.])
        action, cmd = player.decide()
        self.assertEqual(action, 'walk')
        self.assertEqual(player.phase, '绕球抢位')
        self.assertNotEqual(cmd[1], 0.)
        player.retry_until = 70
        for _ in range(6):
            player.age += 1
            player.track.seen = player.age
            action, cmd = player.decide()
        self.assertLess(cmd[0], 0.)
        self.assertFalse(player.orbit_side)


class TacticsTests(unittest.TestCase):
    def test_speed_ratio_and_slew(self):
        player = DuelPlayer(0)
        self.assertAlmostEqual(RUN_SPEED/DRIBBLE_SPEED, 1.5)
        self.assertGreater(DRIBBLE_SPEED, .25)
        player.age = 50
        player.run_target = np.array([1.,0.])
        for _ in range(30):
            action, cmd = player.decide()
        self.assertEqual(action, 'walk')
        self.assertAlmostEqual(cmd[0], RUN_SPEED)
        self.assertEqual(player.phase, '绕前抢位')
        player.run_target = None
        player.owner_hint = np.array([.3,0.])
        for _ in range(30):
            action, cmd = player.decide()
        self.assertEqual(action, 'walk')
        self.assertLessEqual(cmd[0], player.chase_speed+1e-8)

    def test_rear_and_side_rear_must_bypass(self):
        for team in (0, 1):
            sign = 1-2*team
            ball = np.zeros(2)
            tactics = Tactics(team)
            for position in ([-.20,.02],[-.10,.22],[0.,.20]):
                position = sign*np.array(position)
                self.assertFalse(tactics.legal(1-team, ball, position))
                waypoint = tactics.target(1-team, ball, position)
                self.assertIsNotNone(waypoint)
                self.assertGreaterEqual(abs(waypoint[1]), CLEARANCE-1e-8)
            # Hysteresis: no permission just from approaching the plane.
            self.assertIsNotNone(tactics.target(1-team, ball, sign*np.array([FRONT_ENTER-.01,.2])))
            self.assertIsNone(tactics.target(1-team, ball, sign*np.array([FRONT_ENTER+.01,.2])))
            self.assertIsNone(tactics.target(1-team, ball, sign*np.array([FRONT_EXIT+.01,.2])))
            self.assertIsNotNone(tactics.target(1-team, ball, sign*np.array([FRONT_EXIT-.01,.2])))

    def test_legal_foot_contact_only_and_debounce(self):
        ball = np.zeros(2)
        positions = np.array([[-.1,0.],[-.12,.04]])
        facing = np.array([[1.,0.],[-1.,0.]])
        tactics = Tactics(0)
        tactics.touch(1, ball, positions, facing)
        self.assertEqual(tactics.owner, 0)
        positions[1] = [.12,.06]
        tactics.touch(1, ball, positions, facing)
        self.assertEqual(tactics.owner, 1)
        # Simultaneous contacts cannot flip roles in the same stride.
        tactics.touch(0, ball, positions, facing)
        self.assertEqual(tactics.owner, 1)
        for _ in range(12):
            tactics.update(ball, positions, facing)
        tactics.touch(0, ball, positions, facing)
        self.assertEqual(tactics.owner, 0)
        # A loose ball has no directional restriction.
        positions[:] = [[-.6,0.],[.4,0.]]
        tactics.update(ball, positions, facing)
        self.assertIsNone(tactics.owner)
        self.assertIsNone(tactics.target(1, ball, positions[1]))
        positions[1] = [.15,0.]
        tactics.update(ball, positions, facing)
        self.assertEqual(tactics.owner, 1)

    def test_wall_clearance_is_finite(self):
        ball = np.array([0., SIDE-.03])
        tactics = Tactics(0)
        target = tactics.target(1, ball, np.array([-.2,SIDE-.05]))
        self.assertTrue(np.isfinite(target).all())
        self.assertLess(abs(target[1]), SIDE)
        self.assertLess(target[1], ball[1])


class DuelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bundle = ROOT/'.venv/hd1910-r17.tar.gz'
        if not bundle.exists():
            raise unittest.SkipTest('R17 bundle not installed')
        cls.policies = library(bundle)

    def test_mode_and_referee(self):
        a = Actions(options([]), self.policies)
        a.select('2')
        g = a.duel
        self.assertIs(a.active_match, g)
        self.assertIs(a.m, g.m)
        self.assertEqual(studio_camera_mode(a), 'arena')
        a.select_lane(1)
        self.assertEqual(g.round, 1)
        a.select('V')
        self.assertFalse(g.show_cameras)
        a.select('P')
        a.step()
        self.assertEqual(g.clock, 60*HZ)
        a.select('P')
        before = g.d.time
        with patch.object(g.duck, 'substep', wraps=g.duck.substep) as step:
            a.step()
            self.assertEqual(step.call_count, 4)
            self.assertEqual(step.call_args.args[0].shape, (28,))
        self.assertAlmostEqual(g.d.time-before, .02)
        self.assertEqual([p.age for p in g.players], [1, 1])
        self.assertTrue(np.isfinite(g.d.qpos).all())
        for direction in (1, -1):
            g.kickoff()
            g.d.qpos[-7:-4] = [direction*(END+BALL-.001), 0., .04]
            g.d.qvel[-6] = direction
            a.step()
            self.assertGreater(g.break_time, 0)
            score = g.score.copy()
            clock = g.clock
            for _ in range(g.break_time):
                a.step()
            self.assertEqual(g.score, score)
            self.assertEqual(g.clock, clock)
            self.assertEqual(g.age, 0)
        self.assertEqual(g.score, [1, 1])
        g.last_move = -8*HZ
        a.step()
        self.assertGreater(g.break_time, 0)
        g.kickoff()
        g.clock = 1
        a.step()
        self.assertEqual(g.event, '平局')
        a.select('Y')
        self.assertIs(a.m, a.solo.m)
        self.assertEqual(a.m.nu, 14)
        a.select('2')
        self.assertEqual(g.score, [0, 0])
        self.assertEqual(g.clock, 60*HZ)
        a.select('S')
        self.assertIs(a.m, a.duck.m)

    def test_full_match_with_synthetic_observations(self):
        # Exercise real motor/ball dynamics without an OpenGL context.
        # Ground-truth projections substitute for RGB ONLY in this test;
        # this is not a test of camera accuracy or occlusion handling.
        g = Duel(options([]))
        football = g.m.geom('football').id
        feet = [{g.m.geom(prefix+side+'_foot_collision').id
                 for side in ('left', 'right')} for prefix in ('', 'red_')]
        contacts = [False, False]
        changed = False
        for _ in range(60*HZ+600):
            if not g.break_time and g.age % 5 == 0:
                for team, p in enumerate(g.players):
                    body = g.trunks[team]
                    position = g.d.xpos[body,:2]
                    axes = g.d.xmat[body].reshape(3,3)[:2,:2]
                    ball = (g.d.qpos[-7:-5]-position) @ axes
                    goal = (np.array([END*(1-2*team), 0.])-position) @ axes
                    for point, attr, stamp in ((ball, 'position', 'seen'),
                                               (goal, 'goal', 'goal_seen')):
                        if point[0] > 0 and abs(np.arctan2(point[1], point[0])) < .85:
                            setattr(p.track, attr, point)
                            setattr(p.track, stamp, p.age)
            g.step(self.policies)
            self.assertTrue(np.isfinite(g.d.qpos).all())
            if g.tactics.owner is not None and g.tactics.owner != (g.round-1)%2:
                changed = True
            for team in range(2):
                contacts[team] |= any(football in c.geom and bool(feet[team].intersection(c.geom))
                                      for c in g.d.contact)
            if not g.clock:
                break
        self.assertEqual(g.clock, 0)
        self.assertTrue(all(contacts), contacts)
        self.assertTrue(changed, 'expected at least one change of possession')
        self.assertGreater(sum(g.score), 0)
        self.assertIn(g.event, ('蓝队获胜', '红队获胜', '平局'))

    @unittest.skipUnless(os.getenv('DUCK_RENDER_TESTS'), 'requires graphics context')
    def test_dual_visual_smoke(self):
        g = Duel(options([]))
        starts = [g.d.qpos[root:root+2].copy() for root in g.roots]
        seen = [False, False]
        moved = [False, False]
        with mj.Renderer(g.m, height=H, width=W) as renderer:
            def render(cam):
                renderer.update_scene(g.d, camera=cam)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                return renderer.render().copy()

            for _ in range(500):
                if not g.break_time and g.age % 5 == 0:
                    sample(g, render)
                    for team, track in enumerate(g.tracks):
                        seen[team] |= track.seen >= 0
                g.step(self.policies)
                self.assertTrue(np.isfinite(g.d.qpos).all())
                for team, root in enumerate(g.roots):
                    moved[team] |= np.linalg.norm(g.d.qpos[root:root+2]-starts[team]) > .10
        self.assertTrue(all(seen), seen)
        self.assertTrue(all(moved), moved)
