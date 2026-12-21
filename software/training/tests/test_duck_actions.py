"""Offline action integration with the locally installed R17 weights."""
import unittest
from unittest.mock import Mock, patch
import os

import mujoco as mj
import numpy as np

from scripts.duck_actions import ACTION_GROUPS, BEAR_CYCLE, BEAR_END, BEAR_READY, DEMO, NOD_READY, NOD_END, nod_reference, panel_buttons, bear_reference
from scripts.motion_panel import (TAB_BOXES, WIDTH, hit, ui_scale, soccer_overlay_layout,
                                  route_segments, route_hit, route_strip, camera_card)
from scripts.duck_match import END, SIDE, BALL, BOX_X, BOX_Y
from scripts.pitch_dimensions import (LENGTH, WIDTH as PITCH_WIDTH, BOX_DEPTH,
                                      GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH,
                                      V1_LENGTH, V1_WIDTH, AREA_SCALE)
from scripts.duck_actions import StudioCamera, studio_camera_mode, arena_fovy, studio_pose, ACTIONS, KICK_START, KICK_HOLD, KICK_RETRACT, DURATION, SETTLE, ROOT, Actions, library, options


class PanelTests(unittest.TestCase):
    def test_action_tabs(self):
        self.assertCountEqual(''.join(ACTION_GROUPS.values()) + 'APR', [*ACTIONS, 'V'])
        self.assertEqual(set(panel_buttons('花式动作')), set('UIOZ1APR'))
        self.assertEqual(set(panel_buttons('足球')), set('QEY2VMAPR'))
        self.assertEqual(set(panel_buttons('篮球')), set('3APR'))
        for tab in ACTION_GROUPS:
            boxes = panel_buttons(tab)
            self.assertTrue(set('APR') <= boxes.keys())
            for left, top, right, bottom in boxes.values():
                self.assertTrue(0 <= left < right <= 304)
                self.assertTrue(131 < top < bottom < 610)


    def test_studio_controls(self):
        for tab in ACTION_GROUPS:
            for key, (l, t, r, b) in (TAB_BOXES | panel_buttons(tab)).items():
                self.assertEqual(hit(tab, (l+r)/2, (t+b)/2), key)
            self.assertEqual(hit(tab, 12, 180), '')
        football = panel_buttons('足球')
        self.assertEqual(sorted('QEY2MV', key=lambda k: football[k][1]), list('QEY2MV'))
        for w, h in [(820, 670), (1200, 750), (1920, 1080)]:
            self.assertLess(football['P'][3] + 99, h / ui_scale(w, h))

    def test_soccer_overlay_layout(self):
        for w, h in [(820, 670), (1200, 750), (2048, 1094), (3000, 1000)]:
            camera, routes = soccer_overlay_layout(w, h)
            panel = WIDTH*ui_scale(w, h)
            cx, cy, cw, ch = camera
            rx, ry, rw, rh = routes
            self.assertGreater(cx, panel)
            self.assertEqual(cy, ry)
            self.assertLess(cx+cw, rx)
            self.assertAlmostEqual(rx+rw/2, (panel+w)/2)
            self.assertLess(ry+rh, h)
            self.assertLess(cy+ch, h)
            for lane, (x, y, bw, bh) in route_segments(routes):
                self.assertEqual(route_hit(routes, x+bw/2, y+bh/2), lane)
            self.assertIsNone(route_hit(routes, cx+cw/2, cy+ch/2))
            self.assertIsNone(route_hit(routes, rx+rw/2, ry+rh+1))

    def test_soccer_overlay_appearance(self):
        tile = route_strip(340, 52, 0, None)[::-1]
        self.assertEqual(tile.shape, (52, 340, 4))
        self.assertEqual(tile[0, 0, 3], 0)
        np.testing.assert_array_equal(tile[26, 127, :3], [36, 179, 101])
        np.testing.assert_array_equal(tile[26, 27, :3], [220, 229, 217])
        rgb = np.full((144, 192, 3), (30, 110, 75), dtype=np.uint8)
        card = camera_card(rgb, 254, 212, boxes={1: ((80, 90, 112, 122), .93)}, distance=.03)[::-1]
        self.assertEqual(card.shape, (212, 254, 4))
        self.assertEqual(card[0, 0, 3], 0)
        np.testing.assert_allclose(card[105, 1, :3], [243, 245, 220], atol=5)
        self.assertTrue(np.any(np.all(card[:, :, :3] == [255, 219, 88], axis=2)))

    def test_regulation_pitch_geometry_and_texture(self):
        from PIL import Image
        self.assertAlmostEqual(LENGTH * PITCH_WIDTH, 1.5 * V1_LENGTH * V1_WIDTH)
        self.assertAlmostEqual(LENGTH / PITCH_WIDTH, 105/68)
        self.assertAlmostEqual(BOX_DEPTH / LENGTH, 16.5/105)
        self.assertAlmostEqual(2*BOX_Y / PITCH_WIDTH, 40.32/68)
        self.assertAlmostEqual(GOAL_AREA_DEPTH / LENGTH, 5.5/105)
        self.assertAlmostEqual(2*GOAL_AREA_HALF_WIDTH / PITCH_WIDTH, 18.32/68)
        paint = np.asarray(Image.open(ROOT/'scripts/pitch.png'))
        h, w = paint.shape[:2]
        self.assertEqual((w, h), (2*round((END+.37)*640), 2*round((SIDE+.27)*640)))
        # Check the two transverse box lines in the actual baked texture.
        for sign in (-1, 1):
            for depth, half in ((BOX_DEPTH, BOX_Y), (GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH)):
                x = round(w/2 + sign*(END-depth)*640)
                y = round(h/2 + half*.5*640)
                self.assertTrue(np.any(paint[y-2:y+3, x-2:x+3].min(axis=2) > 145))
                edge_y = round(h/2 + half*640)
                mid_x = round(w/2 + sign*(END-depth/2)*640)
                self.assertTrue(np.any(paint[edge_y-2:edge_y+3, mid_x-2:mid_x+3].min(axis=2) > 145))

    def test_camera_zoom_ranges_and_reset(self):
        for mode, distance, maximum in [('arena', 5.3, 25.), ('normal', .64, 12.),
                                        ('follow', .88, 12.)]:
            camera = StudioCamera(mode)
            self.assertAlmostEqual(camera.cam.distance, distance)
            camera.zoom(-1)
            self.assertGreater(camera.cam.distance, distance)
            camera.zoom(-1000)
            self.assertEqual(camera.cam.distance, maximum)
            camera.zoom(1000)
            self.assertEqual(camera.cam.distance, StudioCamera.DEFAULTS[mode][-2])
            camera.rotate(100, 50)
            camera.pan(80, -40, 750, 45)
            self.assertGreater(np.linalg.norm(camera.offset), 0.)
            camera.reset()
            self.assertAlmostEqual(camera.cam.distance, distance)
            np.testing.assert_allclose(camera.offset, 0.)
            np.testing.assert_allclose(camera.cam.lookat, camera.anchor)

    def test_camera_pan_tracks_screen_axes(self):
        camera = StudioCamera('arena')
        camera.cam.azimuth = 90
        camera.cam.elevation = -45
        initial = camera.cam.lookat.copy()
        camera.pan(100, 0, 750, 45)
        self.assertLess(camera.cam.lookat[0], initial[0])
        np.testing.assert_allclose(camera.cam.lookat[1:], initial[1:], atol=1e-10)
        start = camera.cam.lookat.copy()
        camera.pan(0, 100, 750, 45)
        self.assertGreater(camera.cam.lookat[1], start[1])
        self.assertGreater(camera.cam.lookat[2], start[2])
        before = camera.cam.lookat.copy()
        camera.track(np.array([2., 3., 0.]))
        np.testing.assert_allclose(camera.cam.lookat, before)

    def test_camera_tracking_preserves_pan(self):
        for mode in ('normal', 'follow'):
            camera = StudioCamera(mode)
            camera.pan(80, 40, 750, 45)
            offset = camera.offset.copy()
            camera.track(np.array([1., 2., .15]))
            np.testing.assert_allclose(camera.cam.lookat-camera.anchor, offset)
            camera.reset(np.array([1., 2., .15]))
            np.testing.assert_allclose(camera.offset, 0.)
            np.testing.assert_allclose(camera.anchor[:2], [1.09 if mode == 'follow' else 1., 2.])

    def test_camera_mode_switch_and_independent_views(self):
        views = {mode: StudioCamera(mode) for mode in StudioCamera.DEFAULTS}
        actions = Mock(shot=None, key='Y')
        views[studio_camera_mode(actions)].zoom(-4)
        arena_distance = views['arena'].cam.distance
        actions.key = 'M'
        views[studio_camera_mode(actions)].rotate(20, 10)
        actions.key = 'S'
        self.assertEqual(studio_camera_mode(actions), 'normal')
        self.assertEqual(views['normal'].cam.distance, .64)
        actions.key = 'Q'
        actions.shot = object()
        self.assertEqual(studio_camera_mode(actions), 'arena')
        self.assertEqual(views['arena'].cam.distance, arena_distance)
        self.assertGreater(arena_fovy(500, 750), arena_fovy(1000, 750))

    def test_nod_reference(self):
        head = np.array([.2, .4, 0., 0.])
        for frame in (NOD_READY, NOD_END):
            twist, legs, _, envelope = nod_reference(frame, head)
            np.testing.assert_allclose(twist, 0.)
            np.testing.assert_allclose(legs, 0.)
            self.assertEqual(envelope, 0.)
        # At full amplitude, opposite hip rolls widen the stance and
        # the knee offsets alternate with the beat.
        _, left, _, envelope = nod_reference(NOD_READY + 40, head)
        _, right, _, _ = nod_reference(NOD_READY + 60, head)
        self.assertEqual(envelope, 1.)
        self.assertGreater(left[1], 0.)
        self.assertLess(left[10], 0.)
        self.assertGreater(left[3], .1)
        self.assertLess(right[12], -.1)

    def test_bear_reference(self):
        head = np.array([.2, .4, 0., 0.])
        for frame in (BEAR_READY, BEAR_END):
            twist, legs, target, envelope = bear_reference(frame, head)
            np.testing.assert_allclose(twist, 0.)
            np.testing.assert_allclose(legs, 0.)
            np.testing.assert_allclose(target, head)
            self.assertEqual(envelope, 0.)
        left = bear_reference(BEAR_READY + BEAR_CYCLE // 4, head)
        right = bear_reference(BEAR_READY + 3 * BEAR_CYCLE // 4, head)
        np.testing.assert_allclose(left[2][:2] - head[:2], [.22, -.19])
        dip = bear_reference(BEAR_READY + BEAR_CYCLE // 2, head)
        np.testing.assert_allclose(dip[2][:2] - head[:2],
                                   [-.22, .19 + .06 * np.sin(4 * np.pi * 1.6)])
        self.assertGreater(left[0][1], .5)
        self.assertLess(right[0][1], -.5)


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bundle = ROOT / '.venv/hd1910-r17.tar.gz'
        if not bundle.exists():
            raise unittest.SkipTest('R17 bundle not installed')
        cls.policies = library(bundle)

    def setUp(self):
        self.a = Actions(options([]), self.policies)

    def test_playlist_and_transitions(self):
        a = self.a
        a.select('A')
        seen = set()
        for _ in range(sum(duration + 65 for _, duration in DEMO) + 100):
            a.step()
            seen.add(a.key)
            self.assertTrue(np.isfinite(a.d.qpos).all())
            if a.frame == 100 and a.key == 'H':
                self.assertLess(a.d.xmat[a.duck.trunk, 8], -.9)
            if not a.playlist and not a.remaining:
                break
        self.assertEqual(seen, set(ACTIONS) - set('APRYM23'))
        self.assertFalse(a.playlist or a.remaining or a.rolling)
        self.assertGreater(a.d.xmat[a.duck.trunk, 8], .98)

    def test_residual_dribble(self):
        a = self.a
        a.select('Y')
        a.select('M')
        self.assertIs(a.m, a.solo.m)
        self.assertIs(a.dribble.residual, a.residual)
        for trial in range(3):
            for _ in range(150):
                a.step()
            self.assertEqual(a.dribble.trial, trial)
            self.assertGreater(a.d.qpos[-7], .04)
            self.assertGreater(a.d.xmat[a.solo.duck.trunk, 8], .9)
        a.select('P')
        before = a.d.qpos.copy()
        a.step()
        np.testing.assert_array_equal(a.d.qpos, before)
        a.select('M')
        self.assertEqual(a.dribble.age, 0)
        a.select('S')
        self.assertIs(a.m, a.duck.m)
        a.step()

    def test_pause_and_manual_override(self):
        a = self.a
        a.select('A')
        a.step()
        a.select('P')
        before = a.d.qpos.copy()
        a.step()
        np.testing.assert_array_equal(a.d.qpos, before)
        a.select('K')
        self.assertTrue(a.rolling)
        self.assertFalse(a.paused or a.playlist)
        a.select('R')
        self.assertFalse(a.rolling)
        self.assertEqual(a.key, 'S')

    def test_dance_kick(self):
        a = self.a
        a.select('O')
        left, right = (a.m.body('ankle_' + side).id for side in ('left', 'right'))
        preview = mj.MjData(a.m)
        hold, extended, support = [], [], []
        for i in range(DURATION["O"] + 10):
            a.step()
            if i == 0:
                standing = a.d.qpos[2]
            if KICK_START - 75 <= i < KICK_START:
                contacts = a.m.geom_bodyid[a.d.contact.geom]
                self.assertIn(left, contacts)
                self.assertNotIn(right, contacts)
                self.assertLess(a.d.qpos[2], standing - .015)
                hold.append(a.d.xpos[right].copy())
            if KICK_START <= i < KICK_RETRACT:
                contacts = a.m.geom_bodyid[a.d.contact.geom]
                self.assertIn(left, contacts)
                self.assertNotIn(right, contacts)
                if i >= KICK_HOLD:
                    pose = studio_pose(a, preview)
                    self.assertGreater(a.d.joint('head_yaw').qpos[0], 1.)
                    self.assertAlmostEqual(pose.joint('head_yaw').qpos[0] +
                                           pose.joint('passive_head_yaw_backlash').qpos[0], -1.55)
                    extended.append(a.d.xpos[right].copy())
                    support.append(a.d.xpos[left].copy())
                    self.assertGreater(a.d.xpos[right, 0] - hold[-1][0], .075)
                    self.assertGreater(a.d.xpos[right, 2], .065)
                    self.assertGreater(a.d.qpos[2], standing - .014)
                    self.assertGreater(a.d.xmat[a.duck.trunk, 8], .86)
        self.assertGreaterEqual(len(extended), 50)
        self.assertLess(np.max(np.ptp(extended, axis=0)), .005)
        self.assertLess(np.max(np.ptp(support, axis=0)), .002)
        self.assertLess(abs(a.d.qpos[0]), .025)
        self.assertLess(np.max(np.ptp(hold, axis=0)), .01)
        self.assertEqual(a.key, 'S')
        self.assertGreater(a.d.xmat[a.duck.trunk, 8], .99)
        self.assertLess(np.linalg.norm(a.d.qvel[:2]), .05)

    def test_nod_dance(self):
        a = self.a
        x = a.duck
        feet = [a.m.body('ankle_' + side).id for side in ('left', 'right')]
        ball = a.m.body('ball').id
        for trial in range(10):
            with self.subTest(trial=trial):
                a.select('1')
                start = a.d.qpos[:2].copy()
                heading = np.arctan2(a.d.xmat[x.trunk, 3], a.d.xmat[x.trunk, 0])
                widths, yaw, supports, touchdown_yaw = [], [], [], []
                previous_grounded = np.ones(2, dtype=bool)
                preview = mj.MjData(a.m)
                for i in range(DURATION['1'] + 10):
                    a.step()
                    self.assertTrue(np.isfinite(a.d.qpos).all())
                    self.assertGreater(a.d.xmat[x.trunk, 8], .95)
                    self.assertLess(np.linalg.norm(a.d.qpos[:2] - start), .055)
                    if i < DURATION['1']:
                        self.assertEqual(a.key, '1')
                        self.assertIs(studio_pose(a, preview), a.d)
                    contacts = a.m.geom_bodyid[a.d.contact.geom]
                    for first, second in contacts:
                        if 0 in (first, second):
                            self.assertIn(max(first, second), feet + [ball])
                        else:
                            self.assertIn(ball, (first, second))
                    grounded = np.isin(feet, contacts)
                    if NOD_READY + 30 <= i < NOD_END - 30:
                        axes = a.d.xmat[x.trunk].reshape(3, 3)
                        widths.append((a.d.xpos[feet[0]] - a.d.xpos[feet[1]]) @ axes[:, 1])
                        yaw.append(x.encoder()[7])
                        # Positive head yaw points towards the robot's left;
                        # sample the actual encoder on each new ground contact.
                        for foot_index in np.flatnonzero(grounded & ~previous_grounded):
                            side = 1 if foot_index == 0 else -1
                            touchdown_yaw.append(side * x.encoder()[7])
                        supported = [foot for foot in feet if foot in contacts]
                        if len(supported) == 1:
                            supports.append(supported[0])
                    previous_grounded = grounded
                self.assertGreater(np.mean(widths), .15)
                self.assertGreater(np.ptp(yaw), .60)
                self.assertGreaterEqual(len(touchdown_yaw), 6)
                self.assertGreater(min(touchdown_yaw), .03)
                self.assertGreaterEqual(sum(p != q for p, q in zip(supports, supports[1:])), 6)
                self.assertEqual(a.key, 'S')
                self.assertGreater(a.d.xmat[x.trunk, 8], .99)
                self.assertLess(np.linalg.norm(a.d.qpos[:2] - start), .035)
                end_heading = np.arctan2(a.d.xmat[x.trunk, 3], a.d.xmat[x.trunk, 0])
                error = end_heading - heading
                self.assertLess(abs(np.arctan2(np.sin(error), np.cos(error))), np.deg2rad(12))

    def test_nod_from_walk(self):
        a = self.a
        a.select('W')
        for _ in range(100):
            a.step()
        before = a.d.qpos.copy()
        a.select('1')
        np.testing.assert_array_equal(a.d.qpos, before)
        for _ in range(DURATION['1'] + 10):
            a.step()
            self.assertGreater(a.d.xmat[a.duck.trunk, 8], .9)
        self.assertEqual(a.key, 'S')

    def test_bear_shake(self):
        a = self.a
        x = a.duck
        feet = [a.m.body('ankle_' + side).id for side in ('left', 'right')]
        ball = a.m.body('ball').id
        for trial in range(10):
            with self.subTest(trial=trial):
                a.select('Z')
                start = a.d.qpos[:2].copy()
                heading = np.arctan2(a.d.xmat[x.trunk, 3], a.d.xmat[x.trunk, 0])
                lateral = np.array([-np.sin(heading), np.cos(heading)])
                sides, heights, head_yaw = [], [], []
                widths, neck_heights, head_heights = [], [], []
                lifted = set()
                preview = mj.MjData(a.m)
                for i in range(DURATION['Z'] + 10):
                    a.step()
                    self.assertTrue(np.isfinite(a.d.qpos).all())
                    self.assertGreater(a.d.xmat[x.trunk, 8], .96)
                    if i < DURATION['Z']:
                        self.assertEqual(a.key, 'Z')
                        self.assertIs(studio_pose(a, preview), a.d)
                    contact_bodies = a.m.geom_bodyid[a.d.contact.geom]
                    for first, second in contact_bodies:
                        if 0 in (first, second):
                            self.assertIn(max(first, second), feet + [ball])
                        else:
                            self.assertIn(ball, (first, second))
                    if BEAR_READY <= i < BEAR_END:
                        axes = a.d.xmat[x.trunk].reshape(3, 3)
                        widths.append((a.d.xpos[feet[0]] - a.d.xpos[feet[1]]) @ axes[:, 1])
                        neck = a.d.body('yaw_roll_motion').xpos - a.d.xpos[x.trunk]
                        neck_heights.append(neck @ axes[:, 2])
                        head_heights.append(a.d.body('jaw_soft').xpos[2])
                        lifted.update(foot for foot in feet if foot not in contact_bodies)
                    sides.append((a.d.qpos[:2] - start) @ lateral)
                    heights.append(a.d.qpos[2])
                    head_yaw.append(x.encoder()[7])
                self.assertEqual(lifted, set(feet))
                self.assertGreater(np.ptp(sides), .11)
                self.assertGreater(max(widths), .16)
                self.assertLess(np.ptp(neck_heights), .009)
                self.assertGreater(np.ptp(head_heights), .012)
                self.assertGreater(np.ptp(heights), .020)
                self.assertGreater(np.ptp(head_yaw), .7)
                self.assertEqual(a.key, 'S')
                self.assertGreater(a.d.xmat[x.trunk, 8], .99)
                self.assertLess(np.linalg.norm(a.d.qpos[:2] - start), .05)
                self.assertLess(np.linalg.norm(a.d.qvel[:2]), .05)
                end_heading = np.arctan2(a.d.xmat[x.trunk, 3], a.d.xmat[x.trunk, 0])
                error = end_heading - heading
                self.assertLess(abs(np.arctan2(np.sin(error), np.cos(error))), np.deg2rad(10))

    def test_bear_shake_from_walk(self):
        a = self.a
        a.select('W')
        for _ in range(100):
            a.step()
        before = a.d.qpos.copy()
        a.select('Z')
        np.testing.assert_array_equal(a.d.qpos, before)
        for _ in range(DURATION['Z'] + 10):
            a.step()
            self.assertGreater(a.d.xmat[a.duck.trunk, 8], .9)
        self.assertEqual(a.key, 'S')

    def test_sidestep(self):
        a = self.a
        for initial in 'SW':
            for key, sign in [('U', 1), ('I', -1)]:
                with self.subTest(initial=initial, key=key):
                    a.select('R')
                    a.select(initial)
                    for _ in range(100):
                        a.step()
                    a.select(key)
                    for _ in range(SETTLE - a.frame):
                        a.step()
                    start = a.d.qpos[:2].copy()
                    axes = a.d.xmat[a.duck.trunk].reshape(3, 3).copy()
                    feet = [a.m.body('ankle_left').id, a.m.body('ankle_right').id]
                    if sign < 0:
                        feet.reverse()
                    stance = a.d.xpos[feet].copy()
                    steps = []
                    airborne = 0
                    for _ in range(54):
                        a.step()
                        self.assertGreater(a.d.xmat[a.duck.trunk, 8], .97)
                        contacts = a.m.geom_bodyid[a.d.contact.geom]
                        if not np.isin(contacts, feet).any():
                            airborne += 1
                        steps.append((a.d.xpos[feet] - stance) @ axes)
                    lead, trail = np.array(steps[:26]).transpose(1, 0, 2)
                    self.assertGreaterEqual(airborne, 2)
                    if initial == 'S':
                        self.assertTrue(np.any((trail[:9, 0] < -.006) &
                                               (sign * trail[:9, 1] < -.007)))
                    self.assertTrue(np.isin(feet, contacts).all())
                    self.assertGreater(lead[:, 2].max(), .012)
                    self.assertGreater(sign * lead[-1, 1], .05)
                    self.assertGreater(lead[-1, 0], .015)
                    self.assertGreater((sign * (lead[:, 1] - trail[:, 1])).max(), .035)
                    self.assertEqual(a.key, 'S')
                    forward, lateral = (a.d.qpos[:2] - start) @ axes[:2, :2]
                    self.assertGreater(forward, .02)
                    self.assertGreater(sign * lateral, .04)
                    self.assertLess(np.linalg.norm(a.d.qvel[:2]), .05)

    def test_ball_and_recovery(self):
        a = self.a
        for key in 'FBN':
            a.select('R')
            for _ in range(75):
                a.step()
            a.select(key)
            vertical = []
            for _ in range(200):
                a.step()
                vertical.append(a.d.xmat[a.duck.trunk, 8])
            if key == 'F':
                self.assertLess(min(vertical), -.9)
            self.assertGreater(vertical[-1], .98)

    def test_run_up_and_score(self):
        a = self.a
        starts = {}
        a.select('Q')
        self.assertEqual(a.shot.lane, 0)
        for lane in (1, 0, -1):
            a.select_lane(lane)
            for key in 'QE':
                with self.subTest(lane=lane, key=key):
                    a.select(key)
                    self.assertIs(a.m, a.solo.m)
                    self.assertEqual(a.shot.lane, lane)
                    self.assertTrue(a.shot.visible())
                    to_ball = a.d.qpos[-7:-5] - a.d.qpos[:2]
                    facing = a.d.xmat[a.solo.duck.trunk, [0, 3]]
                    np.testing.assert_allclose(facing/np.linalg.norm(facing),
                                               to_ball/np.linalg.norm(to_ball), atol=1e-9)
                    self.assertEqual(a.shot.foot, 'left' if key == 'Q' else 'right')
                    starts[key] = a.d.qpos[:2].copy()
                    expected = {1: (0, -.125), 0: (-.125, .125), -1: (.125, 0)}[lane][key == 'E']
                    self.assertEqual(a.shot.target_y, expected)
                    phases = set()
                    contact = None
                    for tick in range(310):
                        a.step()
                        phases.add(a.shot.phase)
                        if a.shot.kick is None:
                            np.testing.assert_allclose(a.d.qpos[-7:-5], [BOX_X, lane*BOX_Y], atol=.0001)
                        if contact is None and a.shot.hit:
                            contact = tick
                        if a.shot.scored:
                            break
                    self.assertTrue({'寻找足球', '助跑', '射门', '进球！'} <= phases)
                    self.assertTrue(a.shot.hit and a.shot.scored)
                    self.assertLessEqual(tick - contact, 80)  # V2 has a longer shot path.
                    self.assertLess(contact, 195)
                    self.assertLess(abs(a.d.qpos[-6]-expected), .06)
            self.assertGreater(np.linalg.norm(starts['Q']-starts['E']), .08)
        a.select('S')
        self.assertIsNone(a.shot)

    def test_solo_version_and_restart(self):
        from scripts.duck_agent import Dribbler
        from scripts.duck_dribbler_v2 import DribblerV2
        from scripts.duck_match import Match

        legacy = Match(options(['--legacy-solo']))
        self.assertIsInstance(legacy.players[0], Dribbler)
        self.a.select('Y')
        game = self.a.solo
        player = game.players[0]
        self.assertIsInstance(player, DribblerV2)
        player.restart_requested = True
        self.a.step()
        self.assertGreater(game.break_time, 0)
        for _ in range(game.break_time):
            self.a.step()
        self.assertEqual(game.round, 2)
        self.assertFalse(game.players[0].restart_requested)

    def test_manual_routes(self):
        self.a.select('Y')
        game = self.a.solo
        game.clock = 123
        game.score[0] = 2
        for lane in (1, 0, -1):
            game.kickoff(lane)
            self.assertEqual(game.players[0].lane, lane)
            self.assertEqual((game.clock, game.score[0]), (123, 2))
            self.assertEqual(np.sign(game.d.qpos[6]), lane)

    def test_match_rules(self):
        a = self.a
        a.select('Y')
        game = a.solo
        self.assertEqual(a.m.nu, 14)
        for direction in (1, -1):
            game.kickoff()
            a.d.qpos[-7:-4] = [direction*(END+BALL-.001), 0, .04]
            a.d.qvel[-6] = direction
            a.step()
            self.assertGreater(game.break_time, 0)
            a.step()
        self.assertEqual(game.score, [1, 1])
        for sign in (-1, 1):
            for axis, position in [(0, [sign*(END-.07), .4, BALL]),
                                   (0, [sign*(END-.07), 0, .4]),
                                   (1, [0, sign*(SIDE-.07), BALL])]:
                game.kickoff()
                a.d.qpos[-7:-4] = position
                a.d.qvel[-6+axis] = 1.5*sign
                for _ in range(5):
                    a.step()
                self.assertLess(sign*a.d.qvel[-6+axis], -.1)
                self.assertEqual(game.score, [1, 1])
                self.assertEqual(game.break_time, 0)
                self.assertEqual(game.age, 5)
        game.kickoff()
        game.clock = 1
        a.select('P')
        a.step()
        self.assertEqual(game.clock, 1)
        a.select('P')
        a.step()
        self.assertEqual(game.event, '训练结束 · 进球 1')
        a.select('Y')
        self.assertEqual(game.score, [0, 0])
        self.assertEqual(game.round, 1)
        a.select('S')
        self.assertIs(a.m, a.duck.m)

    def test_invisible_walls_and_ball_drag(self):
        a = self.a
        a.select('Y')
        walls = a.m.geom_priority == 1
        self.assertTrue(walls.any())
        self.assertTrue(np.all(a.m.geom_rgba[walls, 3] == 0))
        a.d.qpos[-6] = .5
        a.d.qvel[-6] = 1.
        a.d.qvel[-2] = 1. / BALL
        mj.mj_step(a.m, a.d, nstep=round(1 / a.m.opt.timestep))
        self.assertTrue(.45 < a.d.qvel[-6] < .8)

    @unittest.skipUnless(os.getenv("DUCK_RENDER_TESTS"), "requires graphics context")
    def test_solo_visual_routes(self):
        from scripts.duck_vision import sample, W, H
        a = self.a
        g = a.solo
        g.routes = Mock()
        with mj.Renderer(g.m, height=H, width=W) as renderer:
            def render(cam):
                renderer.update_scene(g.d, camera=cam)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                return renderer.render().copy()

            for lane, ball_shift in ((0, 0.), (1, 0.), (-1, 0.),
                                     (-1, -.012), (-1, .012)):
                g.routes.choice.return_value = lane
                a.select('Y')
                self.assertEqual(len(g.players), 1)
                np.testing.assert_allclose(g.d.qpos[-7:-5], 0.)
                g.d.qpos[-6] += ball_shift
                mj.mj_forward(g.m, g.d)
                lateral = []
                peak_speed = 0.
                player = g.players[0]
                anchor = np.zeros(2)
                last_move = None
                for i in range(1600):
                    if g.age % 5 == 0:
                        sample(g, render)
                    # Ground truth is used only to evaluate the controller.
                    x, y = g.d.qpos[-7:-5]
                    if np.linalg.norm(anchor - [x, y]) > .025:
                        anchor[:] = x, y
                        last_move = i
                    if last_move is not None:
                        # Includes at most one short back-off during the turn.
                        self.assertLess(i-last_move, 125, (lane, i))
                    if .4 < x < .75:
                        lateral.append(y)
                    a.step()
                    self.assertGreater(g.d.xmat[g.duck.trunk, 8], .65)
                    if player.kick or g.break_time:
                        break
                self.assertTrue(player.kick, lane)
                self.assertLess(abs(x-BOX_X), .20, (lane, x, y))

                offset = np.mean(lateral)
                if lane:
                    self.assertTrue(.1 < lane*offset < BOX_Y, (lane, offset))
                    self.assertTrue(.1 < lane*y < BOX_Y, (lane, x, y))
                else:
                    self.assertLess(abs(y), .1)
                    self.assertLess(abs(offset), .1)

                # Keep running the same camera/physics loop through the goal line.
                substep = g.duck.substep
                foot = g.m.geom(player.foot.removeprefix('kick_') + '_foot_collision').id
                football = g.m.geom('football').id
                hit = False

                def check_contact(target):
                    nonlocal hit, peak_speed
                    substep(target)
                    peak_speed = max(peak_speed, np.linalg.norm(g.d.qvel[-6:-4]))
                    hit |= any(foot in c.geom and football in c.geom for c in g.d.contact)

                with patch.object(g.duck, 'substep', check_contact):
                    for _ in range(125):  # Allow longer flight across the expanded box.
                        if g.break_time:
                            break
                        if g.age % 5 == 0:
                            sample(g, render)
                        a.step()
                        self.assertGreater(g.d.xmat[g.duck.trunk, 8], .65)
                self.assertTrue(hit, (lane, player.foot))
                self.assertGreater(peak_speed, .8)
                self.assertEqual(g.score, [1, 0], (lane, g.d.qpos[-7:-4]))
                if lane == -1:
                    # Avoid counting a shot that barely clears the near post.
                    self.assertLess(abs(g.d.qpos[-6]), .14, (ball_shift, g.d.qpos[-7:-4]))

    def test_finish_locks_foot_and_requires_recent_ball(self):
        from scripts.duck_agent import Dribbler
        player = Dribbler(0)
        track = player.track
        player.age = track.seen = track.goal_seen = 50
        player.line_gap = .03
        track.goal = np.array([.58, 0.])
        track.position = np.array([.12, .03])
        self.assertEqual(player.decide()[0], 'walk')
        self.assertEqual(player.strike_side, 1)
        # Crossing the centreline during a stride must not swap the selected foot.
        track.position[:] = [.085, -.025]
        self.assertEqual(player.decide()[0], 'walk')
        self.assertEqual(player.strike_side, 1)
        track.position[:] = [.085, .04]
        player.age += 6
        self.assertEqual(player.decide()[0], 'walk')
        track.seen = player.age
        self.assertEqual(player.decide()[0], 'kick_left')

    def test_finish_recovery_and_centre_stripe(self):
        from scripts.duck_agent import Dribbler
        player = Dribbler(0)
        track = player.track
        track.position = np.array([.10, .0])
        track.goal = np.array([1.6, .0])
        player.age = track.seen = track.goal_seen = 16
        player.decide()
        player.line_gap = .01
        player.age = track.seen = 30
        self.assertEqual(player.decide()[0], 'walk')
        self.assertFalse(player.preparing)

        track.goal = np.array([.6, .0])
        for tick in range(400, 481):
            player.age = track.seen = track.goal_seen = tick
            action, cmd = player.decide()
            self.assertEqual(action, 'walk')
        self.assertLess(cmd[0], 0.)
        self.assertIsNone(player.strike_side)

    def test_follow_loose_ball_before_turning(self):
        from scripts.duck_agent import Dribbler
        for lane in (-1, 1):
            player = Dribbler(lane)
            track = player.track
            player.age = track.seen = track.goal_seen = 50
            track.goal = np.array([1.5, 0.])
            track.position = np.array([.28, 0.])
            _, chase = player.decide()
            self.assertGreater(chase[0], 0.)
            np.testing.assert_allclose(chase[1:], 0.)
            # A ball moving away is still loose inside the transition band.
            def observe(x):
                track.position = np.array([x, 0.])
                track.seen = player.age

            track.update = Mock(side_effect=lambda rgb, *_: observe(rgb))
            observe(.08)
            player.image(.15)
            self.assertTrue(player.released)
            self.assertEqual(player.decide()[1][2], 0.)
            player.image(.10)
            self.assertFalse(player.released)
            self.assertGreater(lane*player.decide()[1][2], 0.)

    def test_shot_preparation(self):
        from scripts.duck_agent import Dribbler
        from scripts.duck_vision import BOX_DEPTH
        for lane in (-1, 1):
            player = Dribbler(lane)
            player.attack = np.array([1., 0.])
            player.age = player.track.seen = player.track.goal_seen = 50
            player.track.position = np.array([.10, 0.])
            player.track.goal = np.array([.10+BOX_DEPTH+.20, -lane*BOX_Y])
            player.line_gap = .20
            action, turning = player.decide()
            self.assertEqual(action, 'walk')
            self.assertTrue(player.preparing)
            self.assertFalse(player.at_line)
            self.assertLess(lane*turning[2], 0)
            self.assertLess(turning[0], player.speed_limit)
            player.released = True
            _, chase = player.decide()
            self.assertEqual(chase[2], 0.)
            self.assertLessEqual(chase[0], .20)
            player.line_gap = .08
            self.assertLess(player.decide()[1][0], chase[0])

    def test_visual_penalty_line(self):
        from scripts.duck_vision import penalty_line_gap
        image = np.zeros((144, 192, 3), dtype=np.uint8)
        pose = np.r_[[0, 0, .3], np.eye(3).ravel()]
        args = pose, np.array([1., 0.]), np.array([.20+BOX_DEPTH, 0.]), np.array([.12, 0.])
        self.assertIsNone(penalty_line_gap(image, *args))
        image[12:132, 143:145] = 230
        self.assertAlmostEqual(penalty_line_gap(image, *args), .08, places=3)

    def test_close_ball_recovery(self):
        from scripts.duck_agent import Dribbler
        player = Dribbler(0)
        track = player.track
        track.position = np.array([.09, .01])
        track.goal = np.array([1.+BOX_DEPTH-.484, .01])
        for tick in range(20, 101):
            player.age = track.seen = track.goal_seen = tick
            action, cmd = player.decide()
            self.assertEqual(action, 'walk')
            if 75 <= tick < 97:
                self.assertLess(cmd[0], 0)
            else:
                self.assertGreater(cmd[0], .2)


    def test_solo_sensors(self):
        a = self.a
        a.select('Y')
        g = a.solo
        agent = g.players[0]
        agent.age = 50
        agent.track.position = np.array([.32, .03])
        agent.track.goal = np.array([1., -.05])
        agent.track.seen = agent.track.goal_seen = 50
        observations = []

        def spy(obs):
            observations.append(obs.copy())
            return np.zeros(14)

        g.player(0, {'walk': spy})
        # Replay both the head and twist rate limiters.
        agent.cmd.fill(0.)
        agent.pitch = 0.
        agent.age = 50
        # Deliberately corrupt all world references without changing local inputs.
        g.d.qpos[-7:-5] = [-1., .8]
        g.d.qpos[:7] = [.7, -.4, .2, 0., 0., 0., 1.]
        g.d.xpos[:] = np.nan
        g.d.xmat[:] = np.nan
        g.d.cam_xpos[:] = np.nan
        g.d.cam_xmat[:] = np.nan
        g.player(0, {'walk': spy})
        np.testing.assert_allclose(observations[0], observations[1], atol=1e-9)
        self.assertGreater(observations[0][48], 0)
        a.select('V')
        self.assertFalse(g.show_cameras)
        agent.age += 41
        g.player(0, {'walk': spy})
        self.assertEqual(observations[-1][48], 0)
        self.assertNotEqual(observations[-1][50], 0)

    def test_goal_required_and_turn_compensation(self):
        from scripts.duck_agent import Dribbler
        player = Dribbler(0)
        player.age = 20
        track = player.track
        track.position = np.array([.09, .04])
        track.seen = 20
        self.assertEqual(player.decide()[0], 'walk')
        track.goal = np.array([1., 0.])
        track.goal_seen = 20
        self.assertEqual(player.decide()[0], 'walk')
        track.goal = np.array([.43, 0.])
        player.line_gap = .02
        self.assertEqual(player.decide()[0], 'kick_left')
        track.advance(np.array([[0., 1.], [-1., 0.]]), np.zeros(2))
        np.testing.assert_allclose(track.position, [.04, -.09])
        np.testing.assert_allclose(track.goal, [0., -.43])
        self.assertIsNone(track.goal_estimate(146))

    def test_ball_pixels(self):
        from scripts.duck_vision import detect, project
        image = np.zeros((144, 192, 3), dtype=np.uint8)
        image[:] = [30, 110, 75]
        self.assertNotIn(1, detect(image))
        image[65:79, 89:103] = [245, 112, 6]
        box, _ = detect(image)[1]
        pose = np.r_[[0, 0, .25], np.eye(3).ravel()]
        np.testing.assert_allclose(project(box, pose), [0., 0.])

    def test_legacy_head_pitch_tracks_local_ball(self):
        from scripts.duck_agent import Dribbler
        player = Dribbler(0)
        track = player.track
        player.age = track.seen = track.goal_seen = 50
        track.position = np.array([.18, .03])
        for _ in range(15):
            player.look('walk')
        self.assertAlmostEqual(player.pitch, .36)
        track.position[0] = .27
        self.assertAlmostEqual(player.look('walk'), .36)
        track.goal_seen = -25
        for _ in range(20):
            player.look('walk')
        self.assertAlmostEqual(player.pitch, -.16)
        track.goal_seen = player.age
        track.position[0] = .5
        self.assertLess(player.look('walk'), 0)
        self.assertEqual(player.look('kick_left'), 0)
        self.assertEqual(player.look('kick_right'), 0)
