"""CPU checks for the HD1910 dribbling teacher."""

import math
import unittest
from types import SimpleNamespace as NS

import torch
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.tasks import mdp

TASK = "Mjlab-Dribble-Flat-MicroDuck-HD1910"


class DribbleTests(unittest.TestCase):
    def test_config(self):
        for play in (False, True):
            cfg = load_env_cfg(TASK, play=play)
            robot = cfg.scene.entities["robot"]
            self.assertEqual(robot.spec_fn().compile().nu, 14)
            self.assertIn("1910_m6.json", robot.articulation.actuators[0].json_path)
            self.assertEqual(list(cfg.observations["actor"].terms)[-3:],
                             ["command", "head_command", "body_command"])
            self.assertNotIn("support_foot_grounded", cfg.rewards)
            self.assertNotIn("pose_stand_legs", cfg.rewards)
            self.assertGreater(cfg.rewards["ball_tracking"].weight, 0)
            self.assertLess(cfg.rewards["action_rate_l2"].weight, 0)
            self.assertIn("ball_lost", cfg.terminations)
        self.assertIsNone(load_rl_cfg(TASK).algorithm.symmetry_cfg)
        self.assertIn("support_foot_grounded", load_env_cfg("Mjlab-BallKick-Flat-MicroDuck").rewards)

    def test_pitch_physics(self):
        cfg = load_env_cfg(TASK)
        cfg.scene.num_envs = 1
        model = Scene(cfg.scene, device="cpu").compile()
        self.assertAlmostEqual(model.body("ball/ball").inertia[0], .4 * .015 * .035**2, places=10)
        ball_id = model.geom("ball/ball_geom").id
        turf_id = model.geom("terrain").id
        pairs = [i for i in range(model.npair)
                 if {model.pair_geom1[i], model.pair_geom2[i]} == {ball_id, turf_id}]
        self.assertEqual(len(pairs), 1)
        self.assertEqual(model.pair_dim[pairs[0]], 6)
        self.assertAlmostEqual(model.pair_friction[pairs[0], 3], .0021)

    def setUp(self):
        self.robot = NS(root_link_pos_w=torch.tensor([[0., 0., .115]]),
                        root_link_lin_vel_w=torch.tensor([[.2, 0., 0.]]),
                        root_link_quat_w=torch.tensor([[1., 0., 0., 0.]]))
        self.ball = NS(root_link_pos_w=torch.tensor([[.11, 0., .035]]),
                       root_link_lin_vel_w=torch.tensor([[.2, 0., 0.]]))

        class Scene(dict):
            terrain = NS(env_origins=torch.zeros(1, 3))

        self.cmd = torch.tensor([[.2, 0.]])
        self.env = NS(scene=Scene(robot=NS(data=self.robot), ball=NS(data=self.ball)),
                      command_manager=NS(get_command=lambda name: self.cmd),
                      _ball_kick_dir_w=torch.tensor([[1., 0.]]))

    def test_tracking(self):
        self.assertAlmostEqual(mdp.dribble_tracking(self.env).item(), 1.)
        for vx, vy in ((0., 0.), (-.2, 0.), (0., .2), (.6, 0.)):
            self.ball.root_link_lin_vel_w[0, :2] = torch.tensor([vx, vy])
            self.assertLessEqual(mdp.dribble_tracking(self.env).item(), 0.)

    def test_moving_control_requires_forward_motion_and_ball_in_reach(self):
        control = mdp.dribble_moving_control
        self.assertEqual(control(self.env).item(), 1.)
        for vx, vy in ((0., 0.), (-.2, 0.), (0., .2)):
            self.robot.root_link_lin_vel_w[0, :2] = torch.tensor([vx, vy])
            self.assertEqual(control(self.env).item(), 0.)
            self.assertEqual(mdp.dribble_moving_tracking(self.env).item(), 0.)
        self.robot.root_link_lin_vel_w[0, 0] = .2
        for point in ((-.2, 0., .035), (.11, .2, .035), (.3, 0., .035), (.11, 0., .2)):
            self.ball.root_link_pos_w[0] = torch.tensor(point)
            self.assertEqual(control(self.env).item(), 0.)
        self.ball.root_link_pos_w[0] = torch.tensor([.11, 0., .035])
        self.ball.root_link_lin_vel_w[0, 0] = 0.
        self.assertEqual(mdp.dribble_moving_tracking(self.env).item(), 0.)

    def test_control(self):
        self.assertFalse(mdp.dribble_lost(self.env, .65).item())
        for x, z in ((.11, .2), (-.2, .035), (.7, .035)):
            self.ball.root_link_pos_w[0] = torch.tensor([x, 0., z])
            self.assertLess(mdp.dribble_tracking(self.env).item(), .01)
        self.assertTrue(mdp.dribble_lost(self.env, .65).item())

    def test_turn_does_not_change_world_target(self):
        self.robot.root_link_quat_w[:] = torch.tensor([[.5**.5, 0., 0., .5**.5]])
        torch.testing.assert_close(mdp.dribble_command(self.env), torch.tensor([[0., -.2, 0.]]))
        self.assertEqual(mdp.dribble_ball_state(self.env).shape, (1, 6))
        self.cmd[0, 1] = math.pi / 2
        torch.testing.assert_close(mdp.dribble_command(self.env), torch.tensor([[.2, 0., 0.]]))
