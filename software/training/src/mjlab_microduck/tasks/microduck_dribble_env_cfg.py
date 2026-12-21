"""HD1910 directed dribbling teacher with privileged ball state."""

import math
from copy import deepcopy
from dataclasses import replace

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg

from . import mdp
from .microduck_ball_kick_env_cfg import MicroduckBallKickRlCfg, make_microduck_ball_kick_env_cfg
from .microduck_hd1910_env_cfg import with_hd1910_actuators

SPEED_RANGE = (0.10, 0.25)
MAX_ANGLE = math.radians(40)


def _match_turf(spec: mujoco.MjSpec) -> None:
    # duck_match uses MuJoCo's solid sphere inertia, BallKick a hollow shell.
    ball = spec.body("ball/ball")
    inertia = 0.4 * ball.mass * spec.geom("ball/ball_geom").size[0] ** 2
    ball.inertia = [inertia] * 3
    # Same rolling resistance as scripts/duck_match.py, only on turf contacts.
    spec.add_pair(geomname1="terrain", geomname2="ball/ball_geom", condim=6,
                  friction=[1.0, 1.0, 0.005, 0.0021, 0.0021])


def make_microduck_dribble_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = with_hd1910_actuators(make_microduck_ball_kick_env_cfg(play=play))
    cfg.episode_length_s = 10.0
    cfg.scene.spec_fn = _match_turf
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "support_foot_ground_contact")
    cfg.events["reset_ball"].params.update(offset=(0.12, 0.0), noise_xy=0.035)
    cfg.commands["twist"] = mdp.UniformPoseCommandCfg(
        resampling_time_range=(2.0, 4.0),
        ranges=(SPEED_RANGE, (-MAX_ANGLE, MAX_ANGLE)),
    )
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        terms["command"] = ObservationTermCfg(func=mdp.dribble_command)
    # Teacher uses the six body slots for ball position and velocity.
    # Critic already has both terms appended by BallKick.
    cfg.observations["actor"].terms["body_command"] = ObservationTermCfg(func=mdp.dribble_ball_state)

    for name in ("ball_forward_velocity", "ball_speed_overshoot", "support_foot_grounded", "pose_stand_legs"):
        del cfg.rewards[name]
    cfg.rewards["ball_tracking"] = RewardTermCfg(func=mdp.dribble_moving_tracking, weight=9.0)
    cfg.rewards["ball_control"] = RewardTermCfg(func=mdp.dribble_moving_control, weight=5.0)
    cfg.terminations["ball_lost"] = TerminationTermCfg(func=mdp.dribble_lost, params={"radius": 0.65})
    return cfg


MicroduckDribbleRlCfg = replace(
    deepcopy(MicroduckBallKickRlCfg),
    experiment_name="microduck_hd1910_dribble",
    run_name="directed_teacher",
    logger="tensorboard",
)
