"""CPU PPO pilot. The saved ONNX is a correction only, see eval_dribble.py --walk."""
import argparse
import json
import torch
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from mjlab_microduck.tasks.mdp import dribble_shot, dribble_effort
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml

from dribble_walk import DribbleWalk
from eval_dribble import TASK, configure_drill, set_drill


class ResidualEnv(RslRlVecEnvWrapper):
    def __init__(self, env):
        self.gait = DribbleWalk()
        super().__init__(env)

    def get_observations(self):
        obs = super().get_observations()
        self.current = obs["actor"]
        return obs

    def reset(self):
        obs, extras = super().reset()
        self.current = obs["actor"]
        return obs, extras

    def step(self, actions):
        obs, reward, dones, extras = super().step(self.gait(self.current, actions))
        if getattr(self, "monitor", False):
            force = self.env.scene["foot_ball"].data.force_history
            self.touched |= force.norm(dim=-1).amax(dim=(1, 2)) > .001
            done = dones.bool()
            if done.any():
                falls = self.env.termination_manager.get_term("fell_over")
                print("EPISODES", int(done.sum()), int((done & self.touched).sum()), int((done & falls).sum()))
                self.touched[done] = False
        self.current = obs["actor"]
        return obs, reward, dones, extras


def train(count, iterations, follow=False, resume=None, studio=None):
    cfg = load_env_cfg(TASK)
    agent = load_rl_cfg(TASK)
    cfg.scene.num_envs = count
    cfg.seed = agent.seed
    agent.experiment_name = "microduck_hd1910_residual"
    agent.run_name = "walk_correction"
    agent.actor.distribution_cfg["init_std"] = .35
    agent.algorithm.learning_rate = .0003
    if follow:
        cfg.episode_length_s = 4.
        agent.run_name = "short_dribble_teacher"
        agent.algorithm.entropy_coef = .002
    agent.save_interval = 25
    agent.max_iterations = iterations
    if studio:
        params = json.loads(studio.read_text())
        configure_drill(cfg, params["drill"])
        agent.run_name = "moving_control_teacher"
        agent.algorithm.entropy_coef = .002
        cfg.scene.sensors += (ContactSensorCfg(
            name="foot_ball",
            primary=ContactMatch(mode="geom", entity="robot", pattern="(left|right)_foot_collision"),
            secondary=ContactMatch(mode="geom", entity="ball", pattern="ball_geom"),
            fields=("force",), history_length=cfg.decimation,
        ),)
        cfg.episode_length_s = params.get("trainSeconds", cfg.episode_length_s)
        agent.algorithm.learning_rate = params["lr"]
        agent.save_interval = params["interval"]
        for name in ("ball_tracking", "ball_control", "upright"):
            cfg.rewards[name].weight = params[name]
        cfg.rewards["effort"] = RewardTermCfg(func=dribble_effort, weight=-params["effort"])
        if params["drill"] != "dribble":
            cfg.rewards["shot"] = RewardTermCfg(func=dribble_shot, weight=params["shot"])
        log = studio.parent
    else:
        log = Path("logs/rsl_rl") / agent.experiment_name / datetime.now().strftime("%Y%m%d_%H%M%S")
        log.mkdir(parents=True)
    print("Correction only:", log)
    dump_yaml(log / "params/env.yaml", asdict(cfg))
    dump_yaml(log / "params/agent.yaml", asdict(agent))
    env = ResidualEnv(ManagerBasedRlEnv(cfg, device="cpu"))
    if studio:
        set_drill(env.env, params["drill"])
        env.monitor = True
        env.touched = torch.zeros(count, dtype=torch.bool)
    try:
        runner = load_runner_cls(TASK)(env, asdict(agent), str(log), "cpu")
        if resume:
            runner.load(str(resume), map_location="cpu")
            runner.current_learning_iteration += 1
            if studio:
                for group in runner.alg.optimizer.param_groups:
                    group["lr"] = agent.algorithm.learning_rate
            (log / "parent.txt").write_text(str(resume.resolve()))
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=not studio)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--follow", action="store_true", help="Use the 4-second short dribbling preset")
    parser.add_argument("--resume", type=Path, help="Local residual PPO checkpoint")
    parser.add_argument("--studio", type=Path, help="Local teacher console job settings")
    train(**vars(parser.parse_args()))
