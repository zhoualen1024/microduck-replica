"""Evaluate one teacher ONNX per process, preserving identical seeded starts."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks.mdp import dribble_moving_control, dribble_target_w, dribble_tracking

TASK = "Mjlab-Dribble-Flat-MicroDuck-HD1910"


def configure_drill(cfg, drill):
    if drill != "dribble":
        cfg.commands["twist"].resampling_time_range = (6., 8.)
        cfg.terminations["ball_lost"].params["radius"] = 3.


def set_drill(env, drill):
    env.dribble_shot_step = {"dribble": None, "shot": 0, "combined": 75}[drill]


def evaluate(model, output, count=16, seed=71, steps=150, walk=False, drill="dribble"):
    cfg = load_env_cfg(TASK, play=True)
    configure_drill(cfg, drill)
    # Let evaluation end on its observation horizon without a timeout reset.
    cfg.episode_length_s = max(cfg.episode_length_s, (steps + 1) * cfg.decimation * cfg.sim.mujoco.timestep)
    cfg.seed = seed
    cfg.scene.num_envs = count
    cfg.scene.sensors += (ContactSensorCfg(
        name="foot_ball",
        primary=ContactMatch(mode="geom", entity="robot", pattern="(left|right)_foot_collision"),
        secondary=ContactMatch(mode="geom", entity="ball", pattern="ball_geom"),
        fields=("force",), history_length=cfg.decimation,
    ),)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    if walk:
        from dribble_walk import DribbleWalk
        gait = DribbleWalk()
    policy = None if walk and str(model) == "base" else ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    env = ManagerBasedRlEnv(cfg, device="cpu")
    set_drill(env, drill)
    try:
        obs, _ = env.reset(seed=seed)
        alive = torch.ones(count, dtype=torch.bool)
        touches = torch.zeros(count, dtype=torch.int)
        last_touch = torch.full((count,), -100)
        progress = torch.zeros(count)
        controlled_progress = torch.zeros(count)
        tracking = torch.zeros(count)
        duration = torch.zeros(count)
        frames, commands = [], []
        shots = torch.zeros_like(alive)
        for step in range(steps):
            frames.append(env.sim.data.qpos.clone())
            target = dribble_target_w(env)
            commands.append(target)
            pos = env.scene["ball"].data.root_link_pos_w[:, :2].clone()
            tracking += alive * dribble_tracking(env) / steps
            controlled = dribble_moving_control(env) >= .5
            action = None
            if policy is not None:
                name = policy.get_inputs()[0].name
                rows = [policy.run(None, {name: row[None]})[0] for row in obs["actor"].numpy()]
                action = torch.from_numpy(np.concatenate(rows))
            if walk:
                action = gait(obs["actor"], action)
            if not torch.isfinite(action).all():
                raise ValueError("Non-finite action")
            obs, _, terminated, truncated, _ = env.step(action)
            # Exclude auto-reset frames and all subsequent episodes.
            alive &= ~(terminated | truncated)
            duration += alive * env.step_dt
            delta = env.scene["ball"].data.root_link_pos_w[:, :2] - pos
            if drill != "dribble":
                velocity = env.scene["ball"].data.root_link_lin_vel_w[:, :2]
                shots |= alive & (target.norm(dim=-1) > .5) & ((velocity - target).norm(dim=-1) < .32)
            advance = alive * (delta * torch.nn.functional.normalize(target)).sum(-1)
            progress += advance
            controlled_progress += advance * controlled * (dribble_moving_control(env) >= .5)
            forces = env.scene["foot_ball"].data.force_history
            contact = alive & (forces.norm(dim=-1).amax(dim=(1, 2)) > 0.001)
            touches += contact & (step - last_touch > 5)
            last_touch[contact] = step
            if not alive.any():
                break
        frames.append(env.sim.data.qpos.clone())
        np.savez_compressed(output, qpos=torch.stack(frames).numpy(), tracking=tracking.numpy(), shots=shots.numpy(),
                            commands=torch.stack(commands).numpy(), dt=env.step_dt,
                            duration=duration.numpy(), progress=progress.numpy(), touches=touches.numpy(),
                            controlled_progress=controlled_progress.numpy())
        print(f"tracking {tracking.mean():.5f}, {count} starts, {steps * env.step_dt:.1f}s horizon")
        print(f"mean time {duration.mean():.3f}s, survived {alive.sum()}, "
              f"foot contact {(touches > 0).sum()}, repeat {(touches > 1).sum()}, "
              f"mean signed progress {progress.mean() * 100:.2f} cm")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--walk", action="store_true", help="Compose residual with walk, or pass base for walk alone")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--drill", choices=("dribble", "shot", "combined"), default="dribble")
    evaluate(**vars(parser.parse_args()))
