"""Motion Studio playback of the HD1910 residual dribbling teacher."""
from pathlib import Path

import mujoco as mj
import numpy as np

MODEL = Path(__file__).parent / 'models' / 'dribble_residual.onnx'
SCALE = .83
MAX_DELTA = .06


def walk_input(obs):
    """Convert the teacher's 61 inputs to the frozen walking policy's contract."""
    walk = obs.copy()
    walk[..., 34:48] /= SCALE
    walk[..., 48] = np.clip(obs[..., 48], 0, .25)
    walk[..., 49] = np.clip(obs[..., 49], -.10, .10)
    walk[..., 50:] = 0
    return walk


class DribbleDemo:
    # Speed (m/s), direction (degrees), and lateral ball offset (m).
    trials = ((.18, 0, 0.), (.20, 20, .025), (.20, -20, -.025))

    def __init__(self, duck, walk, residual, drill="dribble", seconds=3):
        self.drill = drill
        self.trial_steps = round(seconds / .02)
        self.duck, self.walk, self.residual = duck, walk, residual
        self.start(0)

    def start(self, trial):
        self.trial, self.age = trial, 0
        x = self.duck
        x.reset()
        speed, angle, offset = self.trials[trial]
        theta = np.radians(angle)
        self.velocity = speed * np.array([np.cos(theta), np.sin(theta), 0.])
        x.d.qpos[:2] = [-.12, 0.]
        x.d.qpos[-7:-5] = [0., offset]
        mj.mj_forward(x.m, x.d)
        self.label = f'模型运球 · {angle:+d}° · {speed*100:.0f} 厘米/秒'

    def step(self):
        x = self.duck
        d = x.d
        if self.age >= self.trial_steps or d.xmat[x.trunk, 8] < .65 or np.linalg.norm(d.qpos[-7:-5] - d.qpos[:2]) > .65:
            self.start((self.trial + 1) % len(self.trials))
        if self.drill == "shot" or (self.drill == "combined" and self.age >= 75):
            self.velocity = .8 * self.velocity / np.linalg.norm(self.velocity)
            self.label = "定向射门 · 目标 80 厘米/秒"
        rotation = d.xmat[x.trunk].reshape(3, 3)
        obs = x.observe(self.velocity @ rotation)
        obs[55:58] = (d.qpos[-7:-4] - d.qpos[:3]) @ rotation
        obs[58:61] = d.qvel[-6:-3] @ rotation
        x.last = SCALE * self.walk(walk_input(obs)) + MAX_DELTA * np.tanh(self.residual(obs))
        target = x.home + x.last
        for _ in range(4):
            x.substep(target)
        self.age += 1
