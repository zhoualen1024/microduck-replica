"""Interactive motion library for the CPU simulator."""
import hashlib
import json
import sys
import tarfile
import time
import zipfile
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

if __package__:
    from .motion_panel import (ACTION_GROUPS, WIDTH, hit, make_panel, panel_buttons, ui_scale,
                               soccer_overlay_layout, route_hit, route_strip, camera_card)
    from .duck_vision import sample, detect, W, H
    from .duck_dribble import DribbleDemo, MODEL as DRIBBLE_MODEL
    from .duck_match import Match
    from .duck_duel import Duel
    from .duck_mouth import MOUTH_CLOSED, MOUTH_OPEN, add_physical_mouth
    from .duck_soccer import Shot
    from .hd1910_sim import CATALOG, CROUCH, ROBOT, ROOT, Duck, options
else:
    from motion_panel import (ACTION_GROUPS, WIDTH, hit, make_panel, panel_buttons, ui_scale,
                              soccer_overlay_layout, route_hit, route_strip, camera_card)
    from duck_vision import sample, detect, W, H
    from duck_dribble import DribbleDemo, MODEL as DRIBBLE_MODEL
    from duck_match import Match
    from duck_duel import Duel
    from duck_mouth import MOUTH_CLOSED, MOUTH_OPEN, add_physical_mouth
    from duck_soccer import Shot
    from hd1910_sim import CATALOG, CROUCH, ROBOT, ROOT, Duck, options

ACTIONS = {
    'S': '站立', 'W': '前进', 'C': '深蹲', 'X': '坐下起身',
    'U': '左闪身步', 'I': '右闪身步',
    'J': '向前跳跃', 'F': '前滚翻', 'Q': '左脚射门', 'E': '右脚射门',
    'G': '低头捡取', 'T': '抖一抖', 'H': '倒立', 'B': '前倾恢复',
    'N': '后倾恢复', 'L': '轮滑前进', 'K': '轮滑旋转', 'D': '轮滑下蹲',
    'Y': '单人运球射门', '2': '双人斗牛 (1v1)', 'M': '强化学习运球', 'A': '全部演示', 'P': '暂停', 'R': '重置',
    'O': '浪子踢球', 'Z': '狗熊哆嗦毛', '1': '摇头晃脑',
}

ACTION_TAB = {key: tab for tab, keys in ACTION_GROUPS.items() for key in keys}


# Leg targets in radians at 50 Hz, expressed with left-leg signs for both
# legs. Each row ends at the given frame (exclusive). The right servos
# have reversed axes. The head keeps its last standing target.
SETTLE = 16
SIDESTEP = {'U': 1, 'I': -1}
SPRING_STEP = (
    (4, (-0.07, 0.2, -0.75, 0.77, 0.78), (-0.17, 0.01, 0.24, 0.68, 0.37)),  # load
    (10, (-0.11, -0.3, -0.12, -0.78, 0.56), (0.15, 0.28, -0.27, -0.95, 1.04)),  # push off
    (13, (0.16, 0.23, -0.89, 0.83, 0.52), (0.03, 0.35, 0.3, -0.33, -0.1)),  # split
    (16, (0.02, 0.35, -1.05, 0.6, 0.76), (0.16, 0.36, -0.0, -0.72, 0.3)),  # land
)
# Right-foot dance kick. Absolute servo targets (radians) in actuator order.
# Interpolate the weight transfer, hold on the left leg, then snap upright.
KICK_PREP = (
    (0.0, -0.09, -0.19, 0.55, 0.85, 0.15, 0.41, 0.0, 0.0, 0.0, 0.09, 0.19, -0.55, -0.85),
    (0.07, 0.149, -0.402, 0.809, 0.924, 0.134, 0.752, -0.034, -0.056, -0.027, 0.041, 0.094, -0.572, -0.948),
    (0.034, 0.083, -0.069, 0.688, 0.991, 0.196, 0.469, 0.103, -0.051, -0.003, -0.045, -0.158, -0.459, -1.571),
    (-0.43, 0.229, -0.0, 0.814, 0.998, 0.21, 0.499, 0.364, 0.047, 0.16, 0.14, -0.301, -0.602, -1.319),
    (-0.37, 0.384, -0.033, 0.907, 1.033, 0.185, 0.558, 1.541, 0.281, 0.338, 0.343, 0.002, -0.72, -1.181),
    (-0.38, 0.381, -0.071, 0.908, 1.006, 0.245, 0.556, 1.587, 0.279, 0.338, 0.384, -0.051, -0.821, -1.128),
)
# Keep the weight on the left foot until the right leg has folded back.
KICK_SWING = (
    (-0.433, 0.337, -0.07, 0.751, 0.895, 0.434, 0.48, 1.845, 0.107, 0.129, 0.343, 0.355, -0.758, -1.255),
    (-0.374, 0.368, -0.351, 0.225, 0.762, 0.451, 0.461, 1.422, 0.19, -0.281, 0.352, 1.367, -0.529, -1.278),
    (-0.369, 0.374, -0.218, 0.351, 0.819, 0.218, 0.297, 1.62, 0.183, -0.524, 0.272, 1.571, -0.398, -1.385),
)
KICK_RETURN = (
    (-0.392, 0.384, -0.114, 0.84, 0.96, 0.213, 0.58, 1.448, 0.407, 0.374, 0.239, -0.261, -0.697, -1.1),
    (-0.286, -0.131, -0.178, 0.439, 0.669, 0.273, 0.675, 0.736, 0.126, 0.37, 0.336, -0.068, -0.428, -0.759),
    (-0.125, -0.074, -0.431, 0.159, 0.55, 0.267, 0.244, 0.022, -0.092, 0.04, 0.134, 0.309, 0.208, -0.356),
)
KICK_READY = 20
KICK_START = KICK_READY + 74 + 90
KICK_HOLD = KICK_START + 30
KICK_RETRACT = KICK_HOLD + 70
KICK_RECOVER = KICK_RETRACT + len(KICK_RETURN) * 8 + 10


def blend_pose(start, end, frames):
    for i in range(frames):
        yield start + (end - start) * ((i + 1) / frames)


def dance_targets(start, home):
    crouch, shift, bend, load, lift, balance = map(np.asarray, KICK_PREP)
    for end, frames in ((crouch, 16), (shift, 7), (bend, 7), (load, 7),
                        (load, 23), (lift, 14), (balance, 12), (balance, 78)):
        yield from blend_pose(start, end, frames)
        start = end
    for pose, frames in zip(KICK_SWING, (5, 5, KICK_RETRACT - KICK_START - 10)):
        start = np.asarray(pose)
        for _ in range(frames):
            yield start
    for end in map(np.asarray, KICK_RETURN):
        yield from blend_pose(start, end, 8)
        start = end
    stand = home.copy()
    stand[5:9] += [-.17, .05, 0., .03]
    yield from blend_pose(start, stand, 10)


# Bear shake: 0.5 s settle, two 3.2 s left/right cycles, 0.9 s recovery.
# These offsets are tuned for the HD1910 CPU model, in servo order (radians).
BEAR_READY = 25
BEAR_CYCLE = 160
BEAR_END = BEAR_READY + 2 * BEAR_CYCLE
BEAR_DURATION = BEAR_END + 45


def bear_reference(frame, head_start):
    """Continuous gait commands and joint offsets for the two dance cycles."""
    t = (frame - BEAR_READY) / 50.
    phase = 2 * np.pi * (frame - BEAR_READY) / BEAR_CYCLE
    ramp = np.clip(min(t, (BEAR_END - frame) / 50.) / .3, 0., 1.)
    envelope = ramp * ramp * (3 - 2 * ramp)
    sway = np.sin(phase) * envelope
    # Sink during the direction changes; extend while crossing sideways.
    cosine = np.cos(2 * phase)
    compression = .5 + .5 * cosine
    crouch = .49 * compression * envelope
    # Opposite hip offsets open the stance on extension.
    spread = .14 * (1 - compression) * envelope
    roll = .10 * sway
    legs = np.array([0., roll + spread, .5*crouch, crouch, .5*crouch, 0., 0., 0., 0.,
                     0., roll - spread, -.5*crouch, -crouch, -.5*crouch])
    # A small fore/aft command compensates the gait's forward drift.
    twist = [-.13 * envelope, .73 * sway, 0.]
    # Deliberately lag the head behind the body; shake more on the crouch beat.
    shake = np.sin(4 * np.pi * t) * compression
    lag = np.sin(phase - .4)
    head = head_start + envelope * np.array([
        -.22*cosine, .19*cosine + .06*shake,
        .43*lag + .12*shake, .16*lag + .045*shake])
    return twist, legs, head, envelope


# Wide-stance march in place. 50 Hz control, smooth opening and closing,
# 1.25 Hz foot reference; head follows actual support changes.
NOD_READY = 25
NOD_END = NOD_READY + 140
NOD_DURATION = NOD_END + 40


def nod_reference(frame, head_start):
    t = (frame - NOD_READY) / 50.
    ramp = np.clip(min(t, (NOD_END - frame) / 50.) / .6, 0., 1.)
    envelope = ramp * ramp * (3 - 2 * ramp)
    phase = 2 * np.pi * 1.25 * t
    left = .15 * max(0., np.cos(phase))**4 * envelope
    right = .15 * max(0., -np.cos(phase))**4 * envelope
    spread = .38 * envelope
    legs = np.array([0., spread, .5*left, left, .5*left, 0., 0., 0., 0.,
                     0., -spread, -.5*right, -right, -.5*right])
    twist = np.array([-.04, .25*np.sin(phase), 0.]) * envelope
    head = head_start + np.array([0., .08*np.cos(phase), 0., 0.])
    return twist, legs, head, envelope


DURATION = dict.fromkeys(SIDESTEP, SETTLE + 22 + 20)
DURATION.update({"1": NOD_DURATION})
DURATION.update(Z=BEAR_DURATION, O=KICK_RECOVER + 50, J=65, F=100, G=140, T=155, X=190, B=120, N=120, H=1500)
DEMO = [('S', 65), ('W', 125), ('U', DURATION['U']), ('I', DURATION['I']),
        ('C', 100), ('X', 200), ('J', 85), ('O', DURATION['O']), ('Z', DURATION['Z']), ('1', DURATION['1']), ('Q', 310),
        ('E', 310), ('G', 155), ('T', 165), ('F', 140), ('B', 120), ('N', 120),
        ('H', 230), ('L', 205), ('K', 215), ('D', 160)]


class Policy:
    def __init__(self, data):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(data, opts, providers=['CPUExecutionProvider'])
        self.inputs = self.session.get_inputs()
        if self.inputs[0].shape[-1] != 61 or self.session.get_outputs()[0].shape[-1] != 14:
            raise ValueError('Expected a 61 → 14 policy')
        self.reset()

    def reset(self):
        self.state = [np.zeros(i.shape, dtype=np.float32) for i in self.inputs[1:]]

    def __call__(self, obs):
        values = [obs[None].astype(np.float32), *self.state]
        action, *self.state = self.session.run(None, dict(zip([i.name for i in self.inputs], values)))
        return action[0]


def library(bundle):
    expected = {x['sha256']: x['id'][7:] for x in json.loads(CATALOG.read_text())
                if x['id'].startswith('kissqy-')}
    policies = {}
    with tarfile.open(bundle) as archive:
        for entry in archive:
            if entry.isfile() and entry.name.endswith('/policy.onnx') and entry.size < 2000000:
                data = archive.extractfile(entry).read()
                key = expected.get(hashlib.sha256(data).hexdigest())
                if key:
                    policies[key] = Policy(data)
    missing = set(expected.values()) - policies.keys()
    if missing:
        raise ValueError(f'Missing verified models: {missing}')
    policies['crouch'] = Policy(CROUCH.read_bytes())
    for key in ('handstand', 'hop_stable', 'idle_chest'):
        folder = 'bundled-actions' if key == 'idle_chest' else 'more-motions'
        with zipfile.ZipFile(ROOT.parent / 'studio/studio' / folder / (key + '.zip')) as z:
            policies[key] = Policy(z.read('policy.onnx'))
    return policies


def field(*, physical_mouth=True):
    spec = mj.MjSpec.from_file(str(ROBOT / 'microduck/scene_backlash.xml'))
    if physical_mouth:
        add_physical_mouth(spec)
    ball = spec.worldbody.add_body(name='ball', pos=[.4, 0, .035])
    ball.add_freejoint()
    ball.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[.035, 0, 0], mass=.015,
                  rgba=[1, .48, .03, 1], friction=[.5, .005, .0001])
    return spec.compile()


class Actions:
    def __init__(self, args, policies):
        self.policies = policies
        self.base_duck = Duck(args, field())
        # The open-loop single-leg choreography was calibrated on the
        # legacy head dynamics; keep that scene until it can be retuned.
        self.dance_duck = Duck(args, field(physical_mouth=False))
        self.duck = self.base_duck
        self.shot_lane = 0
        self.solo = Match(args)
        self.duel = Duel(args)
        self.drill = "dribble"
        self.dribble_seconds = 3
        self.residual = None
        self.shot = None
        self.roller = mj.MjModel.from_xml_path(str(ROBOT / 'microduck/scene_rollers.xml'))
        self.rd = mj.MjData(self.roller)
        self.paused = False
        self.playlist = deque()
        self.remaining = 0
        self.select('R')

    def select_lane(self, lane):
        if self.shot:
            self.shot_lane = lane
            self.select(self.key)
        elif self.key == 'Y' and self.solo.clock:
            self.solo.kickoff(lane)

    def select(self, key, automatic=False):
        if key == 'V':
            if self.key in ('Y', '2'):
                self.active_match.show_cameras = not self.active_match.show_cameras
                return
            self.solo.show_cameras = True
            key = 'Y'
        if key == 'P':
            self.paused = not self.paused
            return
        if not automatic:
            self.playlist.clear()
            self.remaining = 0
        if key == 'A':
            for action, duration in DEMO:
                self.playlist.append((action, duration))
                self.playlist.append(('S', 65))
            self.select('R', True)
            return
        self.paused = False
        previous_duck = self.duck
        self.duck = self.dance_duck if key == 'O' else self.base_duck
        x = self.duck
        changed_model = previous_duck is not x
        was_roller = getattr(self, 'rolling', False)
        self.rolling = key in 'LKD'
        leaving_pitch = self.shot is not None or getattr(self, "key", None) in ("Y", "M", "2")
        self.shot = Shot(self.solo.duck, key, self.shot_lane) if key in 'QE' else None
        if key == 'M':
            if self.residual is None:
                self.residual = Policy(DRIBBLE_MODEL.read_bytes())
            self.dribble = DribbleDemo(self.solo.duck, self.policies['walk'], self.residual, self.drill, self.dribble_seconds)
            self.m, self.d = self.solo.m, self.solo.d
        elif key == '2':
            self.duel.restart()
            self.m, self.d = self.duel.m, self.duel.d
        elif key == 'Y' or self.shot:
            if key == 'Y':
                self.solo.restart()
            self.m, self.d = self.solo.m, self.solo.d
        elif self.rolling:
            self.m, self.d = self.roller, self.rd
            mj.mj_resetDataKeyframe(self.m, self.d, self.m.key('STAND').id)
            self.previous = np.zeros(14)
            mj.mj_forward(self.m, self.d)
        else:
            self.m, self.d = x.m, x.d
            if changed_model or was_roller or leaving_pitch or key in 'RBHNO' or getattr(self, 'key', '') == 'H':
                x.reset()
                self.d.qpos[-7] = -20.
                mj.mj_forward(self.m, self.d)
            if key == 'O':
                # A single-leg hold needs a repeatable initial stance.
                for _ in range(90 - KICK_READY):
                    x.tick(self.policies, 'stand')
            if key == 'R':
                key = 'S'
            if key in 'BNH':
                angle = {'B': np.pi/2, 'N': -np.pi/2, 'H': np.pi}[key]
                self.d.qpos[3:7] = [np.cos(angle/2), 0, np.sin(angle/2), 0]
                self.d.qpos[2] = .15 if key != 'H' else .17
                mj.mj_forward(self.m, self.d)
            if key == 'T':
                self.policies['idle_chest'].reset()
        # Allow the gait to brake before the timed push-off.
        braking = key in SIDESTEP and self.key != 'S'
        self.key, self.frame = key, -20 if braking else 0

    @property
    def active_match(self):
        return self.duel if self.key == '2' else self.solo

    def skate(self):
        m, d = self.m, self.d
        active = m.actuator_trnid[:, 0]
        home = m.key('STAND').ctrl
        k = self.key if self.frame >= 41 else 'S'
        name, cmd = {'L': ('swizzle', [.45, 0, 0]), 'K': ('spin', [0, 1, 0]),
                     'D': ('crouch', [1, 0, 0]), 'S': ('swizzle', [0, 0, 0])}[k]
        obs = np.r_[d.sensor('imu_ang_vel').data, -d.xmat[m.body('trunk_base').id, 6:9],
                    d.qpos[m.jnt_qposadr[active]] - home, d.qvel[m.jnt_dofadr[active]],
                    self.previous, cmd, np.zeros(10)]
        self.previous = self.policies['roller_' + name](obs)
        d.ctrl[:] = home + self.previous
        mj.mj_step(m, d, nstep=round(.02/m.opt.timestep))

    def step(self):
        if self.paused:
            return
        if self.playlist and not self.remaining:
            key, self.remaining = self.playlist.popleft()
            self.select(key, True)
        self.remaining = max(0, self.remaining - 1)
        if self.frame >= DURATION.get(self.key, np.inf):
            self.select('S', True)
        x, k, i = self.duck, self.key, self.frame
        if k == 'M':
            self.dribble.step()
        elif k in ('Y', '2'):
            self.active_match.step(self.policies)
        elif self.shot:
            self.shot.step(self.policies, i)
        elif self.rolling:
            self.skate()
        elif k == '1':
            if i == NOD_READY:
                self.nod_origin = x.d.qpos[:2].copy()
                self.nod_head = x.encoder()[5:9].copy()
                self.nod_feet = [x.m.body('ankle_' + side).id for side in ('left', 'right')]
                self.nod_swing = 0.
                self.nod_heading = np.arctan2(x.d.xmat[x.trunk, 3], x.d.xmat[x.trunk, 0])
            if NOD_READY <= i < NOD_END and x.d.xmat[x.trunk, 8] < .8:
                self.select('S', True)
                x.tick(self.policies, 'stand')
            elif NOD_READY <= i < NOD_END:
                twist, legs, head, envelope = nod_reference(i, self.nod_head)
                # Anticipate the next touchdown during the opposite support.
                grounded = np.isin(self.nod_feet, x.m.geom_bodyid[x.d.contact.geom])
                if grounded[0] != grounded[1]:
                    self.nod_swing = -1. if grounded[0] else 1.
                head[2:] += self.nod_swing * np.array([.36, .08])
                # Position and heading feedback in the simulated body frame.
                # No root pose edits: the walking policy performs the corrections.
                axes = x.d.xmat[x.trunk].reshape(3, 3)[:2, :2]
                drift = (x.d.qpos[:2] - self.nod_origin) @ axes
                position_weight = np.clip((i - NOD_READY) / 30., 0., 1.)
                twist[:2] -= position_weight * np.clip(18 * drift, -.45, .45)
                heading = np.arctan2(x.d.xmat[x.trunk, 3], x.d.xmat[x.trunk, 0])
                error = self.nod_heading - heading
                twist[2] = position_weight * np.clip(5 * np.arctan2(np.sin(error), np.cos(error)), -.6, .6)
                x.last = self.policies['walk'](x.observe(twist))
                target = x.home + .83 * x.last + legs
                target[5:9] = (1 - envelope) * target[5:9] + envelope * head
                limits = x.m.jnt_range[x.m.actuator_trnid[x.policy_indices, 0]]
                target = np.clip(target, limits[:, 0] + .02, limits[:, 1] - .02)
                x.last = (target - x.home) / .83
                for _ in range(4):
                    x.substep(target)
            else:
                x.tick(self.policies, 'stand')
        elif k == 'Z':
            # Settle from the current stance without resetting the root pose.
            if i == BEAR_READY:
                self.bear_origin = x.d.qpos[:2].copy()
                self.bear_head = x.encoder()[5:9].copy()
                self.bear_heading = np.arctan2(x.d.xmat[x.trunk, 3], x.d.xmat[x.trunk, 0])
            if BEAR_READY <= i < BEAR_END and x.d.xmat[x.trunk, 8] < .8:
                self.select('S', True)
                x.tick(self.policies, 'stand')
            elif BEAR_READY <= i < BEAR_END:
                twist, legs, head, envelope = bear_reference(i, self.bear_head)
                # Express simulator drift in the current body frame. Ease back
                # towards center in the last half-step before handing off.
                axes = x.d.xmat[x.trunk].reshape(3, 3)[:2, :2]
                drift = (x.d.qpos[:2] - self.bear_origin) @ axes
                twist[0] -= envelope * np.clip(3 * drift[0], -.25, .25)
                twist[1] -= envelope * np.clip(1.5 * drift[1], -.2, .2)
                finish = np.clip(1 - (BEAR_END - i) / 60., 0., 1.)
                twist[1] += .24 * finish * envelope
                heading = np.arctan2(x.d.xmat[x.trunk, 3], x.d.xmat[x.trunk, 0])
                error = self.bear_heading - heading
                twist[2] = np.clip(4 * np.arctan2(np.sin(error), np.cos(error)), -.55, .55) * envelope
                x.last = self.policies['walk'](x.observe(twist))
                target = x.home + .83 * x.last + legs
                target[5:9] = (1 - envelope) * target[5:9] + envelope * head
                limits = x.m.jnt_range[x.m.actuator_trnid[x.policy_indices, 0]]
                target = np.clip(target, limits[:, 0] + .02, limits[:, 1] - .02)
                x.last = (target - x.home) / .83
                for _ in range(4):
                    x.substep(target)
            else:
                x.tick(self.policies, 'stand')
        elif k == 'O':
            if i == KICK_READY:
                self.dance = dance_targets(x.home + .83 * x.last, x.home)
            target = next(self.dance, None) if i >= KICK_READY else None
            if target is None:
                x.tick(self.policies, 'stand')
            else:
                x.last = (target - x.home) / .83
                for _ in range(4):
                    x.substep(target)
        elif k in SIDESTEP:
            phase = i - SETTLE
            side = SIDESTEP[k]
            if 0 <= phase < SPRING_STEP[-1][0]:
                _, lead, trail = next(row for row in SPRING_STEP if phase < row[0])
                left, right = (lead, trail) if side > 0 else (trail, lead)
                target = x.home + .83 * x.last
                target[:5], target[9:] = left, np.negative(right)
                # Keep previous-action feedback consistent for the gait handoff.
                x.last = (target - x.home) / .83
                for _ in range(4):
                    x.substep(target)
            elif 0 <= phase < 22:
                x.tick(self.policies, 'walk', twist=[.26, .65 * side, 0])
            else:
                x.tick(self.policies, 'stand')
        elif k in 'SWCBN':
            x.tick(self.policies, {'W': 'walk', 'C': 'crouch'}.get(k, 'stand'))
        else:
            name = dict(J='hop_stable', F='roulade', 
                        G='ground_pick', T='idle_chest', H='handstand', X='sitstand')[k]
            cmd = np.zeros(3)
            if k == 'G':
                angle = 2*np.pi*i/200
                cmd[:2] = [np.cos(angle), np.sin(angle)]
            elif k == 'J':
                cmd[0] = float(i < 50)
            elif k == 'X':
                cmd[0] = float(i < 110)
            x.last = self.policies[name](x.observe(cmd))
            mouth = (MOUTH_OPEN if i < 67 else MOUTH_CLOSED) if k == 'G' else None
            for _ in range(4):
                x.substep(x.home + x.last, mouth=mouth)
        self.frame += 1


def studio_pose(actions, preview):
    """Animate the head on a separate pose so the single-leg dynamics stay intact."""
    frame = actions.frame
    if actions.key != 'O' or not KICK_START < frame < KICK_RECOVER:
        return actions.d
    # Turn during extension, hold through the freeze, then ease back on retraction.
    if frame <= KICK_HOLD:
        phase = (frame - KICK_START) / (KICK_HOLD - KICK_START)
    else:
        phase = min(1., (KICK_RECOVER - frame) / (KICK_RECOVER - KICK_RETRACT))
    weight = phase * phase * (3 - 2 * phase)
    preview.qpos[:] = actions.d.qpos
    yaw = preview.joint('head_yaw').qpos
    backlash = preview.joint('passive_head_yaw_backlash').qpos
    yaw[:] += weight * (-1.55 - backlash - yaw)
    mj.mj_forward(actions.m, preview)
    return preview


class StudioCamera:
    """Independent orbit camera with a persistent, screen-relative pan offset."""

    DEFAULTS = {
        # azimuth, elevation, distance, target height, min/max distance
        'normal': (126, -16, .64, .13, .12, 12.),
        'arena': (90, -43, 5.3, .47, .30, 25.),
        'follow': (114, -26, .88, .11, .12, 12.),
    }

    def __init__(self, mode):
        self.mode = mode
        self.cam = mj.MjvCamera()
        self.anchor = np.zeros(3)
        self.offset = np.zeros(3)
        self.reset()

    def reset(self, position=None):
        azimuth, elevation, distance, height, *_ = self.DEFAULTS[self.mode]
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        self.anchor[:] = [0, 0, height]
        self.offset.fill(0)
        if position is not None and self.mode != 'arena':
            self.anchor[:2] = position[:2]
            if self.mode == 'follow':
                self.anchor[0] += .09
        self.cam.lookat[:] = self.anchor

    def track(self, position):
        if self.mode == 'follow':
            self.anchor[:2] = position[:2] + np.array([.09, 0.])
        elif self.mode == 'normal':
            self.anchor[:2] += .2*(position[:2]-self.anchor[:2])
        self.cam.lookat[:] = self.anchor + self.offset

    def rotate(self, dx, dy):
        self.cam.azimuth = (self.cam.azimuth-dx*.35) % 360
        self.cam.elevation = np.clip(self.cam.elevation+dy*.35, -89, 5)

    def zoom(self, dy):
        lo, hi = self.DEFAULTS[self.mode][-2:]
        self.cam.distance = np.clip(self.cam.distance*np.exp(np.clip(-dy*.12, -50, 50)), lo, hi)

    def pan(self, dx, dy, viewport_height, fovy):
        # At the orbit target, one logical pixel spans this much world space.
        # MuJoCo's azimuth/elevation describe the camera's forward direction.
        az, el = np.radians([self.cam.azimuth, self.cam.elevation])
        right = np.array([np.sin(az), -np.cos(az), 0.])
        up = np.array([-np.cos(az)*np.sin(el), -np.sin(az)*np.sin(el), np.cos(el)])
        units = 2*self.cam.distance*np.tan(np.radians(fovy)/2)/max(1, viewport_height)
        self.offset += units*(-dx*right + dy*up)
        self.cam.lookat[:] = self.anchor + self.offset


def studio_camera_mode(actions):
    if actions.key == 'M':
        return 'follow'
    if actions.key in ('Y', '2') or actions.shot:
        return 'arena'
    return 'normal'


def arena_fovy(width, height):
    # Fit both boards in the content area independently of the control panel.
    aspect = max(.01, width/max(1, height))
    return np.degrees(2*np.arctan(max(.357, .635/aspect)))


def show(actions, capture=None):
    """Use one GLFW surface and a separate renderer for each MuJoCo model."""
    import glfw
    from OpenGL import GL
    from PIL import Image

    if not glfw.init():
        raise RuntimeError('GLFW requires a graphical session')
    window = glfw.create_window(1200, 750, 'Microduck  /  Motion Studio', None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError('Cannot open Motion Studio')
    glfw.set_window_size_limits(window, 820, 670, glfw.DONT_CARE, glfw.DONT_CARE)
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    preview = mj.MjData(actions.dance_duck.m)
    views = {}
    for model in (actions.base_duck.m, actions.dance_duck.m, actions.roller, actions.solo.m, actions.duel.m):
        views[id(model)] = (mj.MjvScene(model, maxgeom=2000),
                         mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150))
    opt = mj.MjvOption()
    cameras = {mode: StudioCamera(mode) for mode in StudioCamera.DEFAULTS}
    model_fovy = {id(model): model.vis.global_.fovy
                  for model in (actions.base_duck.m, actions.dance_duck.m, actions.roller, actions.solo.m, actions.duel.m)}
    eye = mj.MjvCamera()
    eye.type = mj.mjtCamera.mjCAMERA_FIXED
    eye.fixedcamid = actions.solo.m.camera('head_camera').id
    tab = ACTION_TAB.get(actions.key, '基础动作')
    panel = make_panel(ACTIONS)

    def layout(win):
        factor = ui_scale(*glfw.get_window_size(win))
        return WIDTH*factor, factor

    def control_at(x, y):
        _, factor = layout(window)
        return hit(tab, x/factor, y/factor)

    def active_camera():
        return cameras[studio_camera_mode(actions)]

    def view_fovy(win, camera):
        w, h = glfw.get_window_size(win)
        panel_width, _ = layout(win)
        if camera.mode == 'arena':
            return arena_fovy(w-panel_width, h)
        if camera.mode == 'follow':
            return 45.
        return model_fovy[id(actions.m)]

    pending = deque()
    drag = None

    rates = (.5, .75, 1., 1.25, 1.5, 1.75, 2.)
    default_rate = rates.index(1. if actions.key == "M" else 1.5)
    rate = None  # Use the action default until the user selects a speed.

    def playback_rate():
        if rate is not None:
            return rate
        return rates.index(.5) if actions.key == '1' else rates.index(1.) if actions.key == 'Z' else default_rate

    def keyboard(win, key, scan, event, mods):
        nonlocal rate
        if event == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
                rate = min(len(rates)-1, playback_rate()+1)
            elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
                rate = max(0, playback_rate()-1)
            elif key == glfw.KEY_0:
                rate = rates.index(1.)
            elif key in (glfw.KEY_HOME, glfw.KEY_F2):
                active_camera().reset(actions.d.qpos[:3])
            elif key == glfw.KEY_TAB:
                tabs = list(ACTION_GROUPS)
                step = -1 if mods & glfw.MOD_SHIFT else 1
                pending.append(tabs[(tabs.index(tab) + step) % len(tabs)])
            elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
                pending.append('U' if key == glfw.KEY_LEFT else 'I')
            elif key in (glfw.KEY_1, glfw.KEY_KP_1):
                pending.append('1')
            elif key in (glfw.KEY_2, glfw.KEY_KP_2):
                pending.append('2')
            elif 65 <= key <= 90 and (chr(key) in ACTIONS or key == glfw.KEY_V):
                pending.append(chr(key))

    def click(win, button, event, mods):
        nonlocal drag
        if button not in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT, glfw.MOUSE_BUTTON_MIDDLE):
            return
        if event == glfw.RELEASE:
            if drag is not None and drag[0] == button:
                drag = None
            return
        if event != glfw.PRESS:
            return
        x, y = glfw.get_cursor_pos(win)
        panel_width, _ = layout(win)
        if button == glfw.MOUSE_BUTTON_LEFT:
            if actions.shot or (actions.key == 'Y' and actions.solo.clock):
                _, route_rect = soccer_overlay_layout(*glfw.get_window_size(win))
                lane = route_hit(route_rect, x, y)
                if lane is not None:
                    pending.append(lane)
                    return
            if x <= panel_width:
                if key := control_at(x, y):
                    pending.append(key)
                return
        if x > panel_width:
            pan = button != glfw.MOUSE_BUTTON_LEFT or bool(mods & glfw.MOD_SHIFT)
            drag = (button, active_camera(), pan, x, y)

    def move(win, x, y):
        nonlocal drag
        if drag is not None:
            button, camera, pan, px, py = drag
            if camera is not active_camera():
                drag = None
                return
            if pan:
                camera.pan(x-px, y-py, glfw.get_window_size(win)[1], view_fovy(win, camera))
            else:
                camera.rotate(x-px, y-py)
            drag = (button, camera, pan, x, y)

    def zoom(win, dx, dy):
        x, _ = glfw.get_cursor_pos(win)
        panel_width, _ = layout(win)
        if x > panel_width:
            active_camera().zoom(dy)

    glfw.set_key_callback(window, keyboard)
    glfw.set_mouse_button_callback(window, click)
    glfw.set_cursor_pos_callback(window, move)
    glfw.set_scroll_callback(window, zoom)

    def render_eye(cam_id):
        game = actions.active_match
        scene, ctx = views[id(game.m)]
        eye.fixedcamid = cam_id
        mj.mjv_updateScene(game.m, game.d, opt, None, eye,
                           mj.mjtCatBit.mjCAT_ALL, scene)
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        rect = mj.MjrRect(0, 0, W, H)
        rgb = np.empty((H,W,3), np.uint8)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
        mj.mjr_render(rect, scene, ctx)
        mj.mjr_readPixels(rgb.ravel(), None, rect, ctx)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, ctx)
        return rgb[::-1].copy()

    deadline = time.monotonic()
    print('Motion Studio ready', flush=True)
    try:
        while not glfw.window_should_close(window):
            glfw.poll_events()
            while pending:
                key = pending.popleft()
                if isinstance(key, int):
                    actions.select_lane(key)
                elif key in ACTION_GROUPS:
                    tab = key
                else:
                    tab = ACTION_TAB.get(key, tab)
                    actions.select(key)
            now = time.monotonic()
            deadline = max(deadline, now - .08)
            while deadline <= now:
                game = actions.active_match
                if (actions.key in ('Y', '2') and not actions.paused
                        and not game.break_time and game.clock and game.age % 5 == 0):
                    sample(game, render_eye)
                actions.step()
                deadline += .02 / rates[playback_rate()]
            width, height = glfw.get_framebuffer_size(window)
            if not width or not height:
                glfw.wait_events_timeout(.1)
                continue
            scale = width / glfw.get_window_size(window)[0]
            panel_width, factor = layout(window)
            ui = scale*factor
            scene, ctx = views[id(actions.m)]
            playing_match = actions.key in ('Y', '2')
            game = actions.active_match
            camera = active_camera()
            camera.track(actions.d.qpos[:3])
            cam = camera.cam
            # Main camera settings do not affect the fixed head camera or physics.
            actions.m.vis.global_.fovy = view_fovy(window, camera)
            shot_image = render_eye(actions.shot.camera) if actions.shot else None
            pose = studio_pose(actions, preview)
            mj.mjv_updateScene(actions.m, pose, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
            pixels = panel(height, ui, tab, actions.key, control_at(*glfw.get_cursor_pos(window)),
                           actions.paused, bool(actions.playlist),
                           actions.dribble.label if actions.key == 'M' else
                           (game.label if actions.key == '2' else game.event) if playing_match else f'{actions.shot.phase} · 瞄准{actions.shot.target_label}' if actions.shot else None,
                           playing_match and game.show_cameras, rates[playback_rate()])
            pw = pixels.shape[1]
            view = mj.MjrRect(pw, 0, width-pw, height)
            mj.mjr_render(view, scene, ctx)
            GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
            for flag in (GL.GL_SCISSOR_TEST, GL.GL_DEPTH_TEST, GL.GL_BLEND, GL.GL_LIGHTING,
                         GL.GL_TEXTURE_2D, GL.GL_FOG):
                GL.glDisable(flag)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glWindowPos2i(0, 0)
            GL.glDrawPixels(pw, height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, pixels)
            if playing_match or actions.shot:
                match = actions.active_match
                camera_rect, route_rect = soccer_overlay_layout(*glfw.get_window_size(window))

                def draw_card(rect, tile):
                    left, top, _, _ = rect
                    GL.glWindowPos2i(round(left*scale), height-round(top*scale)-tile.shape[0])
                    GL.glDrawPixels(tile.shape[1], tile.shape[0], GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, tile)

                GL.glEnable(GL.GL_BLEND)
                GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
                cw, ch = (max(1, round(v*scale)) for v in camera_rect[2:])
                if shot_image is not None:
                    camera_xy = actions.d.cam_xpos[actions.shot.camera, :2]
                    distance = (np.linalg.norm(actions.d.qpos[-7:-5] - camera_xy)
                                if actions.shot.visible() else None)
                    draw_card(camera_rect, camera_card(shot_image, cw, ch,
                                                       boxes=detect(shot_image), distance=distance))
                elif match.show_cameras:
                    for team, track in enumerate(match.tracks):
                        if track.image is None:
                            continue
                        rect = camera_rect
                        if team == 1:
                            full_width = glfw.get_window_size(window)[0]
                            left, top, card_w, card_h = camera_rect
                            rect = (full_width-(left-panel_width)-card_w, top, card_w, card_h)
                        if track.tile is None or track.tile.shape[:2] != (ch, cw):
                            track.tile = camera_card(track.image, cw, ch, team=team,
                                                     boxes=track.boxes, distance=track.distance)
                        draw_card(rect, track.tile)
                if actions.shot or (actions.key == 'Y' and match.clock):
                    active_lane = actions.shot_lane if actions.shot else match.players[0].lane
                    hover = route_hit(route_rect, *glfw.get_cursor_pos(window))
                    rw, rh = (round(v*scale) for v in route_rect[2:])
                    draw_card(route_rect, route_strip(rw, rh, active_lane, hover, bool(actions.shot)))
            GL.glPopAttrib()
            x = actions.solo.duck if actions.shot else actions.duck
            info = ('ROLLER  /  MuJoCo' if actions.rolling else
                    f'HD1910 M6    {x.voltage:.2f} V    {x.args.delay*5} ms    '
                    f'{max(abs(x.current)):.2f} A    {max(abs(x.d.ctrl)):.2f} Nm')
            if actions.key == 'M':
                info = 'Walk + Residual   /   M restart   P pause   S exit'
            corner = mj.mjtGridPos.mjGRID_TOPLEFT
            if not (playing_match or actions.shot):
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, corner,
                           view, f'{rates[playback_rate()]:g}x   {info}', '', ctx)
            if capture:
                rgb = np.empty((height, width, 3), np.uint8)
                mj.mjr_readPixels(rgb.ravel(), None, mj.MjrRect(0, 0, width, height), ctx)
                Image.fromarray(rgb[::-1]).save(capture)
                break
            glfw.swap_buffers(window)
    finally:
        for _, ctx in views.values():
            ctx.free()
        glfw.destroy_window(window)
        glfw.terminate()


if __name__ == '__main__':
    bundle = ROOT / '.venv/hd1910-r17.tar.gz'
    if not bundle.exists():
        raise SystemExit('See docs/hd1910-cpu.md for the R17 model bundle')
    args = sys.argv[1:]
    vision = '--vision' in args
    if vision:
        args.remove('--vision')
    dribble = '--dribble' in args
    if dribble:
        args.remove('--dribble')
    duel = '--duel' in args
    if duel:
        args.remove('--duel')
    solo = '--solo' in args
    if solo:
        args.remove('--solo')
    def take_option(flag, default):
        if flag not in args:
            return default
        index = args.index(flag)
        args.pop(index)
        return args.pop(index)

    teacher = take_option('--teacher-model', None)
    drill = take_option('--drill', 'dribble')
    seconds = int(take_option('--preview-seconds', 3))
    actions = Actions(options(args), library(bundle))
    if teacher:
        actions.residual = Policy(Path(teacher).read_bytes())
        actions.drill = drill
        actions.dribble_seconds = seconds
    if dribble:
        actions.select('M')
    elif duel:
        actions.select('2')
    elif solo:
        actions.select('Y')
    elif vision:
        actions.select('V')
    show(actions)
