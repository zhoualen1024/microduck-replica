"""Unassisted small-ball pickup and shooting experiment for the HD1910 CPU model."""

import mujoco as mj
import numpy as np

if __package__:
    from .hd1910_sim import Duck, ROBOT
else:
    from hd1910_sim import Duck, ROBOT

BALL_RADIUS = .015
BALL_MASS = .003
HOOP = np.array([.25, 0., .24])
HOOP_RADIUS = .045
# Measurement point only, just beyond the closed beak tip. No constraint.
GRASP = [-.0108, 0., -.09]
# Initial placement in the measured reach of the existing low-head pose.
PICKUP = [.076, .025, BALL_RADIUS]
RIM_TUBE = .003


def basketball_model():
    spec = mj.MjSpec.from_file(str(ROBOT / 'microduck/scene_backlash.xml'))
    spec.body('jaw_soft').add_site(name='mouth_grasp', pos=GRASP, size=[.001]*3,
                                  rgba=[0, 0, 0, 0])
    ball = spec.worldbody.add_body(name='basketball', pos=PICKUP)
    ball.add_freejoint(name='basketball_free')
    ball.add_geom(name='basketball_geom', type=mj.mjtGeom.mjGEOM_SPHERE,
                  size=[BALL_RADIUS, 0, 0], mass=BALL_MASS,
                  rgba=[.96, .39, .09, 1], friction=[.6, .01, .001])
    world = spec.worldbody
    for i in range(32):
        a, b = 2*np.pi*np.array([i, i+1])/32
        p = HOOP + HOOP_RADIUS*np.array([np.cos(a), np.sin(a), 0])
        q = HOOP + HOOP_RADIUS*np.array([np.cos(b), np.sin(b), 0])
        world.add_geom(name=f'rim_{i}', type=mj.mjtGeom.mjGEOM_CAPSULE,
                       fromto=[*p, *q], size=[RIM_TUBE, 0, 0], rgba=[.94, .25, .08, 1])
    back = HOOP[0]+HOOP_RADIUS+.012
    world.add_geom(name='backboard', type=mj.mjtGeom.mjGEOM_BOX,
                   pos=[back, 0, HOOP[2]+.04], size=[.004, .083, .055],
                   rgba=[.87, .91, .94, 1])
    world.add_geom(name='hoop_post', type=mj.mjtGeom.mjGEOM_BOX,
                   pos=[back+.018, 0, HOOP[2]/2], size=[.008, .008, HOOP[2]/2],
                   rgba=[.28, .32, .36, 1])
    # Decorative net; the rim and backboard remain physical colliders.
    for i in range(12):
        a = 2*np.pi*i/12
        b = a + np.pi/12
        p = HOOP + HOOP_RADIUS*np.array([np.cos(a), np.sin(a), 0])
        q = HOOP + np.array([.026*np.cos(b), .026*np.sin(b), -.05])
        world.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=[*p, *q],
                       size=[.0006, 0, 0], rgba=[.8, .8, .8, 1],
                       contype=0, conaffinity=0)
    return spec.compile()


class Basketball:
    def __init__(self, args):
        self.duck = Duck(args, basketball_model())
        self.m, self.d = self.duck.m, self.duck.d
        self.ball = self.m.body('basketball').id
        joint = self.m.joint('basketball_free').id
        self.q = self.m.jnt_qposadr[joint]
        self.v = self.m.jnt_dofadr[joint]
        self.grasp = self.m.site('mouth_grasp').id
        self.head = self.m.body('jaw_soft').id
        self.restart()

    def restart(self):
        self.duck.reset()
        self.d.qpos[self.q:self.q+3] = PICKUP
        self.d.qpos[self.q+3:self.q+7] = [1, 0, 0, 0]
        mj.mj_forward(self.m, self.d)
        self.frame = 0
        self.picked = self.released = self.scored = False
        self.release_speed = None
        self.handled = False
        self.contact_parts = set()
        self.held_steps = self.lost_steps = 0
        self.peak = BALL_RADIUS
        self.label = '准备拾球'

    def step(self, policies):
        x, d, i = self.duck, self.d, self.frame
        if i == 0:
            policies['ground_pick'].reset()
        if 50 <= i < 185:
            a = 2*np.pi*(i-50)/200
            x.last = policies['ground_pick'](x.observe([np.cos(a), np.sin(a), 0.]))
            target = x.home + x.last
            self.label = '叼球起身' if self.picked else '低头拾球'
        else:
            x.last = policies['walk'](x.observe([0., 0., 0.]))
            target = x.home + .83*x.last
            if 185 <= i < 208 and self.picked and not self.released:
                # Short upward head motion while the feet stay grounded.
                target[5:9] = [-.4, -.8, 0., 0.]
                self.label = '抬头投篮' if not self.released else '篮球飞行'
        limits = self.m.jnt_range[self.m.actuator_trnid[:, 0]]
        target = np.clip(target, limits[:, 0], limits[:, 1])
        for _ in range(4):
            previous = d.qpos[self.q:self.q+3].copy()
            x.substep(target)
            mj.mj_forward(self.m, d)
            position = d.qpos[self.q:self.q+3]
            self.peak = max(self.peak, position[2])
            # Classify the result using physical contact and height only.
            near = np.linalg.norm(position-d.site_xpos[self.grasp]) < .045
            contact = False
            for c in d.contact:
                g1, g2 = int(c.geom1), int(c.geom2)
                if self.m.geom_bodyid[g2] == self.ball:
                    g1, g2 = g2, g1
                if (self.m.geom_bodyid[g1] == self.ball and
                        self.m.geom_bodyid[g2] == self.head and c.dist <= 0):
                    contact = True
                    mesh = self.m.geom_dataid[g2]
                    if mesh >= 0:
                        self.contact_parts.add(self.m.mesh(mesh).name)
            if contact:
                self.handled = True
            # Require sustained contact near the beak and actual lift, rather
            # than treating an incidental collision as a successful grip.
            if contact and near and position[2] > BALL_RADIUS + .025:
                self.held_steps += 1
            else:
                self.held_steps = 0
            if self.held_steps >= 24:  # 120 ms of supported lift
                self.picked = True
            if self.picked and not self.released:
                self.lost_steps = 0 if contact else self.lost_steps + 1
                if self.lost_steps >= 4:
                    self.released = True
                    self.release_speed = float(np.linalg.norm(d.qvel[self.v:self.v+3]))
            if self.released and previous[2] > HOOP[2] >= position[2]:
                t = (previous[2]-HOOP[2])/(previous[2]-position[2])
                xy = previous[:2]+t*(position[:2]-previous[:2])
                if np.linalg.norm(xy-HOOP[:2]) < HOOP_RADIUS-RIM_TUBE-BALL_RADIUS:
                    self.scored = True
        if self.scored:
            self.label = '投篮命中 · 3 重新演示'
        elif i >= 145 and not self.picked:
            self.label = ('鸭嘴触球但夹持失败 · 3 重试' if 'jaw' in self.contact_parts else
                          '仅头壳触球 · 3 重试' if self.handled else
                          '鸭嘴未触球 · 3 重试')
        elif self.released and i >= 208:
            self.label = '篮球飞行' if i < 240 else '球已脱离 · 未命中'
        self.frame += 1
