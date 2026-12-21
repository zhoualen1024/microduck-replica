"""Closed-loop approach and physical shots for Motion Studio."""
import mujoco as mj
import numpy as np

if __package__:
    from .duck_match import END, BOX_X, BOX_Y, BALL, MOUTH, HEIGHT
else:
    from duck_match import END, BOX_X, BOX_Y, BALL, MOUTH, HEIGHT


class Shot:
    def __init__(self, duck, key, lane=0):
        self.x = duck
        self.side = 1 if key == 'Q' else -1
        self.foot = 'left' if key == 'Q' else 'right'
        self.lane = lane
        # Facing +X, the shooter's right is -Y. The far post is opposite the ball.
        if lane == 0:
            self.target_y = -self.side*.125
            self.target_label = '球门右侧' if self.side > 0 else '球门左侧'
        elif lane == self.side:
            self.target_y = 0.
            self.target_label = '门中'
        else:
            self.target_y = -lane*.125
            self.target_label = '远角'
        self.phase = '寻找足球'
        self.kick = None
        # Recalibrated for the wider V2 penalty area. Keep R17 kicks and ball
        # physics unchanged; correct approach timing and launch direction.
        self.stop, heading_bias = {
            (1, 'Q'): (.083, .16), (1, 'E'): (.080, .08),
            (0, 'Q'): (.075, -.16), (0, 'E'): (.075, -.08),
            (-1, 'Q'): (.080, -.16), (-1, 'E'): (.087, -.08),
        }[lane, key]
        self.camera = duck.m.camera('head_camera').id
        self.hit = self.scored = False
        duck.reset()
        d = duck.d
        ball = np.array([BOX_X, lane*BOX_Y])
        self.heading = np.arctan2(self.target_y-ball[1], END-ball[0]) + heading_bias
        c, s = np.cos(self.heading), np.sin(self.heading)
        self.forward = np.array([c, s])
        self.left = np.array([-s, c])
        d.qpos[:2] = ball - .40*self.forward - self.side*.042*self.left
        to_ball = ball - d.qpos[:2]
        yaw = np.arctan2(to_ball[1], to_ball[0])
        d.qpos[3:7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        d.qpos[-7:] = [*ball, BALL, 1, 0, 0, 0]
        mj.mj_forward(duck.m, d)
        self.ball_id = duck.m.body('ball').id
        self.foot_id = duck.m.geom(self.foot + '_foot_collision').id

    def visible(self):
        m, d, cam = self.x.m, self.x.d, self.camera
        origin = d.cam_xpos[cam]
        ray = d.qpos[-7:-4] - origin
        u, v, z = ray @ d.cam_xmat[cam].reshape(3, 3)
        limit = -z*np.tan(np.deg2rad(m.cam_fovy[cam]/2))
        if abs(u) > limit*4/3 or abs(v) > limit:
            return False
        hit = np.array([-1], dtype=np.int32)
        mj.mj_ray(m, d, origin, ray/np.linalg.norm(ray), None, True,
                  m.cam_bodyid[cam], hit)
        return hit[0] >= 0 and m.geom_bodyid[hit[0]] == self.ball_id

    def approach(self, i):
        x = self.x
        d = x.d
        r = d.xmat[x.trunk]
        yaw = np.arctan2(r[3], r[0])
        delta = d.qpos[-7:-5] - d.qpos[:2]
        dx, dy = delta @ self.forward, delta @ self.left
        if self.phase == '寻找足球':
            if i < 8:
                return [0, 0, 0]
            if not self.visible():
                return [0, 0, self.side*1.4]
            self.phase = '转向对准'
        # Approach behind the ball, offset by the selected foot's lateral reach.
        dy -= self.side*.042
        correction = np.arctan2(dy, max(dx-.07, .1)) if dx > .16 else 0.
        err = self.heading + correction - yaw
        err = np.arctan2(np.sin(err), np.cos(err))
        if dx < self.stop:
            self.kick = i
            return [0, 0, 0]
        speed = 0 if abs(err) > .36 else np.clip(3.6*(dx-.085), .19, .40)
        if speed:
            self.phase = '助跑' if dx > .18 else '调整步点'
        return [speed, np.clip(1.8*dy, -.1, .1), np.clip(3*err, -1.5, 1.5)]

    def step(self, policies, i):
        x = self.x
        d = x.d
        cmd = self.approach(i) if self.kick is None and i <= 350 else [0, 0, 0]
        age = i-self.kick if self.kick is not None else -1
        shooting = 0 <= age < 65
        if age >= 0:
            self.phase = '射门' if shooting else '收势'
        policy = 'kick_' + self.foot if shooting else 'walk'
        x.last = policies[policy](x.observe(cmd))
        target = x.home + x.last*(1. if shooting else .83)
        for _ in range(4):
            before = d.qpos[-7]
            x.substep(target)
            for contact in d.contact:
                if self.foot_id in contact.geom and self.ball_id in x.m.geom_bodyid[contact.geom]:
                    self.hit = True
            bx, by, bz = d.qpos[-7:-4]
            if self.hit and before < END+BALL <= bx and abs(by) < MOUTH-BALL and bz < HEIGHT-BALL:
                self.scored = True
        if self.scored:
            self.phase = '进球！'
        elif age > 140 or (self.kick is None and i > 350):
            self.phase = '未进球'
