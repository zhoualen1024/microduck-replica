"""Body-relative soccer agent. No world coordinates or referee state."""
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

if __package__:
    from .duck_vision import Track, penalty_line_gap, BOX_DEPTH, BOX_HALF_WIDTH
else:
    from duck_vision import Track, penalty_line_gap, BOX_DEPTH, BOX_HALF_WIDTH


@lru_cache(maxsize=1)
def kinematic_model():
    # A separate single-robot model, used only for forward kinematics.
    scene = Path(__file__).resolve().parents[1] / 'src/mjlab_microduck/robot/microduck/scene.xml'
    return mj.MjModel.from_xml_path(str(scene))


class Player:
    def __init__(self, team):
        self.team = team
        self.track = Track()
        self.model = kinematic_model()
        self.fk = mj.MjData(self.model)
        self.fk.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        self.joints = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.up = np.array([0., 0., 1.])
        self.turn = 0.
        self.feet = None
        self.age = self.kick = 0
        self.last = np.zeros(14)
        self.home = self.model.key('STAND').ctrl.copy()
        self.foot = 'walk'
        self.attack = None
        self.near_ball = False
        self.pitch = 0.
        self.update_pose(self.home)

    def imu(self, gyro, accel, dt):
        # Complementary filter: only estimate vertical, never absolute yaw.
        self.turn += float(gyro @ self.up)*dt
        self.up -= np.cross(gyro, self.up)*dt
        magnitude = np.linalg.norm(accel)
        if 7.5 < magnitude < 12.2:
            self.up += .006*(accel/magnitude - self.up)
        self.up /= np.linalg.norm(self.up)

    def update_pose(self, angles):
        # Keep the floating base at the origin. Level the local frame using IMU tilt.
        self.fk.qpos[self.joints] = angles
        mj.mj_kinematics(self.model, self.fk)
        mj.mj_camlight(self.model, self.fk)
        left = np.cross(self.up, [1., 0., 0.])
        left /= max(1e-8, np.linalg.norm(left))
        level = np.stack([np.cross(left, self.up), left, self.up])
        feet = np.array([level @ self.fk.site(side+'_foot').xpos for side in ('left','right')])
        support = np.argmin(feet[:, 2])
        c, s = np.cos(self.turn), np.sin(self.turn)
        rot = np.array([[c,s],[-s,c]])
        if self.feet is not None:
            # Short-term foot odometry. Limit swing-foot errors during impacts.
            shift = rot @ self.feet[support,:2] - feet[support,:2]
            shift *= min(1., .011/max(1e-8, np.linalg.norm(shift)))
            self.track.advance(rot, shift)
            if self.attack is not None:
                self.attack = rot @ self.attack
        self.turn = 0.
        self.feet = feet
        center = level @ self.fk.site('head_camera').xpos
        center[2] += .003 - feet[support,2]
        self.pose = np.r_[center, (level @ self.fk.xmat[self.model.body('jaw_soft').id].reshape(3,3)
                                   @ camera_mount()).ravel()]

    def image(self, rgb):
        self.track.update(rgb, self.pose, self.age, self.team)

    def decide(self):
        cmd = np.zeros(3)
        if self.age <= 15 or self.up[2] < .65:
            return 'walk', cmd
        ball = self.track.estimate(self.age)
        goal = self.track.goal_estimate(self.age)
        if self.kick:
            self.kick -= 1
            return self.foot, cmd
        if ball is None:
            cmd[2] = 1.55 if self.team == 0 else -1.55
            return 'walk', cmd
        forward, lateral = ball
        if goal is None:
            # Track the ball, but hold off shooting until we can identify the goal.
            cmd[0] = np.clip((forward-.24)*2, -.1, .28)
            cmd[2] = np.clip(3*np.arctan2(lateral, forward), -1.5, 1.5)
            if np.linalg.norm(ball) < .3:
                cmd[1] = .11 if self.team == 0 else -.11
            return 'walk', cmd
        aim = goal-ball
        aim /= max(.001, np.linalg.norm(aim))
        angle = np.arctan2(aim[1], aim[0])
        if .055 < forward < .105 and abs(lateral) < .085 and abs(angle) < .7:
            self.kick = 41
            self.foot = 'kick_left' if lateral >= 0 else 'kick_right'
            return self.foot, cmd
        delta = ball.copy()
        if ball @ aim < .06:
            normal = np.array([-aim[1], aim[0]])
            lane = 1 if ball @ normal < 0 else -1
            delta += -.19*aim + lane*.14*normal
        elif forward > 0:
            delta[1] -= .042 if lateral >= 0 else -.042
        dx, dy = delta
        turn = angle if np.linalg.norm(delta) < .18 and forward > 0 else np.arctan2(dy, dx)
        cmd[:] = [np.clip(dx*3.1, -.12, .4) if abs(turn)<1.1 else .05,
                  np.clip(dy*1.5, -.17, .17), np.clip(3*turn, -1.8, 1.8)]
        return 'walk', cmd

    def look(self, action):
        """Request head pitch from the walking policy, in radians."""
        if action != 'walk' or self.up[2] < .65:
            self.pitch = 0.
            return self.pitch
        ball = self.track.estimate(self.age)
        # Separate entry and exit distances avoid nodding at the threshold.
        self.near_ball = ball is not None and np.linalg.norm(ball) < (.32 if self.near_ball else .23)
        # Briefly look up to reacquire the goal before its memory expires.
        unseen = self.age - self.track.goal_seen
        check_goal = unseen >= 75 and (unseen-75) % 75 < 25
        target = .36 if self.near_ball and not check_goal else -.16
        self.pitch += float(np.clip(target-self.pitch, -.032, .032))
        return self.pitch

    def act(self, angles, speeds, gyro, policies):
        self.age += 1
        self.update_pose(angles)
        action, cmd = self.decide()
        obs = np.r_[gyro, -self.up, angles-self.home, speeds, self.last, cmd, np.zeros(10)]
        # Command slots 51:55 are neck pitch, head pitch, yaw and roll.
        obs[52] = self.look(action)
        self.last = policies[action](obs)
        return self.home + self.last*(.83 if action == 'walk' else 1.)


def camera_mount():
    c, s = np.cos(.61), np.sin(.61)
    return np.array([[0., c, s], [-1., 0., 0.], [0., -s, c]])


class Dribbler(Player):
    """Steer relative to the observed opponent goal, using only local estimates."""

    def __init__(self, lane):
        super().__init__(0)
        self.lane = lane
        self.label = {1: '上方', 0: '中间', -1: '下方'}[lane]

        self.finish_probe = None
        self.recover_until = 0
        self.started_far = False
        self.strike_side = None
        self.at_line = False
        self.probe = None
        self.reposition_until = 0
        self.preparing = False
        self.remaining = None
        self.speed_limit = .28
        self.line_gap = None
        self.released = False

    def image(self, rgb):
        # The previous estimate already accounts for our own steps and yaw.
        previous = self.track.estimate(self.age)
        super().image(rgb)
        if self.track.seen == self.age:
            radius = np.linalg.norm(self.track.position)
            if previous is not None and radius - np.linalg.norm(previous) > .045:
                self.released = True
            elif radius <= .12:
                self.released = False

        self.line_gap = None
        if (self.attack is not None and self.track.seen == self.age
                and self.track.goal_estimate(self.age) is not None and self.track.image is not None):
            self.line_gap = penalty_line_gap(rgb, self.pose, self.attack,
                                             self.track.goal, self.track.position)

    def stalled(self, ball, distance):
        # Compare fresh camera observations, never referee motion or field pose.
        if np.linalg.norm(ball) > .21:
            self.probe = None
            return False
        if self.age - self.track.seen > 5:
            return False
        if self.probe is None:
            self.probe = (self.age, ball.copy(), distance)
            return False
        tick, previous, gap = self.probe
        if self.age - tick < 55:
            return False
        self.probe = None
        return np.linalg.norm(previous-ball) < .045 and abs(gap-distance) < .06

    def status(self):
        if self.age < self.reposition_until:
            return self.label + ' · 重新接球'
        if self.kick:
            return self.label + ' · 射门'
        if self.age < self.recover_until:
            return self.label + ' · 收势'
        if self.strike_side is not None:
            return self.label + (' · 左脚调整' if self.strike_side > 0 else ' · 右脚调整')
        phase = '运球'
        if self.preparing:
            phase = '对准球门' if self.at_line else '准备射门'
        return f'{self.label} · {phase}'

    def route_target(self, to_goal, distance):
        if self.attack is None:
            # Midfield kickoff supplies a local bearing, updated by the gyro.
            self.attack = to_goal / max(distance, .001)
        left = np.array([-self.attack[1], self.attack[0]])
        # Signed distance to the front paint, not radial distance to the goal.
        spot = to_goal - BOX_DEPTH*self.attack + self.lane*BOX_HALF_WIDTH*left
        gap = spot @ self.attack
        if self.line_gap is not None:
            # On the central route the outward penalty arc can resemble the
            # front line. Require reasonable agreement with the goal bearing.
            self.remaining = (max(self.line_gap, gap+.035)
                              if not self.lane else self.line_gap)
        elif self.remaining is None:
            self.remaining = gap
        elif self.age - self.track.seen == 1:
            self.remaining += .45*(gap-self.remaining)
        # The centre stripe can look like the box when only one post is in view.
        if self.age <= 20 and gap > .7:
            self.started_far = True
        if self.started_far and self.age < 100:
            self.remaining = max(.5, self.remaining)
        if self.remaining < .32:
            self.preparing = True
            self.probe = None
        elif self.remaining > .43:
            self.preparing = False
        progress = np.clip((.32-self.remaining)/.26, 0., 1.) if self.preparing else 0.
        self.speed_limit = .28
        if self.preparing:
            self.speed_limit = (.16 if self.lane else .20) - .045*progress
        if self.remaining <= .085:
            self.at_line = True
        elif self.remaining > .14:
            self.at_line = False
        if not self.lane or self.at_line:
            return to_goal
        # Gradually lead the turn while the ball approaches the corner.
        blend = progress**2
        return ((1-blend)*spot/max(.001, np.linalg.norm(spot))
                + blend*to_goal/max(.001, distance))

    def finish_stalled(self, ball):
        # A deliberate pivot can take several strides. Only back off if both
        # the ball relative to the feet and our heading have stopped changing.
        if self.age - self.track.seen > 5:
            return False
        if self.finish_probe is None:
            self.finish_probe = self.age, ball.copy(), self.attack.copy()
            return False
        tick, previous, facing = self.finish_probe
        if self.age - tick < 80:
            return False
        self.finish_probe = None
        return (np.linalg.norm(ball-previous) < .035
                and np.linalg.norm(self.attack-facing) < .14)

    def decide(self):
        ball = self.track.estimate(self.age)
        goal = self.track.goal_estimate(self.age)
        if self.age < self.recover_until and not self.kick:
            return 'walk', np.zeros(3)
        if self.kick or self.age <= 15 or self.up[2] < .65 or ball is None or goal is None:
            self.strike_side = self.finish_probe = None
            self.probe = None
            self.reposition_until = 0
            action, cmd = super().decide()
            cmd[0] = min(cmd[0], self.speed_limit)
            return action, cmd
        cmd = np.zeros(3)
        to_goal = goal - ball
        distance = np.linalg.norm(to_goal)
        target = self.route_target(to_goal, distance)
        radius = np.linalg.norm(ball)
        if self.preparing and not self.released and radius < .18:
            if self.age >= self.reposition_until and self.finish_stalled(ball):
                self.reposition_until = self.age + 22
                self.strike_side = None
            if self.age < self.reposition_until:
                return 'walk', np.array([-.12, np.clip(2*ball[1], -.12, .12), 0.])
        else:
            self.finish_probe = None
        # Follow a loose ball. Blend in route steering only at the feet.
        control = np.clip((.17-radius)/.05, 0., 1.)
        if self.at_line and not self.released and radius < .22:
            return self.finish(ball, to_goal)
        self.strike_side = None
        if self.released or control == 0:
            self.probe = None
            self.reposition_until = 0
            bearing = np.arctan2(ball[1], ball[0])
            cmd[:] = [self.speed_limit if abs(bearing) < .75 else .04,
                      np.clip(2*ball[1], -.14, .14), np.clip(2*bearing, -1.5, 1.5)]
            return 'walk', cmd
        if self.preparing and self.remaining < .16:
            # Pivot around the ball, cancelling the sideways sweep of the feet.
            yaw = np.arctan2(target[1], target[0])
            x, y = ball
            if abs(yaw) > .30 or abs(y) > .05 or x < .055:
                rate = np.clip(1.9*yaw + 4*y, -1.05, 1.05)
                cmd[:] = [np.clip(3*(x-.10)+rate*y, -.12, .12),
                          np.clip(3*y-.12*rate, -.17, .17), rate]
                return 'walk', cmd
        aim = target / max(.001, np.linalg.norm(target))
        aim = control*aim + (1-control)*ball/max(.001, radius)
        aim /= max(.001, np.linalg.norm(aim))
        angle = np.arctan2(aim[1], aim[0])
        return 'walk', self.dribble(ball, aim, angle, distance)

    def finish(self, ball, to_goal):
        """Orbit at stand-off distance, then run through a single foot's contact point."""
        x, y = ball
        yaw = np.arctan2(to_goal[1], to_goal[0])
        rate = np.clip(2.6*yaw + 3*y, -1.35, 1.35)
        if abs(yaw) > .32 or x < .05 or abs(y) > .085:
            self.strike_side = None
        if self.strike_side is None and abs(yaw) < .21 and x >= .05 and abs(y) <= .085:
            self.strike_side = 1 if y >= 0 else -1
        if self.strike_side is None:
            # Cancel the apparent motion of the ball as the trunk rotates.
            return 'walk', np.array([np.clip(3*(x-.135)+rate*y, -.12, self.speed_limit),
                                     np.clip(3*y-.135*rate, -.17, .17), rate])

        side = self.strike_side
        error = y - side*.04
        fresh = self.age - self.track.seen <= 5
        if fresh and .055 < x <= .09 and abs(error) < .025 and abs(yaw) < .21:
            self.kick = 41
            self.recover_until = self.age + 65
            self.foot = 'kick_left' if side > 0 else 'kick_right'
            self.strike_side = None
            return self.foot, np.zeros(3)
        speed = self.speed_limit if abs(error) < .035 else np.clip(3*(x-.12), -.1, self.speed_limit)
        return 'walk', np.array([speed, np.clip(3*error, -.14, .14), 2.6*yaw])

    def dribble(self, ball, aim, angle, distance):
        cmd = np.zeros(3)
        normal = np.array([-aim[1], aim[0]])
        along, cross = ball @ aim, ball @ normal
        if not self.preparing and self.age >= self.reposition_until and self.stalled(ball, distance):
            self.reposition_until = self.age + 22
        if self.age < self.reposition_until:
            # Make space for the next stride and move behind the ball.
            cmd[:] = [-.12, np.clip(2*cross, -.14, .14), np.clip(2*angle, -1., 1.)]
            return cmd
        delta = ball.copy()
        alignment = 0.
        if along < .04:
            delta += -.18*aim + (.16 if cross < 0 else -.16)*normal
        else:
            # Blend into the approach behind the ball instead of reversing
            # every time a noisy lateral estimate crosses a threshold.
            alignment = np.clip((.105 - abs(cross)) / .05, 0., 1.)
            delta -= .14*(1-alignment)*aim
        cmd[0] = np.clip(2*delta[0], -.12, .28) if abs(angle) < .75 else 0
        if along >= .04 and abs(angle) < .45:
            cmd[0] = max(.23*alignment, cmd[0])
        if self.preparing:
            cmd[0] = min(cmd[0], self.speed_limit * (1-.5*min(1., abs(angle)/.7)))
        cmd[1] = np.clip(2*delta[1], -.14, .14)
        cmd[2] = np.clip(3*angle, -1.6, 1.6)
        return cmd
