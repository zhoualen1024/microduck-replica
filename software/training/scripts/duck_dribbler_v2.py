"""Continuous local steering for the solo drill. Distances in m, ticks at 50 Hz."""
import numpy as np

if __package__:
    from .duck_agent import Player
    from .pitch_dimensions import BOX_DEPTH, BOX_HALF_WIDTH
else:
    from duck_agent import Player
    from pitch_dimensions import BOX_DEPTH, BOX_HALF_WIDTH


def ramp(value, low, high):
    t = np.clip((value - low) / (high - low), 0., 1.)
    return t*t*(3 - 2*t)


class DribblerV2(Player):
    dribble_speed = .25
    chase_speed = .31

    def __init__(self, lane, team=0):
        super().__init__(team)
        self.attack = np.array([1., 0.])  # Match supplies the kickoff bearing.
        self.lane = lane
        self.label = {1: '上方', 0: '中间', -1: '下方'}[lane]
        self.cmd = np.zeros(3)
        self.side = 0
        self.outgoing = False
        self.progress = 0.
        self.last_progress = 0
        self.retry_until = 0
        self.attempts = 0
        self.restart_requested = False

    def status(self):
        phase = '运球'
        if self.kick:
            phase = '射门'
        elif self.age < self.retry_until:
            phase = '重新接球'
        elif self.track.estimate(self.age) is None:
            phase = '寻找足球'
        return f'{self.label} · {phase}'

    def look(self, action):
        if action != 'walk' or self.up[2] < .65:
            self.pitch = 0.
            return self.pitch
        ball = self.track.estimate(self.age)
        distance = np.linalg.norm(ball) if ball is not None else .5
        target = .28 - .40*ramp(distance, .13, .42)
        if self.age - self.track.goal_seen > 140:
            target = min(target, .04)
        self.pitch += np.clip(target - self.pitch, -.018, .018)
        return self.pitch

    def image(self, rgb):
        # Both old observations have already been moved into the current body frame.
        old = self.track.estimate(self.age)
        prior = self.track.goal
        elapsed = self.age - self.track.seen
        super().image(rgb)
        if self.track.goal_seen == self.age and prior is not None:
            innovation = self.track.goal - prior
            self.track.goal = prior + .3*np.clip(innovation, -.20, .20)
        if self.track.seen == self.age:
            self.outgoing = False
            if old is not None and 0 < elapsed <= 10:
                shift = self.track.position - old
                radial_change = np.linalg.norm(self.track.position) - np.linalg.norm(old)
                self.outgoing = radial_change > .003*elapsed  # 15 cm/s at 50 Hz
                self.progress += np.clip(shift @ self.attack, -.04, .08)
                if self.progress > .04:
                    self.progress = 0.
                    self.last_progress = self.age
                    self.attempts = 0

    def walk(self, vx, vy, yaw):
        # Slew the high-level twist only. Keep the ONNX action history unchanged.
        limit = np.array([.025, .025, .16])
        self.cmd += np.clip([vx, vy, yaw] - self.cmd, -limit, limit)
        return 'walk', self.cmd.copy()

    def route(self, to_goal):
        forward = to_goal @ self.attack
        gap = forward - BOX_DEPTH
        left = np.array([-self.attack[1], self.attack[0]])
        # Steer towards the flank early, then turn in as the box approaches.
        via = to_goal + self.lane*.80*BOX_HALF_WIDTH*left - BOX_DEPTH*self.attack
        via += max(0., .20-gap)*self.attack
        blend = ramp(gap, .06, .66) if self.lane else 0.
        direction = ((1-blend)*to_goal/max(.01, np.linalg.norm(to_goal))
                     + blend*via/max(.01, np.linalg.norm(via)))
        return gap, np.arctan2(direction[1], direction[0])

    def shot_heading_bias(self, gap):
        # The lower flank approaches the far goal on a diagonal. The R17
        # kicks do not launch the ball exactly along the body heading.
        # Calibrated separately for each foot using physical ball contacts.
        if self.lane != -1:
            return 0.
        bias = .14 if self.side < 0 else .23
        return bias * (1-ramp(gap, .08, .34))

    def check_progress(self, radius):
        if radius > .21:
            self.last_progress = self.age
        if self.age - self.last_progress > 90 and self.age - self.track.seen <= 5:
            self.attempts += 1
            self.restart_requested = self.attempts > 2
            self.retry_until = self.age + 22
            self.last_progress = self.retry_until
            self.progress = 0.
            self.side = 0

    def decide(self):
        if self.age <= 15 or self.up[2] < .65:
            self.cmd.fill(0.)
            return 'walk', self.cmd.copy()
        if self.kick:
            self.kick -= 1
            return self.foot, np.zeros(3)
        ball = self.track.estimate(self.age)
        if ball is None:
            self.side = 0
            return self.walk(0., 0., 1.35)
        x, y = ball
        radius = np.linalg.norm(ball)
        bearing = np.arctan2(y, x)
        if self.age - self.track.seen > 10:
            return self.walk(0., 0., np.clip(2*bearing, -1., 1.))
        goal = self.track.goal
        if goal is None or self.age - self.track.goal_seen > 200:
            self.side = 0
            return self.walk(0., 0., -1.5 if self.lane > 0 else 1.5)
        to_goal = goal - ball
        gap, heading = self.route(to_goal)
        yaw = np.arctan2(to_goal[1], to_goal[0])
        correction = self.shot_heading_bias(gap)
        yaw += correction
        heading += correction
        # Keep one foot through the final strides, including small centre crossings.
        if gap > .23 or radius > .30 or abs(yaw) > .65 or self.side*y < -.045:
            self.side = 0
        if not self.side and gap < .16 and radius < .23 and abs(yaw) < .4:
            # Select the closer foot from encoder FK, then use its nominal
            # contact lane so the target does not oscillate with every step.
            self.side = 1 if abs(y-self.feet[0, 1]) <= abs(y-self.feet[1, 1]) else -1
        offset = self.side*.042
        error = y - offset
        # A ball in reach during a back-off is not a run-up.
        approaching = self.age >= self.retry_until and self.cmd[0] >= .10
        in_reach = .060 < x <= .085 and abs(error) < .020
        if (approaching and self.side and gap < .12 and abs(yaw) < .24
                and self.age - self.track.seen <= 5 and not self.outgoing and in_reach):
            self.foot = 'kick_left' if self.side > 0 else 'kick_right'
            self.side = 0
            self.kick = 64  # This tick plus 64 more, matching Q/E.
            self.last_progress = self.age + self.kick
            self.cmd.fill(0.)
            return self.foot, np.zeros(3)

        self.check_progress(radius)
        if self.age < self.retry_until:
            self.side = 0
            return self.walk(-.12, np.clip(2*y, -.12, .12), 0.)

        # Turn around the ball when close. Fade to pursuit when it rolls away.
        chase = ramp(radius, .13, .26)
        turn = (1-chase)*heading + chase*bearing
        rate = np.clip(3*turn + (4*error if self.side else 0.), -1.55, 1.55)
        vy = np.clip((4 if self.side else 3)*error - (1-chase)*.10*rate, -.16, .16)
        speed = self.dribble_speed + (self.chase_speed-self.dribble_speed)*chase - .06*bool(self.side)
        lateral = ramp(abs(error), .020, .060) if self.side else ramp(abs(error), .025, .085)
        adjust = max(lateral, ramp(abs(turn), .25, .85),
                     1-ramp(x, .03, .065))
        vx = (1-adjust)*speed + adjust*np.clip(3*(x-.11)+rate*y, -.12, .17)
        return self.walk(vx, vy, rate)
