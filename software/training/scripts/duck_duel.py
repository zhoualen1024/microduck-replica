"""Independent two-player football match, using V2 walking and shooting."""
import numpy as np
import mujoco as mj

if __package__:
    from .duck_dribbler_v2 import DribblerV2, ramp
    from .duck_match import Match, stadium, END, MOUTH, HEIGHT, BALL, HZ
    from .hd1910_sim import Duck
    from .duel_tactics import Tactics, DRIBBLE_SPEED, RUN_SPEED, attack_direction
else:
    from duck_dribbler_v2 import DribblerV2, ramp
    from duck_match import Match, stadium, END, MOUTH, HEIGHT, BALL, HZ
    from hd1910_sim import Duck
    from duel_tactics import Tactics, DRIBBLE_SPEED, RUN_SPEED, attack_direction


class DuelPlayer(DribblerV2):
    """V2 ball control, with simulation-only tactical route guidance."""

    dribble_speed = DRIBBLE_SPEED
    chase_speed = DRIBBLE_SPEED + .06

    def __init__(self, team):
        super().__init__(lane=0, team=team)
        self.label = ('蓝队', '红队')[team]
        self.search_sign = 1 if team == 0 else -1
        self.orbit_side = 0
        self.phase = '争抢足球'
        self.run_target = None
        self.free_ball = None
        self.challenge_aim = None
        self.owner_hint = None

    def status(self):
        if self.kick:
            phase = '射门'
        elif self.age < self.retry_until:
            phase = '重新接球'
        else:
            phase = self.phase
        return f'{self.label} · {phase}'

    def run_to(self, delta, contact=False, limit=RUN_SPEED):
        """Slew walking twist; slow only for close contact or sharp turns."""
        x, y = delta
        radius = np.linalg.norm(delta)
        bearing = np.arctan2(y, x)
        turn = bearing
        if contact and self.challenge_aim is not None:
            chase = ramp(radius, .13, .32)
            direction = chase*delta/max(.001, radius) + (1-chase)*self.challenge_aim
            turn = np.arctan2(direction[1], direction[0])
        rate = np.clip(3*turn, -1.55, 1.55)
        speed = limit
        if contact:
            speed = DRIBBLE_SPEED + (limit-DRIBBLE_SPEED)*ramp(radius, .13, .29)
        # The close lateral step keeps feet out of the protected corridor.
        vx = min(speed, 3*max(0., x))*ramp(np.cos(turn), .05, .85)
        vy = np.clip(2*y, -.18, .18)
        if contact and self.challenge_aim is not None:
            vy = np.clip(3*y-(1-chase)*.10*rate, -.16, .16)
        return self.walk(vx, vy, rate)

    def decide(self):
        if self.kick or self.age <= 15 or self.up[2] < .65:
            return super().decide()
        if self.run_target is not None:
            self.side = self.orbit_side = 0
            self.retry_until = self.age
            self.last_progress = self.age
            self.progress = 0.
            self.phase = '绕前抢位'
            return self.run_to(self.run_target)
        if self.free_ball is not None:
            self.side = self.orbit_side = 0
            self.retry_until = self.age
            self.last_progress = self.age
            self.progress = 0.
            self.phase = '追抢足球'
            return self.run_to(self.free_ball, contact=True)
        if self.age < self.retry_until:
            self.side = self.orbit_side = 0
            ball = self.track.estimate(self.age)
            y = ball[1] if ball is not None else 0.
            return self.walk(-.12, np.clip(2*y, -.12, .12), 0.)
        ball = self.track.estimate(self.age)
        goal = self.track.goal if self.age - self.track.goal_seen <= 200 else None
        if self.owner_hint is not None and (ball is None or self.age-self.track.seen > 10):
            # The simulator's tactical hint can guide re-acquisition through
            # an occlusion, but never writes a camera observation or fires a kick.
            self.phase = '重新接球'
            self.side = self.orbit_side = 0
            return self.run_to(self.owner_hint, contact=True, limit=self.chase_speed)
        if ball is None:
            self.phase = '寻找足球'
            self.side = self.orbit_side = 0
            # Continue turning toward the last remembered location before scanning.
            old = self.track.position
            if old is not None and self.age - self.track.seen <= 65:
                bearing = np.arctan2(old[1], old[0])
                if abs(bearing) > .15:
                    self.search_sign = np.sign(bearing)
            return self.walk(0., 0., 1.35*self.search_sign)
        x, y = ball
        radius = np.linalg.norm(ball)
        bearing = np.arctan2(y, x)
        if abs(bearing) > .25:
            self.search_sign = np.sign(bearing)
        self.phase = '争抢足球' if radius > .23 else '运球'
        if self.age - self.track.seen > 10:
            return super().decide()
        # If the opponent blocks the goal, use the kickoff bearing propagated
        # by the IMU to keep dribbling in the right general direction. It is
        # never sufficient to trigger a shot; V2 still requires a visual goal.
        aim = self.attack.copy() if goal is None else goal-ball
        aim /= max(.001, np.linalg.norm(aim))
        along = ball @ aim
        # A tackle often leaves us on the wrong side of the ball. Circle
        # behind it instead of continuously walking it toward our own goal.
        if radius < .34 and (along < .055 or (self.orbit_side and along < .13)):
            normal = np.array([-aim[1], aim[0]])
            if not self.orbit_side:
                self.orbit_side = -1 if ball @ normal > 0 else 1
            delta = ball-.18*aim+self.orbit_side*.16*normal
            turn = np.arctan2(delta[1], delta[0])
            self.side = 0
            self.phase = '绕球抢位'
            return self.walk(np.clip(2.5*delta[0], -.12, .25)*ramp(np.cos(turn), -.1, .8)
                             if delta[0] > 0 else np.clip(2.5*delta[0], -.12, 0.),
                             np.clip(2.5*delta[1], -.16, .16), np.clip(3*turn, -1.55, 1.55))
        self.orbit_side = 0
        if goal is None:
            self.side = 0
            chase = ramp(radius, .13, .26)
            # Blend unit vectors instead of angles around the ±pi seam.
            direction = (1-chase)*aim + chase*ball/max(.001, radius)
            turn = np.arctan2(direction[1], direction[0]) if np.linalg.norm(direction) > .01 else bearing
            rate = np.clip(3*turn, -1.55, 1.55)
            vy = np.clip(3*y-(1-chase)*.10*rate, -.16, .16)
            adjust = max(ramp(abs(turn), .25, .85), ramp(abs(y), .025, .085),
                         1-ramp(x, .03, .065))
            speed = self.dribble_speed+(self.chase_speed-self.dribble_speed)*chase
            vx = (1-adjust)*speed + adjust*np.clip(3*(x-.11)+rate*y, -.12, .17)
            return self.walk(vx, vy, rate)
        result = super().decide()
        if self.restart_requested:
            # Losing possession is normal in a match. Retry locally; only
            # the referee can restart the shared scene.
            self.restart_requested = False
            self.attempts = 0
        return result


class Duel(Match):
    def __init__(self, args):
        self.duck = Duck(args, stadium(solo=False))
        self.m, self.d = self.duck.m, self.duck.d
        self.trunks = [self.m.body(prefix+'trunk_base').id for prefix in ('', 'red_')]
        self.roots = [self.m.jnt_qposadr[self.m.body_jntadr[body]] for body in self.trunks]
        self.show_cameras = True
        self.football = self.m.geom('football').id
        self.feet = [{self.m.geom(prefix+side+'_foot_collision').id
                      for side in ('left', 'right')} for prefix in ('','red_')]
        self.restart()

    def kickoff(self):
        self.duck.reset()
        self.round += 1
        self.players = [DuelPlayer(team) for team in range(2)]
        self.tracks = [p.track for p in self.players]
        self.age = self.break_time = self.last_move = 0
        self.anchor = np.zeros(2)
        self.control_anchor = np.zeros(2)
        self.previous_owner = None
        first = (self.round-1) % 2
        self.tactics = Tactics(first)
        # Alternate the slight kickoff advantage. Stagger the approaches
        # laterally so the first challenge is not a head-on body collision.
        pair = (self.round-1)//2
        # Alternate between two mirrored kickoff geometries. Both teams get
        # the same starting opportunity, but consecutive rounds aren't clones.
        flank = 1 if pair % 2 == 0 else -1
        defender = [-.72, -.35] if pair % 2 == 0 else [-.66, -.30]
        for team, (root, player) in enumerate(zip(self.roots, self.players)):
            sign = 1 if team == 0 else -1
            position = sign*np.array([-.30, -.07] if team == first else defender)
            position[1] *= flank
            yaw = np.arctan2(-position[1], -position[0])
            self.d.qpos[root:root+2] = position
            self.d.qpos[root+3:root+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
            player.attack = sign*np.array([np.cos(yaw), -np.sin(yaw)])
        self.event = ('蓝队', '红队')[first]+'开球'
        mj.mj_forward(self.m, self.d)

    @property
    def label(self):
        remaining = (self.clock+HZ-1)//HZ
        return f'{self.score[0]} : {self.score[1]}  ·  {remaining//60:02}:{remaining%60:02}  ·  {self.event}'

    def step(self, policies):
        if not self.clock:
            return
        if self.break_time:
            self.break_time -= 1
            if not self.break_time:
                self.kickoff()
            return
        self.age += 1
        self.clock -= 1
        # Both controllers read the same pre-step world, then advance once
        # with all 28 actuators. Each owns its history, pose and camera track.
        ball = self.d.qpos[-7:-5].copy()
        positions = self.d.xpos[self.trunks,:2].copy()
        axes = self.d.xmat[self.trunks].reshape(2,3,3)[:,:2,:2]
        self.tactics.update(ball, positions, axes[:,:,0])
        owner = self.tactics.owner
        if owner != self.previous_owner:
            self.control_anchor = ball.copy()
            self.previous_owner = owner
            if owner is not None:
                self.players[owner].last_progress = self.players[owner].age
        elif owner is not None and (ball[0]-self.control_anchor[0])*(1-2*owner) > .035:
            self.control_anchor = ball.copy()
            self.players[owner].last_progress = self.players[owner].age
            self.players[owner].attempts = 0
        for team, p in enumerate(self.players):
            p.run_target = p.free_ball = p.challenge_aim = p.owner_hint = None
            if team == owner:
                p.owner_hint = (ball-positions[team]) @ axes[team]
            else:
                waypoint = self.tactics.target(team, ball, positions[team])
                if waypoint is not None:
                    p.run_target = (waypoint-positions[team]) @ axes[team]
                else:
                    p.free_ball = (ball-positions[team]) @ axes[team]
                    if owner is not None:
                        p.challenge_aim = attack_direction(team, ball) @ axes[team]
        target = np.concatenate([self.player(team, policies) for team in range(2)])
        self.event = '对战中' if self.tactics.owner is None else ('蓝队','红队')[self.tactics.owner]+'控球'
        if any(p.kick for p in self.players):
            self.event = '射门'
        for _ in range(4):
            prev = self.d.qpos[-7]
            self.duck.substep(target)
            for team, player in enumerate(self.players):
                prefix = 'red_' if team else ''
                player.imu(self.d.sensor(prefix+'imu_ang_vel').data,
                           self.d.sensor(prefix+'imu_accel').data, self.m.opt.timestep)
            bx, by, bz = self.d.qpos[-7:-4]
            # Resolve only actual foot/ball contacts. An illegal rear contact
            # does not transfer tactical ownership; physical collisions stay on.
            for team in range(2):
                if self.tactics.owner != team and any(
                    self.football in c.geom and self.feet[team].intersection(c.geom)
                    for c in self.d.contact
                ):
                    self.tactics.touch(team, np.array([bx, by]), self.d.xpos[self.trunks,:2],
                                       self.d.xmat[self.trunks][:,[0,3]])
            if abs(prev) < END+BALL <= abs(bx) and abs(by) < MOUTH-BALL and bz < HEIGHT-BALL:
                team = int(bx < 0)
                self.score[team] += 1
                self._display_score()
                self.finish_play(('蓝队','红队')[team]+'进球！')
                break
        if np.linalg.norm(self.d.qpos[-7:-5]-self.anchor) > .05:
            self.anchor = self.d.qpos[-7:-5].copy()
            self.last_move = self.age
        if not self.break_time:
            if any(self.d.xmat[body, 8] < .65 for body in self.trunks):
                self.finish_play('倒地 · 重新开球')
            elif self.age-self.last_move > 8*HZ:
                self.finish_play('争抢停滞 · 重新开球')
        if not self.clock:
            self.event = ('平局' if self.score[0] == self.score[1] else
                          '蓝队获胜' if self.score[0] > self.score[1] else '红队获胜')
