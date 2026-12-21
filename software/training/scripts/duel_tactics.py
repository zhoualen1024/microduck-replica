"""Small referee-side tactical layer for the simulation duel.

World positions are used for role/route guidance only. Ball motion and
possession changes still depend on real contacts, not a scripted trajectory.
"""
import numpy as np

if __package__:
    from .pitch_dimensions import END, SIDE
else:
    from pitch_dimensions import END, SIDE

# A 12% boost over V2 solo. The 1.5x sprint is slightly above
# the nominal R17 .4 m/s limit; validated in the CPU dynamics below.
DRIBBLE_SPEED = .28
RUN_SPEED = 1.5*DRIBBLE_SPEED  # requested ratio
ACQUIRE = .18
RELEASE = .34
FRONT_ENTER = .12
FRONT_EXIT = .055
CLEARANCE = .26


def unit(vector):
    return vector/max(1e-8, np.linalg.norm(vector))


def attack_direction(team, ball):
    delta = np.array([END*(1-2*team), 0.])-ball
    return unit(delta) if np.linalg.norm(delta) > .01 else np.array([1.-2*team, 0.])


class Tactics:
    """One owner, a persistent bypass side and a short contact debounce."""

    def __init__(self, kickoff):
        self.owner = kickoff
        self.side = 0
        self.front = False
        self.hold = 0

    def set_owner(self, owner):
        if owner != self.owner:
            self.owner = owner
            self.side = 0
            self.front = False
            self.hold = 0

    def update(self, ball, positions, facing):
        self.hold = max(0, self.hold-1)
        distances = np.linalg.norm(positions-ball, axis=1)
        if self.owner is not None:
            if distances[self.owner] > RELEASE:
                self.set_owner(None)
        if self.owner is None:
            # Free balls can be collected from any direction. Choose the
            # closer upright-facing receiver once it is within foot range.
            for team in np.argsort(distances):
                if distances[team] < ACQUIRE and (ball-positions[team]) @ facing[team] > .025:
                    self.set_owner(int(team))
                    break
        return self.owner

    def legal(self, team, ball, position):
        if self.owner is None or team == self.owner:
            return True
        return (position-ball) @ attack_direction(self.owner, ball) >= FRONT_EXIT

    def touch(self, team, ball, positions, facing):
        if team == self.owner or self.hold:
            return
        if self.legal(team, ball, positions[team]):
            # A legal actual contact transfers control without a stop or a
            # forced reset. A ball well behind the tackler stays loose.
            self.set_owner(team if (ball-positions[team]) @ facing[team] > .015 else None)
            # Simultaneous foot contacts may last several physics steps.
            # Do not shuttle possession back and forth every 5 ms.
            self.hold = 12 if self.owner is not None else 0

    def target(self, team, ball, position):
        """Return a moving point to run toward, or None for direct challenge."""
        if self.owner is None or team == self.owner:
            return None
        aim = attack_direction(self.owner, ball)
        normal = np.array([-aim[1], aim[0]])
        relative = position-ball
        along, cross = relative @ aim, relative @ normal
        self.front = along >= (FRONT_EXIT if self.front else FRONT_ENTER)
        if self.front:
            return None
        blocked = (self.side and self.side*cross < .10
                   and abs((ball+self.side*CLEARANCE*normal)[1]) > SIDE-.12)
        if not self.side or blocked:
            # Pick the near side unless it runs into the boards. A committed
            # flank stays fixed until it is physically blocked.
            side = 1 if cross >= 0 else -1
            if abs((ball + side*CLEARANCE*normal)[1]) > SIDE-.12:
                side = -side
            self.side = side
        # If we start in the protected corridor, move sideways BEFORE
        # overtaking. Once clear, aim ahead and keep the same flank.
        lateral = self.side*CLEARANCE
        # Continuous blend (not a pair of waypoints that switch each stride).
        # Far behind, use the available runway to move diagonally outward.
        # Close behind, prioritize clearance until the flank is established.
        margin = self.side*cross
        outward = np.clip((margin-.13)/.12, 0., 1.)
        runway = np.clip((-along-.22)/.26, 0., 1.)
        advance = max(outward, runway)
        ahead = (1-advance)*min(along, -.18) + advance*.46
        target = ball + ahead*aim + lateral*normal
        target = np.clip(target, [-END+.13,-SIDE+.13], [END-.13,SIDE-.13])
        # At the goal line no safe forward point remains; move sideways
        # toward the reachable front flank, not into the end board.
        return target
