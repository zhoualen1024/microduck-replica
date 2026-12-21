"""Pixel MLP inference, ground-plane projection and independent camera tracks."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

W, H = 192, 144
NAMES = ('', 'BALL', 'BLUE', 'RED', 'BLUE GOAL', 'RED GOAL')


@lru_cache(maxsize=1)
def lookup():
    # Cache the learned network over quantized RGB for CPU inference.
    weights = json.loads(Path(__file__).with_name('duck_vision_weights.json').read_text())
    w,b,v,c = [np.array(x, dtype=np.float32) for x in weights]
    rgb = np.indices((32,)*3, dtype=np.float32).reshape(3,-1).T
    scores = np.tanh(((rgb*8+3.5)/127.5-1)@w+b)@v+c
    prob = np.exp(scores-scores.max(1,keepdims=True))
    prob /= prob.sum(1,keepdims=True)
    return prob.argmax(1).astype(np.uint8), prob.max(1)


def detect(rgb):
    classes, confidence = lookup()
    r,g,b = (rgb.astype(np.uint16)>>3).transpose(2,0,1)
    ids = (r<<10)+(g<<5)+b
    labels, prob = classes[ids], confidence[ids]
    detections = {}
    for k in range(1,6):
        mask = (labels==k) & (prob>.78)
        if k==1:
            # Reject isolated antialiasing artifacts around beaks and posts.
            p = np.pad(mask.astype(np.uint8),1)
            mask &= sum(p[j:j+H,i:i+W] for j in range(3) for i in range(3)) >= 4
        y,x = np.nonzero(mask)
        if len(x)<4:
            continue
        if k==1:
            mid = np.median(x), np.median(y)
            keep = np.hypot(x-mid[0],y-mid[1]) < max(5,1.4*np.sqrt(len(x)))
            x,y = x[keep],y[keep]
            if len(x)<4:
                continue
        box = tuple(map(int,(x.min(), y.min(), x.max(), y.max())))
        detections[k] = (box, float(prob[y,x].mean()))
    return detections


def project(box, pose, height=.035):
    x0,y0,x1,y1 = box
    u,v = (x0+x1+1-W)/H, (H-y0-y1-1)/H
    ray = pose[3:].reshape(3,3) @ np.array([u,v,-1.])
    if ray[2] >= -.04:
        return None
    return pose[:2] + ray[:2]*((height-pose[2])/ray[2])


# Match the generated texture and stadium geometry.
if __package__:
    from .pitch_dimensions import BOX_DEPTH, BOX_HALF_WIDTH
else:
    from pitch_dimensions import BOX_DEPTH, BOX_HALF_WIDTH


def penalty_line_gap(rgb, pose, attack, goal, ball):
    """Signed distance from the ball to the front line in the attacking direction."""
    # Project white turf markings onto the floor in the local frame.
    h, w = rgb.shape[:2]
    row, col = np.nonzero(rgb.min(axis=2) > 145)
    rays = np.column_stack(((2*col+1-w)/h, (h-2*row-1)/h, -np.ones(len(row))))
    rays = rays @ pose[3:].reshape(3,3).T
    rays = rays[rays[:,2] < -.15]
    points = pose[:2] - rays[:,:2]*(pose[2]/rays[:,2:3])
    left = np.array([-attack[1], attack[0]])
    relative = points - goal
    cross = relative @ left
    depth = relative @ attack
    # A long transverse stripe near the expected penalty line excludes
    # the side lines, the goal line and isolated bright reflections.
    expected = -BOX_DEPTH
    valid = (abs(depth-expected) < .24) & (abs(cross) < BOX_HALF_WIDTH+.06)
    depth, cross = depth[valid], cross[valid]
    if len(depth) < 10:
        return None
    counts, edges = np.histogram(depth, bins=16, range=(expected-.24, expected+.24))
    stripe = abs(depth - (edges[counts.argmax()]+.015)) < .03
    if stripe.sum() < 10 or np.ptp(cross[stripe]) < .16:
        return None
    return np.median(depth[stripe]) + (goal-ball) @ attack

class Track:
    def __init__(self):
        self.position = None
        self.seen = -100
        self.goal = None
        self.goal_seen = -1000
        self.image = None
        self.boxes = {}

    def advance(self, rotation, translation):
        for name in ('position', 'goal'):
            point = getattr(self, name)
            if point is not None:
                setattr(self, name, rotation @ point - translation)

    def goal_estimate(self, tick):
        return self.goal if 0 <= tick-self.goal_seen <= 125 else None

    def update(self, rgb, pose, tick, team):
        self.tile = None
        self.image = rgb
        self.boxes = detect(rgb)
        # Opposing goal bottom edge lies on the local floor.
        goal_class = 5 if team == 0 else 4
        if goal_class in self.boxes:
            (l, _, r, b), _ = self.boxes[goal_class]
            point = project((l,b,r,b), pose, height=0.)
            if point is not None and r-l >= 4:
                self.goal, self.goal_seen = point, tick
        self.distance = None
        if 1 in self.boxes:
            point = project(self.boxes[1][0], pose)
            if point is not None:
                self.position, self.seen = point, tick
                self.distance = np.linalg.norm(point-pose[:2])

    def estimate(self, tick):
        return self.position if 0 <= tick-self.seen <= 40 else None


def sample(game, render):
    """Only RGB crosses from the renderer into the agent."""
    for team, player in enumerate(game.players):
        prefix = 'red_' if team else ''
        cam = game.m.camera(prefix+'head_camera').id
        player.image(render(cam))


def annotate(track, team, size):
    from PIL import Image, ImageDraw
    img = Image.fromarray(track.image).resize((size, 3*size//4))
    draw = ImageDraw.Draw(img)
    scale = size/W
    colors = ['','#ffdd54','#259aff','#ff5656','#55eeff','#ff70aa']
    for k,(box,confidence) in track.boxes.items():
        if k == 2+team:
            continue
        x,y,r,b = [int(v*scale) for v in box]
        draw.rectangle((x,y,r,b), outline=colors[k], width=2)
        if k == 1:
            draw.text((min(x,size-68),max(0,y-15)),f'BALL {confidence:.0%}',
                      fill=colors[k],stroke_width=1,stroke_fill='black')
    from PIL import ImageFont
    status = 'SEARCH'
    if track.distance is not None:
        status = f'{track.distance:.2f} m'
    label = ('BLUE' if team == 0 else 'RED') + '   ' + status
    draw.text((7,6), label, font=ImageFont.load_default(size=max(12,size//17)),
              fill='white',stroke_width=1,stroke_fill='black')
    draw.rectangle((0,0,size-1,img.height-1),outline=colors[team+2],width=3)
    return np.ascontiguousarray(np.asarray(img)[::-1])
