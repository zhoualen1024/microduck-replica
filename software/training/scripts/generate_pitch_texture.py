"""Run with the training environment's Python. Dimensions in metres."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

# Match the visual slab in metres. PPM controls detail only.
if __package__:
    from .pitch_dimensions import (END, SIDE, BOX_X, BOX_Y, BOX_DEPTH,
                                   GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH,
                                   PENALTY_SPOT, CIRCLE_RADIUS, CORNER_RADIUS)
else:
    from pitch_dimensions import (END, SIDE, BOX_X, BOX_Y, BOX_DEPTH,
                                  GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH,
                                  PENALTY_SPOT, CIRCLE_RADIUS, CORNER_RADIUS)
PPM = 640

def generate(path, seed=17):
    w,h = round(4*END*PPM), round(4*SIDE*PPM)
    rng = np.random.default_rng(seed)
    x = np.arange(w)/PPM - 2*END
    bands = np.floor(x/(END/8)).astype(int)%2
    base = np.array([[54,99,35],[76,119,47]])[bands]
    turf = np.empty((h,w,3),np.uint8)
    for k in range(0,h,64):
        block = turf[k:k+64]
        noise = rng.normal(0,17,block.shape[:2])
        noise += .4*np.roll(noise,1,axis=0)
        block[:] = np.clip(base+noise[:,:,None],0,255)
    img = Image.fromarray(turf)
    # Unmarked repeat tile for the infinite plane. Never tile pitch.png.
    img.crop((w//2,h//2,w//2+round(END*PPM),h//2+round(SIDE*PPM))).save(
        Path(path).with_name('meadow.png'))
    # Supersample the paint mask separately from the turf grain.
    s = 2*PPM
    mask = Image.new('L',(2*w,2*h))
    d = ImageDraw.Draw(mask)
    def rect(x,y,a,b):
        return tuple(round(v) for v in (w+x*s,h+y*s,w+a*s,h+b*s))
    def circle(x,y,r,start=0,end=360,dot=False):
        box = rect(x-r,y-r,x+r,y+r)
        if dot:
            d.ellipse(box,255)
        else:
            d.arc(box,start,end,255,round(.012*s))
    def line(x,y,a,b):
        d.line(rect(x,y,a,b),255,round(.012*s))
    line(0,-SIDE,0,SIDE)
    circle(0,0,CIRCLE_RADIUS)
    circle(0,0,.017,dot=True)
    for sign in (-1,1):
        x = sign*END
        line(x,-SIDE,x,SIDE)
        line(-END,sign*SIDE,END,sign*SIDE)
        for depth,half in ((BOX_DEPTH,BOX_Y),(GOAL_AREA_DEPTH,GOAL_AREA_HALF_WIDTH)):
            a = x-sign*depth
            line(a,-half,a,half)
            for y in (-half,half):
                line(a,y,x,y)
        spot = END-PENALTY_SPOT
        circle(sign*spot,0,.015,dot=True)
        angle = np.degrees(np.arccos((spot-BOX_X)/CIRCLE_RADIUS))
        mid = 180 if sign>0 else 0
        circle(sign*spot,0,CIRCLE_RADIUS,mid-angle,mid+angle)
        for side in (-1,1):
            start = {(1,1): 180, (1,-1): 90, (-1,1): 270, (-1,-1): 0}[sign,side]
            circle(x,side*SIDE,CORNER_RADIUS,start,start+90)
    img.paste((222,232,211),(0,0,w,h),mask.resize(img.size,Image.Resampling.LANCZOS))
    dx,dy = round((END+.37)*PPM), round((SIDE+.27)*PPM)
    img = img.crop((w//2-dx,h//2-dy,w//2+dx,h//2+dy))
    img.save(path,compress_level=2)

if __name__ == '__main__':
    generate(Path(__file__).with_name('pitch.png'))


