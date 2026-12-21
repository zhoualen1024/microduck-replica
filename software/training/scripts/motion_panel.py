"""Motion Studio controls in logical points, measured from the top left."""

from functools import lru_cache
from pathlib import Path

import numpy as np

WIDTH = 304
ACTION_GROUPS = {'基础动作': 'SWCXJFGTHBNLKD', '花式动作': 'UIOZ1', '足球': 'QEY2MV', '篮球': '3'}
TAB_BOXES = {name: (20+i*66, 107, 85+i*66, 140)
             for i, name in enumerate(ACTION_GROUPS)}


def panel_buttons(tab):
    boxes = {}
    for i, key in enumerate(ACTION_GROUPS[tab]):
        if tab == '基础动作':
            row, col = divmod(i, 2)
            x, y = 17 + col*138, 168 + row*47
            boxes[key] = x, y, x+132, y+40
        elif tab == '足球':
            y = 170 + i*57
            boxes[key] = 17, y, 287, y+47
        else:
            y = 170 + i*65
            boxes[key] = 17, y, 287, y+52
    for i, key in enumerate('APR'):
        boxes[key] = 17+i*90, 548, 106+i*90, 609
    return boxes


LAYOUTS = {name: panel_buttons(name) for name in ACTION_GROUPS}


def ui_scale(width, height):
    return max(.76, min(height/918, width/1470, 1.25))


def hit(tab, x, y):
    for key, (left, top, right, bottom) in (TAB_BOXES | LAYOUTS[tab]).items():
        if left <= x <= right and top <= y <= bottom:
            return key
    return ''


@lru_cache
def font(size, scale):
    from PIL import ImageFont

    paths = ['/System/Library/Fonts/STHeiti Medium.ttc',
             '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
             'C:/Windows/Fonts/msyh.ttc']
    path = next((p for p in paths if Path(p).exists()), None)
    if not path:
        raise RuntimeError('Install Noto Sans CJK to display Chinese labels')
    return ImageFont.truetype(path, round(size*scale))


def icon(draw, cx, cy, key, ink, scale, ratio=1):
    # Draw line icons on a 24-point grid.
    size = scale*ratio
    def point(x, y):
        return round(cx*scale+(x-12)*size), round(cy*scale+(y-12)*size)

    stroke = max(1, round(1.6*scale))

    def line(*points):
        draw.line([point(*p) for p in points], ink, stroke, joint='curve')

    def oval(x, y, r):
        draw.ellipse((point(x-r, y-r), point(x+r, y+r)), outline=ink, width=stroke)

    if key == 'duck':
        line((4,10),(1,8),(5,7),(6,4),(10,3),(13,5),(13,9),(12,12),
             (17,13),(22,11),(21,17),(18,20),(11,21),(6,19),(4,15),(6,11),(4,10))
        line((10,14),(12,17),(17,16))
        oval(8,7,.6)
    elif key == 'V':
        draw.rounded_rectangle((point(1,5), point(16,19)), 2*scale, outline=ink, width=stroke)
        line((16,10),(22,6),(22,18),(16,14))
    elif key in 'QE':
        sign = 1 if key == 'E' else -1
        def foot(x, y):
            return 12+sign*(x-12), y
        line(*(foot(x,y) for x,y in [(3,3),(6,9),(5,13),(2,19),(5,21),(12,15),
                                     (16,13),(14,9),(11,8),(9,2)]))
        line(foot(6,9),foot(10,11),foot(14,9))
        oval(*foot(18,18), 4)
        line(foot(18,15),foot(16,18),foot(20,19))
    elif key == '3':
        oval(8,7,5)
        line((3,7),(13,7))
        line((8,2),(8,12))
        line((13,15),(23,15),(20,22),(16,22),(13,15))
    elif key == '2':
        oval(5,7,2.5)
        oval(19,7,2.5)
        line((2,16),(5,11),(9,16),(6,21))
        line((22,16),(19,11),(15,16),(18,21))
        oval(12,17,2.5)
    elif key == 'M':
        for s in (-1,1):
            line(*[(12+s*x,y) for x,y in [(0,5),(2,2),(5,2),(8,5),(8,7),(10,9),
                 (10,15),(8,17),(8,19),(5,22),(2,22),(0,19),(0,5)]])
            line((12+8*s,7),(12+5*s,8),(12+4*s,11))
            line((12+8*s,17),(12+5*s,15))
            line((12,12),(12+2*s,14))
    elif key == 'P':
        for x in (5,14):
            draw.rounded_rectangle((point(x,4),point(x+5,20)), scale, outline=ink, width=stroke)
    elif key == 'A':
        line((6,4),(20,12),(6,20),(6,4))
    elif key == 'R':
        draw.arc((point(4,5),point(20,21)), 270, 530, ink, stroke)
        line((15,1),(11,5),(15,9))
    elif key in 'UI':
        s = 1 if key == 'I' else -1
        for x in (8,16):
            line((x-s*3,5),(x+s*3,12),(x-s*3,19))
    elif key in 'Z1':
        oval(12,12,6)
        for x in (2,22):
            line((x,8),(x,16))
        line((10,11),(10,13))
        line((14,11),(14,13))
    else:
        oval(17,4,2.5)
        line((4,10),(9,7),(14,8),(9,14),(15,14),(19,19))
        line((9,14),(5,20),(2,20))
        if key in 'YO':
            oval(21,13,2.4)


NOTES = {'1': '宽站姿 · 原地交替踏步', 'Z': '左右摇摆 · 连续两轮',
         'O': '无球摆踢 · 按 0 查看原速', 'G': '只演示低头动作，无夹取物',
         'H': '从倒置开始，退出时重置', 'B': '从前倾 90° 开始', 'N': '从后倾 90° 开始'}


def make_panel(labels):
    from PIL import Image, ImageDraw, ImageFilter

    @lru_cache(maxsize=3)
    def background(h, s, tab):
        img = Image.new('RGB', (round(WIDTH*s), round(h*s)), '#f6f6f0')
        draw = ImageDraw.Draw(img)
        cards = [box for k, box in LAYOUTS[tab].items() if k not in 'APR']
        cards.extend([(17,548,287,612), (17,h-99,287,h-17)])
        for box in cards:
            x,y,r,b = box
            draw.rounded_rectangle((round(x*s), round((y+3)*s), round(r*s), round((b+3)*s)),
                                   12*s, '#dedfd7')
        return img.filter(ImageFilter.GaussianBlur(4*s)), cards

    @lru_cache(maxsize=8)
    def render(height, scale, tab, active, hover, paused, playing, phase, vision, speed):
        width = round(WIDTH*scale)
        # Supersample the thin strokes and corners even on non-Retina displays.
        s = max(3, scale)
        h = height/scale
        base, cards = background(h, s, tab)
        img = base.copy()
        draw = ImageDraw.Draw(img)
        green, dark, muted = '#36a95a', '#303434', '#646968'

        def rect(box, radius, fill, edge=None):
            draw.rounded_rectangle(tuple(round(v*s) for v in box), radius*s,
                                   fill, edge, width=round(s))

        def text(x, y, value, size=15, color=dark, anchor='lm', bold=False):
            draw.text((round(x*s), round(y*s)), value, font=font(size,s), fill=color,
                      anchor=anchor, stroke_width=int(bold))

        def badge(x, y, value, on=False):
            rect((x-10,y-10,x+10,y+10),4,'#58bb77' if on else '#f0f1ee',
                 None if on else '#e7e8e4')
            text(x,y,value,12,'white' if on else dark,'mm')

        for box in cards:
            rect(box,11,'#fbfbf9','#e1e3de')
        text(17,35,'动作控制',25,bold=True)
        icon(draw,25,66,'duck',muted,s,.65)
        text(42,66,'Microduck Studio',15,muted)
        rect((17,103,287,144),21,'#ebede8')
        for name, box in TAB_BOXES.items():
            if tab == name or hover == name:
                rect(box,17,green if tab == name else '#dde5dc')
            text((box[0]+box[2])/2,123,name,15,'white' if tab == name else dark,'mm')
        text(17,528,'播放控制',14)
        for key, box in LAYOUTS[tab].items():
            x,y,r,b = box
            mid = (y+b)/2
            on = key == active or (key == 'A' and playing) or (key == 'P' and paused)
            ink = 'white' if on else dark
            if key in 'APR':
                cx = (x+r)/2
                if key != 'A':
                    rect((x,562,x+1,598),0,'#e7e8e4')
                if hover == key or on:
                    rect((x+3,y+3,r-3,b),9,green if on else '#e7f3e9')
                icon(draw,cx,570,'A' if key == 'P' and paused else key,ink,s,.92)
                badge(cx+26,569,key,on)
                text(cx,594,'继续' if key == 'P' and paused else labels[key],13,ink,'mm')
                continue
            if on or hover == key:
                rect(box,11,green if on else '#e7f3e9',None if on else '#bedbc4')
            compact = r-x < 150
            if not compact:
                icon(draw,x+28,mid,key,ink,s)
            if key == 'V':
                rect((179,mid-12,220,mid+12),12,green if vision else '#dedfdb')
                knob = 208 if vision else 191
                rect((knob-11,mid-11,knob+11,mid+11),11,'white','#d9dbd6')
            text(x+(12 if compact else 50),mid,'显示相机' if key == 'V' else labels[key],
                 14 if compact else 15,ink)
            badge(r-(20 if compact else 26),mid,key,on)

        status = phase or NOTES.get(active,'点击动作或按对应字母键')
        if paused:
            status = '已暂停 · ' + labels[active]
        rect((34,h-81,50,h-65),8,'#dcf2e2')
        rect((37,h-78,47,h-68),5,'#e6a038' if paused else green)
        size = 15
        while font(size,s).getlength(status) > 220*s and size > 10:
            size -= 1
        text(59,h-73,status,size)
        rect((34,h-52,74,h-32),5,'#eeefec')
        text(54,h-42,f'{speed:g}x' if speed%1 else f'{speed:.1f}x',12,dark,'mm')
        text(81,h-42,'+/- 调整倍速     0 恢复实时',13,muted)
        img = img.resize((width,height),Image.Resampling.LANCZOS)
        return np.ascontiguousarray(np.asarray(img)[::-1])
    return render


# Football overlays use the same logical scale as the left control panel.
# All positions are relative to the content area, with a top-left origin.
CAMERA_SIZE = (254, 212)
ROUTE_SIZE = (340, 52)
OVERLAY_MARGIN = 22
ROUTE_LANES = (1, 0, -1)


def soccer_overlay_layout(width, height):
    panel = WIDTH*ui_scale(width, height)
    field = width-panel
    # Reference proportions: camera is 22% and routes 29% of the field width.
    s = min(field/1170, height/790)
    rw, rh = (v*s for v in ROUTE_SIZE)
    route_left = panel + (field-rw)/2
    top = OVERLAY_MARGIN*s
    left = panel + OVERLAY_MARGIN*s
    # Keep the card separate from the centered route strip on narrow windows.
    cw = min(CAMERA_SIZE[0]*s, route_left-left-12*s)
    ch = cw * CAMERA_SIZE[1]/CAMERA_SIZE[0]
    return (left, top, cw, ch), (route_left, top, rw, rh)


def route_segments(rect):
    left, top, width, height = rect
    s = height/ROUTE_SIZE[1]
    for i, lane in enumerate(ROUTE_LANES):
        yield lane, (left+(9+109*i)*s, top+9*s, 100*s, 34*s)


def route_hit(rect, x, y):
    for lane, (left, top, width, height) in route_segments(rect):
        if left <= x < left+width and top <= y < top+height:
            return lane
    return None


@lru_cache(maxsize=24)
def route_strip(width, height, active, hover, shooting=False):
    """A single ivory capsule containing the three route choices."""
    from PIL import Image, ImageDraw

    # Render at high resolution for smooth rounded corners on every display.
    s = 3
    w, h = ROUTE_SIZE
    img = Image.new('RGBA', (w*s, h*s))
    draw = ImageDraw.Draw(img)

    def pill(x, y, pw, ph, fill, edge=None):
        return draw.rounded_rectangle((round(x*s), round(y*s), round((x+pw)*s)-1,
                                       round((y+ph)*s)-1), radius=ph*s/2,
                                      fill=fill, outline=edge, width=s)

    pill(0, 0, w, h, '#edf2e6', '#d4e1cf')
    for lane, (x, y, bw, bh) in route_segments((0, 0, w, h)):
        selected = lane == active
        pill(x, y, bw, bh, '#24b365' if selected else
             '#cdded0' if lane == hover else '#dce5d9')
        label = {1: '上方', 0: '中间', -1: '下方'}[lane] + ('射门点' if shooting else '路线')
        draw.text(((x+bw/2)*s, (y+bh/2)*s), label, font=font(15, s),
                  fill='#f5fff7' if selected else '#34433c', anchor='mm')
    return np.ascontiguousarray(np.asarray(img.resize((width, height), Image.Resampling.LANCZOS))[::-1])


def camera_card(rgb, width, height, *, boxes=None, distance=None, team=0):
    """Camera-only UI: preserve the source aspect and map detections to the crop."""
    from PIL import Image, ImageDraw, ImageFont

    src = Image.fromarray(rgb).convert('RGB')
    iw, ih = src.size
    scale = width/CAMERA_SIZE[0]
    # The reference card is slightly taller than a 4:3 sensor image.
    # Center-crop instead of stretching the ball or detection rectangles.
    zoom = max(width/iw, height/ih)
    sw, sh = round(iw*zoom), round(ih*zoom)
    ox, oy = (sw-width)//2, (sh-height)//2
    img = src.resize((sw, sh), Image.Resampling.BILINEAR).crop(
        (ox, oy, ox+width, oy+height)).convert('RGBA')
    draw = ImageDraw.Draw(img)
    colors = ('', '#ffdb58', '#259aff', '#ff5656', '#55eeff', '#ff70aa')
    for k, (box, confidence) in (boxes or {}).items():
        if k == 2+team:
            continue
        l, t, r, b = box
        x, y, x2, y2 = (round(l*sw/iw-ox), round(t*sh/ih-oy),
                        round(r*sw/iw-ox), round(b*sh/ih-oy))
        draw.rectangle((x, y, x2, y2), outline=colors[k], width=max(1, round(1.5*scale)))
        if k == 1:
            draw.text((max(0, min(x, width-round(65*scale))), max(0, y-round(12*scale))),
                      f'BALL {confidence:.0%}', font=ImageFont.load_default(size=max(8, round(9*scale))),
                      fill=colors[k], stroke_width=1, stroke_fill='#35452a')

    # Translucent caption, rather than a heavy toolbar over the camera feed.
    header = Image.new('RGBA', img.size)
    hd = ImageDraw.Draw(header)
    label = 'CAM · ' + ('BLUE' if team == 0 else 'RED')
    status = f'{distance:.2f} m' if distance is not None else 'SEARCH'
    face = ImageFont.load_default(size=max(9, round(14*scale)))
    left, top = round(10*scale), round(9*scale)
    gap, pad = round(12*scale), round(8*scale)
    label_w, status_w = hd.textlength(label, font=face), hd.textlength(status, font=face)
    hh = round(29*scale)
    hd.rounded_rectangle((left, top, min(width-left, left+2*pad+label_w+gap+status_w), top+hh),
                         radius=5*scale, fill=(45, 49, 49, 162))
    hd.text((left+pad, top+hh/2), label, font=face,
            fill='#a9d8ef' if team == 0 else '#ffb7bf', anchor='lm')
    hd.text((left+pad+label_w+gap, top+hh/2), status, font=face, fill='#f7f7f5', anchor='lm')
    img = Image.alpha_composite(img, header)

    # Supersampled ivory edge and transparent rounded corners.
    aa = 3
    mask = Image.new('L', (width*aa, height*aa))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, mask.width-1, mask.height-1),
                                          radius=13*scale*aa, fill=255)
    mask = mask.resize(img.size, Image.Resampling.LANCZOS)
    edge = Image.new('RGBA', (width*aa, height*aa))
    ImageDraw.Draw(edge).rounded_rectangle((0, 0, edge.width-1, edge.height-1),
                                          radius=13*scale*aa,
                                          outline='#f3f5dc', width=max(1, round(3*scale*aa)))
    img = Image.alpha_composite(img, edge.resize(img.size, Image.Resampling.LANCZOS))
    img.putalpha(mask)
    return np.ascontiguousarray(np.asarray(img)[::-1])
