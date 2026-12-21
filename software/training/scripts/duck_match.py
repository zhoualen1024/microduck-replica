"""Solo dribbling drills on the MuJoCo football pitch."""
import numpy as np
import mujoco as mj

if __package__:
    from .duck_agent import Dribbler, camera_mount
    from .duck_dribbler_v2 import DribblerV2
    from .hd1910_sim import Duck, ROBOT
    from .pitch_dimensions import END, SIDE, BOX_X, BOX_Y, V1_LENGTH, V1_WIDTH
else:
    from duck_agent import Dribbler, camera_mount
    from duck_dribbler_v2 import DribblerV2
    from hd1910_sim import Duck, ROBOT
    from pitch_dimensions import END, SIDE, BOX_X, BOX_Y, V1_LENGTH, V1_WIDTH

MOUTH, HEIGHT, BALL = .22, .23, .035
TEAMS = ([.05, .38, 1, 1], [1, .10, .12, 1])
HZ = 50


def stadium(solo=True):
    spec = mj.MjSpec.from_file(str(ROBOT / 'microduck/scene_backlash.xml'))
    world = spec.worldbody
    if not solo:
        rival = mj.MjSpec.from_file(str(ROBOT / 'microduck/robot_allcollisions_backlash.xml'))
        spec.attach(rival, prefix='red_', frame=world.add_frame())
    grass = spec.texture('groundplane')
    from pathlib import Path
    grass.builtin = mj.mjtBuiltin.mjBUILTIN_NONE
    grass.file = str(Path(__file__).with_name('pitch.png').resolve())
    mat = spec.material('groundplane')
    mat.texuniform = False
    mat.texrepeat = [1,1]
    mat.specular = mat.reflectance = 0
    # Keep the infinite collision plane plain. Only this finite slab carries paint.
    floor = spec.geom('floor')
    # Tile only the unpainted grass. One period spans eight mowing stripes.
    spec.add_texture(name='meadow',type=mj.mjtTexture.mjTEXTURE_2D,
                     file=str(Path(__file__).with_name('meadow.png').resolve()))
    meadow = spec.add_material(name='meadow',texuniform=True,
                               texrepeat=[2/END,2/SIDE],specular=0,reflectance=0)
    meadow.textures[int(mj.mjtTextureRole.mjTEXROLE_RGB)] = 'meadow'
    floor.material = 'meadow'
    world.add_geom(name='pitch_visual',type=mj.mjtGeom.mjGEOM_BOX,
                   size=[END+.37,SIDE+.27,.001],pos=[0,0,-.0009],
                   material='groundplane',contype=0,conaffinity=0)
    light = spec.lights[0]
    light.dir = [.105, -.12, -1]
    light.diffuse = [.54,.53,.50]
    light.specular = [.09]*3
    spec.visual.headlight.diffuse = [.19]*3
    spec.visual.headlight.ambient = [.39,.40,.42]
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.shadowclip = 1.5
    white = [.94, 1, .96, 1]

    def line(a, b, radius=.004, color=white, solid=False):
        world.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b],
                       size=[radius, 0, 0], rgba=color,
                       contype=int(solid), conaffinity=int(solid))

    # Invisible collision boards and lid keep airborne shots in play.
    roof, thickness = .65, .012

    def wall(pos, size):
        world.add_geom(type=mj.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                       rgba=[0, 0, 0, 0], priority=1, solref=[.01, .7],
                       friction=[.08, .001, .0001])

    wall([0, 0, roof+thickness], [END, SIDE, thickness])
    for sign, color in zip((-1, 1), TEAMS):
        color = [.03, .9, 1., 1] if sign < 0 else [1., .08, .55, 1]
        x, back = sign*END, sign*(END+.135)
        wall([0, sign*(SIDE+thickness), roof/2], [END+2*thickness, thickness, roof/2])
        end_x = sign*(END+thickness)
        for flank in (-1, 1):
            wall([end_x, flank*(SIDE+MOUTH)/2, roof/2],
                 [thickness, (SIDE-MOUTH)/2, roof/2])
            wall([(x+back)/2, flank*(MOUTH+thickness), HEIGHT/2],
                 [abs(back-x)/2, thickness, HEIGHT/2])
        wall([end_x, 0, (roof+HEIGHT)/2], [thickness, MOUTH, (roof-HEIGHT)/2])
        wall([(x+back)/2, 0, HEIGHT+thickness], [abs(back-x)/2, MOUTH, thickness])
        for y in (-MOUTH, MOUTH):
            line([x, y, 0], [x, y, HEIGHT], .009, color, True)
            line([x, y, HEIGHT], [back, y, HEIGHT], .005, color)
            line([back, y, 0], [back, y, HEIGHT], .005, color)
        line([x, -MOUTH, HEIGHT], [x, MOUTH, HEIGHT], .009, color, True)
        for y in np.linspace(-MOUTH, MOUTH, 23):
            line([back, y, 0], [back, y, HEIGHT], .00085)
            line([back, y, HEIGHT], [x, y, HEIGHT], .00085)
        for z in np.linspace(.025, HEIGHT, 12):
            line([back, -MOUTH, z], [back, MOUTH, z], .00085)
        world.add_geom(type=mj.mjtGeom.mjGEOM_BOX, pos=[back, 0, HEIGHT/2],
                       size=[.003, MOUTH, HEIGHT/2], rgba=[*color[:3], .12])
        # Fine mesh across roof and sides, visual only.
        for u in np.linspace(x, back, 8):
            line([u,-MOUTH,HEIGHT], [u,MOUTH,HEIGHT], .0008)
            for y in (-MOUTH,MOUTH):
                line([u,y,0], [u,y,HEIGHT], .0008)
        for z in np.linspace(.02,HEIGHT,12):
            for y in (-MOUTH,MOUTH):
                line([x,y,z], [back,y,z], .0008)

    # Visual only. Local +y points away from the field on all four sides.
    cream, ivory = [1,.92,.77], [1,.98,.86]
    blue, gold, rose = [.035,.68,.96], [1,.78,.035], [1,.27,.42]
    ink = [.045,.081,.14]
    for key,rgb in (('aqua',blue),('sun',gold),('coral',rose),('cyan_led',blue),('pink_led',rose)):
        spec.add_material(name=key,rgba=[*rgb,1],emission=.55 if key.endswith('led') else .26,
                          specular=.08)
    X,Y = END+.33,SIDE+.225
    # Stretch only bench spacing/length and the coloured panels along the
    # expanded perimeter; keep spectator bodies, seats and goal dimensions.
    long_scale = X/(V1_LENGTH/2+.33)
    short_scale = Y/(V1_WIDTH/2+.225)
    for side,(nx,ny,radius,half) in enumerate(((0,1,Y,X),(0,-1,Y,X),
                                               (-1,0,X,Y),(1,0,X,Y))):
        def block(u,v,z,w,d,h,color,name=''):
            paint = {id(blue):'aqua',id(gold):'sun',id(rose):'coral'}.get(id(color),'')
            if name:
                paint = 'cyan_led' if color is blue else 'pink_led'
            world.add_geom(name=name,type=mj.mjtGeom.mjGEOM_BOX,
                           pos=[ny*u+nx*(radius+v),-nx*u+ny*(radius+v),z],
                           size=[w/2,d/2,h/2] if ny else [d/2,w/2,h/2],
                           material=paint,rgba=[*color,1],contype=0,conaffinity=0)
        n = 8 if ny else 6
        step = 2*(half-.065)/n
        for i in range(n):
            block((i-(n-1)/2)*step,0,.07,step-.001,.09,.14,cream)
        if nx:
            for u in (-.71,0,.71):
                block(u*short_scale,-.051,.074,.46*short_scale,.014,.094,blue if nx<0 else rose)
        else:
            for u in (-half,half):
                block(u,0,.082,.145,.145,.164,gold)
        # Thin freestanding benches. All dimensions in metres, local -v faces play.
        frame, joint = [.36,.49,.62], [.24,.26,.29]
        pads = ([.39,.72,.94], [1,.81,.23], [1,.51,.63])
        def limb(a,b,r,color):
            def xyz(u,v,z):
                return [ny*u+nx*(radius+v),-nx*u+ny*(radius+v),z]
            world.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE,fromto=xyz(*a)+xyz(*b),
                           size=[r,0,0],rgba=[*color,1],contype=0,conaffinity=0)

        for sign in (-1,1):
            stretch = long_scale if ny else short_scale
            center = sign*(1.035 if ny else .579)*stretch
            width = (1.43 if ny else 1.105)*stretch
            trim = frame if ny else (blue if nx<0 else rose)
            block(center,.226,.069,width,.194,.033,cream)
            block(center,.135,.056,width,.016,.039,trim)
            block(center,.311,.115,width,.033,.074,cream)
            for end in (-1,1):
                block(center+end*(width-.038)/2,.225,.088,.038,.202,.176,frame)
                block(center+end*width*.33,.223,.027,.039,.14,.054,frame)
            riders = [(0, 1 if sign>0 else (0 if nx<0 else 2))]
            if ny:
                riders = [(-.135,0)] if sign<0 else [(-.245,1),(.225,2)]
            for slot,pad in zip((-.342,0,.342),pads):
                if all(abs(slot-seat)*width>.16 for seat,_ in riders):
                    block(center+slot*width,.209,.097,.122,.098,.023,pad)
            for seat,index in riders:
                u = center+seat*width
                color = (blue,gold,rose)[index]
                block(u,.184,.105,.092,.069,.039,joint)
                block(u,.185,.173,.102,.057,.104,color)
                block(u,.185,.234,.035,.036,.02,joint)
                block(u,.18,.277,.098,.066,.076,ivory)
                block(u,.145,.276,.082,.007,.048,ink)
                for k in (-1,1):
                    block(u+k*.019,.14,.277,.011,.004,.014,ivory)
                    x = u+k*.028
                    limb((x,.164,.113),(x,.108,.096),.014,ivory)
                    limb((x,.108,.096),(x,.097,.061),.012,joint)
                    block(x,.088,.059,.032,.043,.019,ivory)
                    # One cheering spectator on each side.
                    wave = sign==(-1 if ny or nx<0 else 1) and k==sign
                    hand = (u+k*.126,.176,.313) if wave else (u+k*.064,.148,.137)
                    limb((u+k*.057,.183,.209),hand,.013,color)
                    block(*hand,.03,.03,.031,ivory)
        if side==0:
            block(0,.215,.093,.029,.04,.186,ink)
            block(0,.215,.212,.385,.045,.221,ink)
            for team,c in enumerate((blue,rose)):
                for k,(dx,dz) in enumerate(((0,1),(1,.5),(1,-.5),(0,-1),
                                            (-1,-.5),(-1,.5),(0,0))):
                    block((team-.5)*.168+dx*.038,.189,.212+dz*.067,
                          .072 if not dx else .019,.009,.019 if not dx else .063,
                          c,f'score_{team}_{k}')
    ball = world.add_body(name='ball', pos=[0, 0, BALL])
    ball.add_freejoint()
    ball.add_geom(name='football', type=mj.mjtGeom.mjGEOM_SPHERE, size=[BALL, 0, 0],
                  mass=.015, rgba=[1, .42, .015, 1], friction=[.5, .005, .0001])
    # Only turf contact resists rolling. Keep foot and wall impacts independent.
    spec.add_pair(geomname1='floor', geomname2='football', condim=6,
                  friction=[1., 1., .005, .0021, .0021])
    m = spec.compile()
    for team in range(2):
        m.geom(f'score_{team}_6').rgba[3] = 0
    # Correct the export's backwards optical axis. Wide-angle simulated lenses.
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, camera_mount().ravel())
    m.cam_quat[:] = quat
    m.cam_fovy[:] = 90
    for prefix, color in zip(('', 'red_'), TEAMS):
        if solo and prefix:
            continue
        for name in ('left_shell', 'right_shell', 'trunk_base', 'top_head_shell', 'bottom_head_shell'):
            m.mat(prefix + name + '_material').rgba[:] = color
    stand = m.key('STAND')
    if solo:
        return m
    stand.qpos[35:70] = stand.qpos[:35]
    stand.ctrl[14:] = stand.ctrl[:14]
    stand.qpos[0], stand.qpos[35] = -.54, .54
    stand.qpos[38:42] = [0, 0, 0, 1]
    return m


class Match:
    def __init__(self, args):
        self.routes = np.random.default_rng()
        self.controller = Dribbler if getattr(args, "legacy_solo", False) else DribblerV2
        self.duck = Duck(args, stadium())
        self.m, self.d = self.duck.m, self.duck.d
        self.show_cameras = True
        self.restart()

    def _display_score(self):
        segments = ('012345','12','01643','01236','5612','05623','056234','012','0123456','012356')
        for team,score in enumerate(self.score):
            for k in range(7):
                self.m.geom(f'score_{team}_{k}').rgba[3] = float(str(k) in segments[score%10])

    def restart(self):
        self.score = [0, 0]
        self._display_score()
        self.clock = 60*HZ
        self.round = 0
        self.kickoff()

    def kickoff(self, lane=None):
        self.duck.reset()
        self.round += 1
        if lane is None:
            lane = int(self.routes.choice([-1, 0, 1]))
        self.players = [self.controller(lane)]
        self.tracks = [p.track for p in self.players]
        self.age = self.break_time = 0
        self.event = '中圈开球'
        self.last_move = 0
        self.anchor = np.zeros(2)
        player = self.players[0]
        yaw = {1: .47, 0: 0., -1: -.45}[player.lane]
        # The nominal kickoff bearing is known before the first camera frame.
        # This is a local prior; the agent subsequently updates it with its gyro.
        player.attack = np.array([np.cos(yaw), -np.sin(yaw)])
        self.d.qpos[:2] = -.28*np.array([np.cos(yaw), np.sin(yaw)])
        self.d.qpos[3:7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        self.event = player.label + ' · 中圈开球'
        mj.mj_forward(self.m, self.d)

    def player(self, team, policies):
        # Sensor adapter: expose only this robot's own encoder and gyro signals.
        x = self.duck
        sl = slice(14*team, 14*(team+1))
        gyro = self.d.sensor(('red_' if team else '')+'imu_ang_vel').data.copy()
        if x.args.gyro_noise:
            gyro += x.rng.normal(0, x.args.gyro_noise, 3)
        return self.players[team].act(self.d.qpos[x.q[sl]] + self.d.qpos[x.bq[sl]],
                                      self.d.qvel[x.v[sl]] + self.d.qvel[x.bv[sl]],
                                      gyro, policies)

    def finish_play(self, event):
        self.event = event
        self.break_time = 55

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
        target = self.player(0, policies)
        self.event = self.players[0].status()
        for _ in range(4):
            prev = self.d.qpos[-7]
            self.duck.substep(target)
            self.players[0].imu(self.d.sensor('imu_ang_vel').data,
                                self.d.sensor('imu_accel').data, self.m.opt.timestep)
            bx, by, bz = self.d.qpos[-7:-4]
            if (abs(prev) < END+BALL <= abs(bx)
                    and abs(by) < MOUTH-BALL and bz < HEIGHT-BALL):
                team = int(bx < 0)
                self.score[team] += 1
                self._display_score()
                self.finish_play(('蓝队','红队')[team]+'进球！')
                break
        if np.linalg.norm(self.d.qpos[-7:-5]-self.anchor) > .05:
            self.anchor = self.d.qpos[-7:-5].copy()
            self.last_move = self.age
        player = self.players[0]
        reset = isinstance(player, DribblerV2) and (
            player.restart_requested or self.d.xmat[self.duck.trunk, 8] < .65)
        if not self.break_time and (reset or self.age-self.last_move > 8*HZ):
            self.finish_play('重新开球')
        if not self.clock:
            self.event = f'训练结束 · 进球 {self.score[0]}'
