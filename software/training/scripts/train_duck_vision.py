"""Collect MuJoCo RGB and geometry masks, then fit a tiny pixel classifier."""
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from duck_match import stadium
from hd1910_sim import Duck, ROOT, options

CACHE = ROOT / '.venv/vision-frames.npz'
WEIGHTS = Path(__file__).with_name('duck_vision_weights.json')


def collect():
    rng = np.random.default_rng(404)
    # Include a second shell for occlusion and segmentation examples only.
    duck = Duck(options([]), stadium(solo=False))
    m, d = duck.m, duck.d
    labels = np.zeros(m.ngeom+1, dtype=np.uint8)
    for g in range(m.ngeom):
        mat = m.geom_matid[g]
        if mat >= 0 and any(n in m.mat(mat).name for n in ('shell_material', 'trunk_base_material')):
            labels[g] = 3 if m.mat(mat).name.startswith('red_') else 2
        if m.geom_bodyid[g] == 0 and m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE:
            if m.geom_rgba[g, 0] < .1:
                labels[g] = 4
            elif m.geom_rgba[g, 1] < .2:
                labels[g] = 5
    labels[m.geom('football').id] = 1
    frames, masks, truth, poses = [], [], [], []
    with mj.Renderer(m, height=144, width=192) as renderer:
        for i in range(400):
            team = i%2
            sign = 1-2*team
            cam = m.camera(('red_' if team else '')+'head_camera').id
            offset = 35*team
            other = 35-offset
            yaw = rng.uniform(-.7,.7) + team*np.pi
            d.qpos[offset:offset+2] = [rng.uniform(-1.12,.3)*sign, rng.uniform(-.65,.65)]
            d.qpos[offset+3:offset+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
            d.qpos[duck.q[14*team+6]] = .35+rng.uniform(-.24,.24)
            direction = yaw+rng.uniform(-1.,1.)
            pos = d.qpos[offset:offset+2]
            delta = np.array([np.cos(direction),np.sin(direction)])
            d.qpos[-7:-5] = pos + rng.uniform(.13,1.65)*delta
            d.qpos[other:other+2] = pos + rng.uniform(.25,1.35)*delta + rng.normal(0,.23,2)
            if i%5==0:
                d.qpos[other:other+2] = pos + .48*(d.qpos[-7:-5]-pos)
            if i%9==0:
                d.qpos[-7:-5] = pos-delta
            mj.mj_forward(m,d)
            renderer.update_scene(d,camera=cam)
            renderer.disable_segmentation_rendering()
            frames.append(renderer.render().copy())
            renderer.enable_segmentation_rendering()
            seg = renderer.render()
            masks.append(labels[np.where(seg[:,:,1]==mj.mjtObj.mjOBJ_GEOM,seg[:,:,0],-1)])
            truth.append(d.qpos[-7:-5].copy())
            poses.append(np.r_[d.cam_xpos[cam],d.cam_xmat[cam]])
    np.savez(CACHE, rgb=frames, masks=masks, truth=truth, poses=poses)
    print('Frames:', len(frames), 'class counts:', np.bincount(np.ravel(masks)))


if __name__ == '__main__' and '--collect' in sys.argv:
    collect()


def fit():
    import json
    data = np.load(CACHE)
    rgb = data['rgb'][:320].reshape(-1, 3)
    labels = data['masks'][:320].ravel()
    rng = np.random.default_rng(315)
    # Balance rare markings while keeping enough background and beak pixels.
    ids = np.concatenate([rng.choice(np.flatnonzero(labels==i), n)
                          for i,n in enumerate([180000,45000,30000,30000,30000,30000])])
    # Oversample orange/yellow hard negatives (beak, foot and their edges).
    hard = np.flatnonzero((labels==0) & (rgb[:,0]>rgb[:,1]) & (rgb[:,1]>rgb[:,2]))
    ids = np.r_[ids, rng.choice(hard, 90000)]
    x = rgb[ids].astype(np.float32)/127.5-1
    y = np.eye(6, dtype=np.float32)[labels[ids]]
    weights = [rng.normal(0,.35,(3,24)).astype('f'),np.zeros(24,'f'),
               rng.normal(0,.35,(24,6)).astype('f'),np.zeros(6,'f')]
    mean, var = [np.zeros_like(w) for w in weights], [np.zeros_like(w) for w in weights]
    w,b,v,c = weights
    for step in range(3000):
        idx = rng.integers(len(ids),size=512)
        batch = x[idx]
        hidden = np.tanh(batch@w+b)
        logits = hidden@v+c
        prob = np.exp(logits-logits.max(axis=1,keepdims=True))
        grad = (prob/prob.sum(axis=1,keepdims=True)-y[idx])/len(idx)
        dh = (grad@v.T)*(1-hidden**2)
        for param, g, u, z in zip(weights,[batch.T@dh,dh.sum(0),hidden.T@grad,grad.sum(0)],mean,var):
            u[:] = .9*u+.1*g
            z[:] = .999*z+.001*g*g
            param -= .008*u/(np.sqrt(z)+1e-7)
    WEIGHTS.write_text(json.dumps([a.tolist() for a in weights])+'\n')


if __name__ == '__main__' and '--fit' in sys.argv:
    fit()


def evaluate():
    from duck_vision import detect, project
    data = np.load(CACHE)
    errors, tp, fp, fn = [], 0, 0, 0
    rgb, masks, poses, truth = (data[k][320:] for k in ('rgb','masks','poses','truth'))
    for frame,mask,pose,actual in zip(rgb,masks,poses,truth):
        boxes = detect(frame)
        visible = (mask==1).sum()>=6
        if 1 in boxes:
            box = boxes[1][0]
            x,y,r,b = box
            if visible and (mask[y:b+1,x:r+1]==1).any():
                tp += 1
                point = project(box, pose)
                if point is not None:
                    errors.append(np.linalg.norm(point-actual))
            else:
                fp += 1
                fn += int(visible)
        else:
            fn += int(visible)
    print('Held-out frames',len(rgb),'TP FP FN',tp,fp,fn,'projected', len(errors),
          'median/p90 error (m)',np.percentile(errors,[50,90]))


if __name__ == '__main__' and '--evaluate' in sys.argv:
    evaluate()
