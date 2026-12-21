"""Render matched eval_dribble.py trials side by side at half speed."""
import argparse
import math
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from PIL import Image, ImageDraw, ImageFont

from eval_dribble import TASK


def render(first, last, output):
    a, b = np.load(first), np.load(last)
    np.testing.assert_allclose(a["qpos"][0], b["qpos"][0], atol=1e-6)
    np.testing.assert_allclose(a["commands"][0], b["commands"][0], atol=1e-6)
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 1
    model = Scene(cfg.scene, device="cpu").compile()
    data = mj.MjData(model)
    model.geom("terrain").matid[0] = -1
    model.geom("terrain").rgba[:] = [.14, .42, .32, 1]
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.elevation, cam.distance = -25, .86
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    font = ImageFont.load_default(size=21)
    video = imageio_ffmpeg.write_frames(str(output), (1280, 480), fps=25, codec="libx264", quality=8)
    video.send(None)
    try:
        with mj.Renderer(model, 384, 640) as renderer:
            for trial in range(min(3, len(a["duration"]))):
                start = a["qpos"][0, trial]
                cam.azimuth = math.degrees(2 * math.atan2(start[6], start[3])) + 115
                lengths = [round(float(run["duration"][trial] / run["dt"])) for run in (a, b)]
                for tick in range(max(lengths) + 12):
                    frame = Image.new("RGB", (1280, 480), "#10212a")
                    draw = ImageDraw.Draw(frame)
                    for i, run in enumerate((a, b)):
                        idx = min(tick, lengths[i], len(run["qpos"]) - 1)
                        data.qpos[:] = run["qpos"][idx, trial]
                        cam.lookat[:2] = data.qpos[:2] + .08 * a["commands"][0, trial] / np.linalg.norm(a["commands"][0, trial])
                        cam.lookat[2] = .10
                        mj.mj_forward(model, data)
                        renderer.update_scene(data, camera=cam, scene_option=opt)
                        frame.paste(Image.fromarray(renderer.render()), (640*i, 48))
                        x = 640*i + 20
                        draw.text((x, 12), f"{Path((first,last)[i]).stem}   /   Trial {trial+1}   /   0.5x", font=font)
                        done = tick >= lengths[i]
                        if done:
                            draw.text((x+285, 445), f"{run['touches'][trial]} touches   {100*run['progress'][trial]:+.1f} cm",
                                      font=font, fill="#ffbe75")
                        draw.text((x, 445), f"{idx*run['dt']:.2f} s    {'End' if done else 'Running'}", font=font,
                                  fill="#ffbe75" if done else "#72eed2")
                    draw.line((639, 0, 639, 480), fill="#10212a", width=3)
                    video.send(np.asarray(frame).tobytes())
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("first", "last", "output"):
        parser.add_argument(arg, type=Path)
    render(**vars(parser.parse_args()))
