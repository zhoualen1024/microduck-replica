"""CPU MuJoCo HD1910 simulation. See docs/hd1910-cpu.md."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import onnxruntime as ort

if __package__:
    from .duck_mouth import add_physical_mouth
else:
    from duck_mouth import add_physical_mouth

ROOT = Path(__file__).resolve().parents[1]
ROBOT = ROOT / "src/mjlab_microduck/robot"
CROUCH = ROOT.parents[1] / "docs/motion-plaza/motions/crouch/files/policy.onnx"
CATALOG = ROOT.parent / "training-studio/training_studio/pretrained_models.json"
WALK = next(x for x in json.loads(CATALOG.read_text())
            if x.get("model_file", "").endswith("/walk/policy.onnx")
            and "kissqy" in x["download_url"])


def load_policy(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    inp, = session.get_inputs()
    if inp.shape[-1] != 61 or session.get_outputs()[0].shape[-1] != 14:
        raise ValueError(f"Expected a 61 → 14 policy: {path}")
    return lambda obs: session.run(None, {inp.name: obs[None].astype(np.float32)})[0][0]


def friction(p, velocity, motor, external):
    """Directional M6 budget, following Rhoban BAM 62bd8ce, bam/mjlab.py."""
    s = np.exp(-(np.abs(velocity) / p.dtheta_stribeck) ** p.alpha)
    load = np.abs(p.load_friction_external * external - p.load_friction_motor * motor)
    slow = np.abs(p.load_friction_external_stribeck * external
                  - p.load_friction_motor_stribeck * motor)
    quad = np.where(np.abs(motor) > np.abs(external),
                    p.load_friction_external_quad * external**2,
                    p.load_friction_motor_quad * motor**2)
    return p.friction_base + load + s * (p.friction_stribeck + slow + quad)


class Duck:
    def __init__(self, args, model=None):
        self.args = args
        self.p = p = SimpleNamespace(**json.loads((ROBOT / "hd1910/1910_m6.json").read_text()))
        if model is None:
            spec = mj.MjSpec.from_file(str(ROBOT / "microduck/scene_backlash.xml"))
            add_physical_mouth(spec)
            model = spec.compile()
        self.m = m = model
        m.opt.timestep = .005
        active = m.actuator_trnid[:, 0]
        passive = []
        for j in active:
            name = m.joint(j).name
            prefix = "red_" if name.startswith("red_") else ""
            passive.append(m.joint(f"{prefix}passive_{name[len(prefix):]}_backlash").id)
        self.q, self.v = m.jnt_qposadr[active], m.jnt_dofadr[active]
        self.bq, self.bv = m.jnt_qposadr[passive], m.jnt_dofadr[passive]
        self.trunk = m.body("trunk_base").id
        self.servo_home = m.key("STAND").ctrl.copy()
        self.mouth_index = next((i for i in range(m.nu) if m.actuator(i).name == "mouth"), None)
        self.policy_indices = np.array([i for i in range(m.nu) if i != self.mouth_index])
        self.home = self.servo_home[self.policy_indices].copy()
        # Convert XML position servos to direct torque inputs, without XL330 limits.
        m.actuator_biastype[:] = mj.mjtBias.mjBIAS_NONE
        m.actuator_biasprm[:] = 0
        m.actuator_gainprm[:, 0] = 1
        m.actuator_forcelimited[:] = m.actuator_ctrllimited[:] = False
        m.dof_armature[self.v] = p.armature
        m.dof_damping[self.v] = p.friction_viscous
        m.dof_solref[self.v] = [-5e4, -200]
        m.dof_solimp[self.v] = [.99, .9999, .001, .5, 2]
        self.d = mj.MjData(m)
        mj.mj_setConst(m, self.d)
        self.reset()

    def encoder(self):
        return self.d.qpos[self.q] + self.d.qpos[self.bq]

    def reset(self):
        m, d = self.m, self.d
        mj.mj_resetDataKeyframe(m, d, m.key("STAND").id)
        d.ctrl[:] = 0
        m.dof_frictionloss[self.v] = self.p.friction_base
        mj.mj_forward(m, d)
        self.goal = self.encoder()
        self.queue = deque([self.goal.copy() for _ in range(self.args.delay)])
        self.last = np.zeros(len(self.policy_indices))
        self.voltage = self.args.voltage
        self.current = np.zeros(m.nu)
        self.rng = np.random.default_rng(self.args.seed)

    def substep(self, target, *, mouth=None):
        m, d, p, a = self.m, self.d, self.p, self.args
        if self.mouth_index is not None:
            if len(target) != len(self.policy_indices):
                raise ValueError("Legacy policy must supply 14 joint targets")
            full_target = self.servo_home.copy()
            full_target[self.policy_indices] = target
            j = m.actuator_trnid[self.mouth_index, 0]
            full_target[self.mouth_index] = np.clip(
                self.servo_home[self.mouth_index] if mouth is None else mouth,
                *m.jnt_range[j])
            target = full_target
        self.queue.append(target)
        limit = p.max_velocity * m.opt.timestep
        self.goal += np.clip(self.queue.popleft() - self.goal, -limit, limit)
        speed = d.qvel[self.v]
        motor = d.qfrc_actuator[self.v]
        # Each player has a separate battery in a shared physics world.
        group_size = 15 if self.mouth_index is not None else 14
        loads = np.abs(motor).reshape(-1, group_size).sum(axis=1)
        supply = np.maximum(7., a.voltage - a.drop * loads)
        self.voltage = float(supply[0]) if m.nu == group_size else np.repeat(supply, group_size)
        pwm = np.clip((self.goal - self.encoder()) * a.kp * .166 * p.error_gain_ratio,
                      -a.pwm, a.pwm)
        self.current = (self.voltage * pwm - p.kt * speed) / p.R
        d.ctrl[:] = p.kt * self.current
        # Remove the previous DOF friction constraint from the load estimate.
        rows = d.efc_type == mj.mjtConstraint.mjCNSTR_FRICTION_DOF
        external = d.qfrc_constraint - d.qfrc_bias
        external[d.efc_id[rows]] -= d.efc_force[rows]
        m.dof_frictionloss[self.v] = friction(p, speed, motor, external[self.v])
        mj.mj_step(m, d)

    def observe(self, command):
        d = self.d
        imu = np.r_[d.sensor("imu_ang_vel").data, -d.xmat[self.trunk, 6:9]]
        if self.args.gyro_noise:
            imu[:3] += self.rng.normal(0, self.args.gyro_noise, 3)
        return np.r_[imu, self.encoder()[self.policy_indices] - self.home,
                     (d.qvel[self.v] + d.qvel[self.bv])[self.policy_indices],
                     self.last, command, np.zeros(10)]

    def tick(self, policies, mode, *, twist=None):
        # The crouch policy holds an asymmetric hip roll at command zero.
        # Use the gait policy's zero twist for quiet stance and recovery.
        crouching = mode == "crouch"
        cmd = self.args.speed if mode == "walk" else float(crouching)
        obs = self.observe([cmd, 0., 0.] if twist is None else twist)
        self.last = policies["crouch" if crouching else "walk"](obs)
        target = self.home + self.last * (1. if crouching else .83)
        for _ in range(4):
            self.substep(target)


def auto(i):
    phase = i % 600
    if 100 <= phase < 250:
        return "walk"
    return "crouch" if 325 <= phase < 475 else "stand"


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-solo", action="store_true", help="Use the original Y controller")
    parser.add_argument("--start-standing", action="store_true", help="Start viewer in quiet stance")
    parser.add_argument("--walk", type=Path, default=ROOT / ".venv/hd1910-walk.onnx")
    parser.add_argument("--headless", type=int, default=0, help="seconds without viewer")
    parser.add_argument("--delay", type=int, choices=range(3, 7), default=3, help="5 ms steps")
    parser.add_argument("--seed", type=int, default=0)
    bounds = [
        ("voltage", 7.4, 7., 8.4), ("drop", .1, 0., .2), ("kp", 5., .1, 10.),
        ("pwm", .97, .1, .97), ("speed", .30, 0., .4), ("gyro-noise", 0., 0., 1.)
    ]
    for name, default, low, high in bounds:
        parser.add_argument("--" + name, type=float, default=default)
    args = parser.parse_args(argv)
    for name, _, low, high in bounds:
        if not low <= getattr(args, name.replace("-", "_")) <= high:
            parser.error(f"--{name} must be in [{low}, {high}]")
    if args.headless < 0 or args.seed < 0:
        parser.error("Duration and seed must be nonnegative")
    return args


def viewer(duck, policies):
    import mujoco.viewer

    keys = deque()
    mode, paused, i = ("stand" if duck.args.start_standing else "auto"), False, 0
    with mujoco.viewer.launch_passive(duck.m, duck.d, key_callback=keys.append,
                                      show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.azimuth, v.cam.elevation = .62, 126, -16
        v.cam.lookat[:] = [0, 0, .13]
        print("HD1910 M6 ready", flush=True)
        while v.is_running():
            start = time.monotonic()
            with v.lock():
                while keys:
                    key = keys.popleft()
                    if key == ord("R"):
                        duck.reset()
                        mode, paused, i = "auto", False, 0
                    elif key == ord("P"):
                        paused = not paused
                    elif key in (87, 83, 67, 65):
                        mode = dict(W="walk", S="stand", C="crouch", A="auto")[chr(key)]
                        i = 0
                action = auto(i) if mode == "auto" else mode
                if not paused:
                    duck.tick(policies, action)
                    i += 1
                v.cam.lookat[:2] += .12 * (duck.d.qpos[:2] - v.cam.lookat[:2])
            status = "paused" if paused else mode
            v.set_texts([
                (None, mj.mjtGridPos.mjGRID_TOPLEFT,
                 "HD1910 M6  |  " + status + "  |  " + action,
                 f"{duck.voltage:.2f} V   {duck.args.delay * 5} ms"),
                (None, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                 "W walk   S stand   C crouch   A auto   P pause   R reset",
                 f"Peak now: {max(abs(duck.current)):.2f} A   {max(abs(duck.d.ctrl)):.2f} Nm")
            ])
            v.sync()
            time.sleep(max(0., .02 - (time.monotonic() - start)))


if __name__ == "__main__":
    args = options()
    if not args.walk.exists() or hashlib.sha256(args.walk.read_bytes()).hexdigest() != WALK["sha256"]:
        raise SystemExit("Missing or mismatched walk policy. See docs/hd1910-cpu.md")
    policies = dict(walk=load_policy(args.walk), crouch=load_policy(CROUCH))
    duck = Duck(args)
    if args.headless:
        print("sec mode xyz(m) voltage(V) upright_cos")
        for i in range(args.headless * 50):
            duck.tick(policies, auto(i))
            if not np.isfinite(duck.d.qpos).all() or duck.d.xmat[duck.trunk, 8] < .6:
                raise SystemExit(f"Fall or unstable state at {duck.d.time:.2f}s")
            if i % 50 == 49:
                print(i//50+1, auto(i), duck.d.qpos[:3].round(3), round(duck.voltage, 3),
                      round(float(duck.d.xmat[duck.trunk,8]), 3))
    else:
        viewer(duck, policies)
