"""Physical mouth joint for the HD1910 base-motion simulation model.

Hinge, jaw mass and inertia are adapted from Pollen Robotics' production CAD
export (microduck_rl develop, robot_groundcontact.xml blob 720d1f9b).
The old head frame is different; map the hinge and inertia through the common
top_head_shell mesh frame. Preserve the legacy head's combined inertia at HOME.
"""
import mujoco as mj
import numpy as np

MOUTH_CLOSED = np.deg2rad(-5.)
MOUTH_OPEN = np.deg2rad(30.)
JAW_MASS = .015752


def rotation(q):
    r = np.empty(9)
    mj.mju_quat2Mat(r, np.asarray(q, dtype=float))
    return r.reshape(3, 3)


def tensor(values):
    xx, yy, zz, xy, xz, yz = values
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def packed(i):
    return [i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]


def parallel_axis(mass, p):
    return mass * (np.dot(p, p)*np.eye(3) - np.outer(p, p))


def add_physical_mouth(spec):
    """Add one driven hinge + backlash and move the existing lower jaw meshes."""
    head = spec.body('jaw_soft')
    # Official production head -> old head coordinates, using the shell mesh.
    official_shell_pos = np.array([0., .0044, -.016])
    official_shell_rot = rotation([2**-.5, 2**-.5, 0, 0])
    shell = next(g for g in head.geoms if g.meshname == 'top_head_shell')
    transform = rotation(shell.quat) @ official_shell_rot.T
    pivot = shell.pos + transform @ (np.array([.0401, -.0032, -.016])-official_shell_pos)
    orient = transform @ rotation([0, 2**-.5, 0, 2**-.5])
    axis = orient[:, 2]
    jaw_com = orient @ np.array([-.0351299, -.0140057, -.0386668])
    jaw_i = orient @ tensor([1.62373e-5, 2.13179e-5, 6.43306e-6,
                             -1.32772e-6, -7.95684e-7, -3.11136e-7]) @ orient.T

    # The legacy mass already includes the jaw. Separate the two inertias
    # rather than double-counting the jaw or changing standing CoM.
    combined_mass = float(head.mass)
    combined_com = head.ipos.copy()
    combined_i = tensor(head.fullinertia)
    jaw_pos = pivot + jaw_com
    head_mass = combined_mass-JAW_MASS
    head_com = (combined_mass*combined_com-JAW_MASS*jaw_pos)/head_mass
    head_i = combined_i + parallel_axis(combined_mass, combined_com)
    head_i -= jaw_i + parallel_axis(JAW_MASS, jaw_pos) + parallel_axis(head_mass, head_com)
    if np.min(np.linalg.eigvalsh(head_i)) <= 0:
        raise ValueError("Invalid split head inertia")
    head.mass, head.ipos, head.fullinertia = head_mass, head_com, packed(head_i)
    jaw = head.add_body(name='jaw', pos=pivot, mass=JAW_MASS, ipos=jaw_com,
                        fullinertia=packed(jaw_i), explicitinertial=True)
    jaw.add_joint(name='mouth', type=mj.mjtJoint.mjJNT_HINGE, axis=axis,
                  range=[MOUTH_CLOSED, MOUTH_OPEN], limited=True,
                  default=spec.find_default('chosen_actuator'))
    jaw.add_joint(name='passive_mouth_backlash', type=mj.mjtJoint.mjJNT_HINGE,
                  axis=axis, default=spec.find_default('backlash'))

    # Split original CAD meshes. The soft pads are visible in the old CAD but
    # omitted from its collision model; add their actual mesh surfaces as
    # collision geoms here. Contact friction is an estimated TPU value.
    for g in list(head.geoms):
        if g.meshname in ('jaw', 'jaw_soft'):
            jaw.add_geom(default=g.classname, type=g.type, meshname=g.meshname,
                         pos=g.pos-pivot, quat=g.quat, material=g.material,
                         contype=g.contype, conaffinity=g.conaffinity,
                         group=g.group, friction=g.friction)
            if g.meshname == 'jaw_soft':
                jaw.add_geom(name='lower_beak_pad',
                             default=spec.find_default('collision'), type=g.type,
                             meshname=g.meshname, pos=g.pos-pivot, quat=g.quat,
                             material=g.material, friction=[.9, .005, .0001])
            spec.delete(g)
        elif g.meshname == 'soft_mouth_top':
            head.add_geom(name='upper_beak_pad',
                          default=spec.find_default('collision'), type=g.type,
                          meshname=g.meshname, pos=g.pos, quat=g.quat,
                          material=g.material, friction=[.9, .005, .0001])

    # Appended actuator keeps the legacy 14-actuator ordering exactly.
    actuator = spec.add_actuator(name='mouth', target='mouth',
                                 trntype=mj.mjtTrn.mjTRN_JOINT)
    actuator.set_to_motor()
    # qpos/qvel DOFs are inserted after head_roll + backlash, while controls
    # are appended. Existing keyframes must retain every old leg pose.
    # 7 root DOFs + 9 legacy head/left-leg servo pairs.
    for key in spec.keys:
        if len(key.qpos):
            key.qpos = np.insert(key.qpos, 25, [0., 0.])
        if len(key.qvel):
            key.qvel = np.insert(key.qvel, 24, [0., 0.])
        if len(key.ctrl):
            key.ctrl = np.append(key.ctrl, 0.)
