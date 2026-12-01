"""Where an Isaac Lab camera is at each frame, and what it sees. numpy and pxr only, so CI runs it.

Isaac Lab spawns a camera at its `prim_path` with `offset` as its local transform, the offset's rotation first turned
into USD's camera convention, OpenGL: looking along -Z, +Y up (isaaclab sensors/camera/camera.py:215-237). When the
prim path is itself a rigid body, the camera goes at `<prim_path>/camera` instead. So a camera hangs under the prim
at its path, or the prim above, and moves with whatever moves that prim:
  * the env origin (`{ENV_REGEX_NS}` alone): it stays where its offset puts it;
  * a robot: the rigid body at or above that prim, placed by forward kinematics over the asset's USD joints
    (usd_joints: each joint's frames, axis and kind, fixed joints included) from the root body's pose and the joint
    values the file holds;
  * a rigid object: the object's root pose.
Anything else is left out with a note, since nothing in the file says where it was.

A frame's pose is the camera's ROS optical frame (looking along +Z, +Y down), as C3D's ROS 2 SDK records a camera on
an optical frame (c3d-sdk-ros2 docs/data-format.md "Reading a sensor pose"), in Isaac's frame here; session/wire turns
it into the scene's axes with every other pose.
"""
import math
import re

import numpy as np

from . import geometry as g

ENV = "{ENV_REGEX_NS}"
FLIP = np.diag([1.0, -1.0, -1.0])  # OpenGL camera <-> ROS optical: 180 degrees about X (isaaclab utils/math.py:1543)


def quat_to_mat(q):
    """(..., 4) xyzw -> (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat_to_quat(m):
    """(..., 3, 3) -> (..., 4) xyzw, w >= 0."""
    from .session.wire import mats_to_quats

    m = np.asarray(m, dtype=np.float64)
    return mats_to_quats(m.reshape(-1, 3, 3)).reshape(m.shape[:-2] + (4,))


def _euler_xyz(a, b, c):
    """Isaac Lab's matrix_from_euler((a, b, c), "XYZ"): Rx(a) Ry(b) Rz(c)."""
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return rx @ ry @ rz


def to_opengl(rot, convention):
    """An offset's rotation (xyzw) in its convention -> USD's camera convention, as Isaac Lab's
    convert_camera_frame_orientation_convention(rot, origin=convention, target="opengl") does it."""
    r = quat_to_mat(rot)
    if convention == "ros":
        r = r @ FLIP
    elif convention == "world":
        r = r @ _euler_xyz(math.pi / 2, -math.pi / 2, 0)
    elif convention != "opengl":
        raise ValueError(f"unknown camera convention {convention!r}")
    return mat_to_quat(r)


def optical_offset(pos, rot, convention):
    """The camera's ROS optical frame in its parent prim: the offset as Isaac Lab spawns it, then the OpenGL -> optical
    turn. -> (position (3,), xyzw (4,))."""
    gl = quat_to_mat(to_opengl(rot, convention))
    return np.asarray(pos, dtype=np.float64), mat_to_quat(gl @ FLIP)


def fov(spawn, width, height):
    """(hfov, vfov) in degrees from a pinhole spawn config, as full angles; (0, 0), "not recorded", otherwise. Isaac
    Lab sets a missing vertical aperture from the image's aspect ratio (camera.py:220-221)."""
    if not spawn or spawn.get("projection", "pinhole") != "pinhole" or not spawn.get("focal_length"):
        return 0.0, 0.0
    f, h_ap = float(spawn["focal_length"]), float(spawn["horizontal_aperture"])
    v_ap = spawn.get("vertical_aperture")
    v_ap = float(v_ap) if v_ap else h_ap * float(height) / float(width)
    return math.degrees(2 * math.atan(h_ap / (2 * f))), math.degrees(2 * math.atan(v_ap / (2 * f)))


def parent_path(prim_path, is_body):
    """The path of the prim a camera hangs under: its own prim path when that is a rigid body (Isaac Lab puts the
    camera at <prim_path>/camera), else the one above."""
    return prim_path if is_body else prim_path.rsplit("/", 1)[0]


def under(path, entity_path):
    """The rest of `path` below an entity's prim path ("" for the entity itself), or None when it isn't below it."""
    if path == entity_path:
        return ""
    return path[len(entity_path) + 1:] if path.startswith(entity_path + "/") else None


def match_prim(stage, root, pattern):
    """The first prim under `root` (in path order) whose path below it matches `pattern` in full, a regex as Isaac Lab
    writes prim paths (e.g. "(Geometry/.*/)?panda_hand"); "" is `root` itself. -> its path, or None."""
    from pxr import Usd

    if pattern == "":
        return root
    rx = re.compile(pattern)
    found = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        rest = under(path, root)
        if rest and rx.fullmatch(rest):
            found.append(path)
    return sorted(found)[0] if found else None


def body_of(sj, path):
    """The rigid body at or above a prim, or None."""
    p = path
    while p and p != "/":
        if p in sj._body_set:
            return p
        p = p.rsplit("/", 1)[0] or "/"
    return None


def relative(sj, frame, path):
    """Prim `path` in prim `frame`, from the stage as authored: (position, xyzw)."""
    p0, q0, _ = sj.world_pose(frame)
    p1, q1, _ = sj.world_pose(path)
    return g.relative(p0, q0, p1, q1)


# -- forward kinematics


def _motion(joint, q):
    """(N,) values -> the joint's motion, (N, 3) and (N, 4): about or along its axis, nothing for a fixed joint."""
    q = np.asarray(q, dtype=np.float64)
    n = len(q)
    axis = np.asarray(joint.axis, dtype=np.float64)
    p, r = np.zeros((n, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    if joint.kind == "revolute":
        r = np.concatenate([np.sin(q / 2)[:, None] * axis, np.cos(q / 2)[:, None]], axis=1)
    elif joint.kind == "prismatic":
        p = q[:, None] * axis
    return p, r


def _inverse(p, q):
    c = g.qconj(np.asarray(q, dtype=np.float64))
    return -g.qrot(c, np.asarray(p, dtype=np.float64)), c


def chain(art, body):
    """[(joint, parent body)] from the articulation's root body down to `body`. Raises KeyError when it isn't in it."""
    up = {}
    for parent, kids in art.children.items():
        for joint, child in kids:
            up[child] = (joint, parent)
    out, b = [], body
    while b != art.root_body:
        if b not in up:
            raise KeyError(body)
        out.append(up[b])
        b = up[b][1]
    return out[::-1]


def body_pose(art, body, root_p, root_q, values):
    """A body's pose, (N, 3) and (N, 4), from the root body's pose and {joint name: (N,) value}: each joint takes
    body1 = body0 . local0 . motion(q) . local1^-1, the relation usd_joints and the readers' joint_values hold."""
    p, q = np.asarray(root_p, dtype=np.float64), np.asarray(root_q, dtype=np.float64)
    for joint, parent in chain(art, body):
        m = _motion(joint, values[joint.name] if joint.movable else np.zeros(len(p)))
        if joint.body0 == parent:
            p, q = g.compose(p, q, *joint.local0)
            p, q = g.compose(p, q, *m)
            p, q = g.compose(p, q, *_inverse(*joint.local1))
        else:
            p, q = g.compose(p, q, *joint.local1)
            p, q = g.compose(p, q, *_inverse(*m))
            p, q = g.compose(p, q, *_inverse(*joint.local0))
    return p, g.normalize(q)
