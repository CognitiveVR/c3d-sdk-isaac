"""An episode rebuilt from C3D: the recipe (session/recipe.py, version 2 or 3) and the decoded pose stream
(pose/decode.py).

    ep = rebuild(values, poses)     # values: recipe.read(...); poses: decode.objects(...)
    ep.key, ep.attrs, ep.datasets, ep.dataset_attrs, ep.notes

What the recipe carries comes back exact: every dataset of an Isaac Lab episode but its poses and camera images (recipe
`basic` also leaves out the velocities; version 2 kept only actions, initial state and velocities), and its attributes;
the Episode Recorder's time track and attributes. Poses come from the pose stream, within its steps (0.05 mm, 0.0115°):
  * Isaac Lab: each robot's root_pose from its j 0, and its joint_position by inverting the rig its pose was encoded
    with (local = pre . motion(q) . post, so motion = pre^-1 . local . post^-1, then the angle about or offset along
    the axis); rigid objects' root_pose from j 0. Quaternions keep the sign of the episode's initial state, sample to
    sample.
  * Episode Recorder: every recorded body's world pose, a robot's from its root pose and joint values through the
    snapshot's joint frames (the reader's joint_values, inverted); other rigid bodies and Xforms from j 0.
Each decoded sample finds its step by time (the recipe's t0_us plus the step's time as the reader made it). A step the
pose stream doesn't hold (a sample that wasn't finite, so wasn't sent) comes back NaN, and the notes say so.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .. import geometry as G
from ..models.rig import motion
from ..session import wire as W


class RebuildError(ValueError):
    pass


NEEDS_V2 = "uploaded before recipe version 2, so C3D doesn't hold its kinematics: upload the file again to rebuild it"


@dataclass
class Rebuilt:
    recorder: str
    key: str
    attrs: dict
    datasets: dict  # path in the episode's group -> ndarray
    dataset_attrs: dict = field(default_factory=dict)  # path -> attrs (Episode Recorder)
    notes: list = field(default_factory=list)
    file_facts: dict = field(default_factory=dict)  # what the file around it holds: env_args, format_version, ...


# -- frames


def from_wire_pos(p):
    """The inverse of wire.pos: (-y, z, x) -> (x, y, z)."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 2], -p[..., 0], p[..., 1]], axis=-1)


def from_wire_quat(q):
    """The inverse of wire.quat: (-y, z, x, -w) -> (x, y, z, w)."""
    q = np.asarray(q, dtype=np.float64)
    return np.stack([q[..., 2], -q[..., 0], q[..., 1], -q[..., 3]], axis=-1)


def _mats(p, q):
    """(N, 3), (N, 4) xyzw -> (N, 4, 4)."""
    x, y, z, w = np.moveaxis(q, -1, 0)
    m = np.tile(np.eye(4), (len(p), 1, 1))
    m[:, 0, :3] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1)
    m[:, 1, :3] = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1)
    m[:, 2, :3] = np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    m[:, :3, 3] = p
    return m


def joint_value(link, local):
    """A rig link's joint value from its child-in-parent transforms (N, 4, 4), Isaac frame."""
    m = np.linalg.inv(np.asarray(link["pre"])) @ local
    if link.get("post") is not None:
        m = m @ np.linalg.inv(np.asarray(link["post"]))
    a = np.asarray(link["axis"], dtype=np.float64)
    a = a / np.linalg.norm(a)
    if link["type"] == "prismatic":
        return m[:, :3, 3] @ a
    q = W.mats_to_quats(m[:, :3, :3])
    return 2 * np.arctan2(q[:, :3] @ a, q[:, 3])


def _branch(v, lower, upper, near):
    """Revolute values: unwrapped over time, on the 2*pi branch that puts the first finite sample inside the limits,
    nearest `near` (as readers/episode_recorder.py picks one)."""
    ok = np.isfinite(v)
    if not ok.any():
        return v
    v = v.copy()
    v[ok] = np.unwrap(v[ok])
    first = v[ok][0]
    lo = -math.inf if lower is None else float(lower)
    hi = math.inf if upper is None else float(upper)
    k = min(range(-4, 5), key=lambda k: (not (lo - 1e-3 <= first + 2 * np.pi * k <= hi + 1e-3),
                                         abs(first + 2 * np.pi * k - near)))
    return v + 2 * np.pi * k


def _signs(q, anchor=None):
    """xyzw quaternions (N, 4) with the sign of the one before, the first nearest `anchor` (else w >= 0)."""
    q = q.copy()
    prev = anchor
    for i in range(len(q)):
        if not np.isfinite(q[i]).all():
            continue
        if (prev is not None and q[i] @ prev < 0) or (prev is None and q[i, 3] < 0):
            q[i] = -q[i]
        prev = q[i]
    return q


def _float(v):
    return None if v is None else float(v)  # recipe JSON writes an infinite limit as "inf"


# -- samples to steps


def _place(t_steps, t, groups):
    """Decoded samples -> per step, by time: {(j, g): (n, C)} with NaN where the stream holds no sample."""
    n = len(t_steps)
    idx = np.searchsorted(t_steps, t)
    ok = (idx < n) & (t_steps[np.minimum(idx, n - 1)] == t)
    out = {}
    for k, v in groups.items():
        a = np.full((n, v.shape[1]), np.nan)
        a[idx[ok]] = v[ok]
        out[k] = a
    return out, int((~ok).sum())


def _step_times(values):
    """Each step's time in the pose stream (epoch µs), as the reader and session.build made it."""
    attrs = values["episode"]["attrs"] or {}
    t0 = values.get("t0_us")
    if t0 is None:
        raise RebuildError(NEEDS_V2)
    if values["recorder"] == "isaaclab":
        n = int(attrs["num_samples"])
        rel = np.round(np.arange(n) * float(values["facts"]["step_s"]) * 1e6).astype(np.int64)
    else:
        group = next(t["group"] for t in values["recorder_manifest"]["tracks"] if t.get("type") == "sim_time")
        sim = np.asarray(values[f"{group}/sim_time"], dtype=np.float64)
        rel = np.round((sim - sim[0]) * 1e6).astype(np.int64)
    return int(t0) + rel


def _objects(values, poses, t_steps, notes):
    """{object id: {"kind", "root": (n, 7) xyzw, "q": {joint: (n,)}}} from the pose stream, Isaac frame."""
    kin = values["kinematics"]
    out = {}
    for o in kin["objects"]:
        mid = o.get("manifest_id")
        if mid is None or mid not in poses:
            notes.append(f"{o['name']}: no pose in C3D (it had no finite samples, or none came back)")
            continue
        placed, extra = _place(t_steps, *poses[mid])
        if extra:
            notes.append(f"{o['name']}: {extra} pose samples at times that aren't this episode's steps, left out")
        if (0, "p") not in placed or (0, "r") not in placed:
            raise RebuildError(f"{o['name']}: the pose stream has no root pose")
        root = np.concatenate([from_wire_pos(placed[(0, "p")]), from_wire_quat(placed[(0, "r")])], axis=1)
        q = {}
        robot = kin["robots"].get(o["id"])
        if o["kind"] == "robot" and robot is not None:
            for link in robot["rig"]["links"][1:]:
                p, r = placed.get((link["j"], "p")), placed.get((link["j"], "r"))
                if p is None or r is None:
                    continue
                q[link["joint"]] = joint_value(link, _mats(from_wire_pos(p), from_wire_quat(r)))
        missing = int((~np.isfinite(root).all(axis=1)).sum())
        if missing:
            notes.append(f"{o['name']}: {missing} of {len(t_steps)} steps have no pose in C3D (not finite when "
                         "uploaded); they come back as NaN")
        out[o["id"]] = {"kind": o["kind"], "name": o["name"], "root": root, "q": q}
    return out


# -- Isaac Lab


def _isaac_lab(values, objs, notes):
    kin, facts = values["kinematics"], values["facts"]
    xyzw = facts.get("format_version") is not None
    attrs = dict(values["episode"]["attrs"] or {})
    data = {k: v for k, v in values.items() if isinstance(v, np.ndarray)}  # actions, initial_state/..., velocities

    def pose_out(root, anchor_path):
        anchor = data.get(anchor_path)
        a = None
        if anchor is not None:
            a = np.asarray(anchor[0, 3:7], dtype=np.float64)
            a = a if xyzw else G.wxyz_to_xyzw(a)
        q = _signs(root[:, 3:], a)
        q = q if xyzw else q[:, [3, 0, 1, 2]]
        return np.concatenate([root[:, :3], q], axis=1).astype(np.float32)

    for oid, o in objs.items():
        kind = "articulation" if o["kind"] == "robot" else "rigid_object"
        base = f"states/{kind}/{oid}"
        data[f"{base}/root_pose"] = pose_out(o["root"], f"initial_state/{kind}/{oid}/root_pose")
        if kind != "articulation":
            continue
        robot = kin["robots"].get(oid)
        if robot is None:
            raise RebuildError(f"{oid}: the recipe has no rig for it. " + NEEDS_V2)
        init = data.get(f"initial_state/articulation/{oid}/joint_position")
        cols = []
        for i, j in enumerate(robot["joints"]):
            v = o["q"].get(j["name"])
            if v is None:
                notes.append(f"{oid}: joint {j['name']} isn't in the model's rig, so C3D doesn't hold it; NaN")
                v = np.full(len(o["root"]), np.nan)
            elif j["kind"] == "revolute":
                near = float(init[0, i]) if init is not None and init.shape[-1] > i else 0.0
                v = _branch(v, _float(j["lower"]), _float(j["upper"]), near)
            cols.append(v)
        data[f"states/articulation/{oid}/joint_position"] = np.stack(cols, axis=1).astype(np.float32) if cols else \
            np.zeros((len(o["root"]), 0), dtype=np.float32)
    velocities = [k for k in data if k.endswith(("/joint_velocity", "/root_velocity")) and k.startswith("states/")]
    if not velocities:
        notes.append("no velocities: the session was uploaded with recipe basic, so the rebuilt states can't be "
                     "checked with replay_demos.py --validate_states (upload with recipe full for that)")
    left = values.get("left_out")
    if left is None:
        notes.append("uploaded before recipe version 3, so C3D doesn't hold its obs or processed_actions: upload the "
                     "file again, or copy the original file")
    notes += [f"{p} isn't rebuilt: {why}" for p, why in (left or {}).items()]
    file_facts = {"env_args": values.get("env_args"), "format_version": facts.get("format_version"),
                  "task": facts.get("task")}
    return Rebuilt("isaaclab", values["episode"]["key"], attrs, data, {}, notes, file_facts)


# -- Episode Recorder


def _tree_worlds(tree, root, q, n):
    """{body: ((n, 3), (n, 4))} world poses of every body of a robot, from its root body's and its joint values."""
    worlds = {tree["root_body"]: (root[:, :3], root[:, 3:])}
    pending = list(tree["joints"])
    while pending:
        progressed = False
        for j in list(pending):
            b0, b1 = j["body0"], j["body1"]
            if b0 in worlds or b1 in worlds:
                pending.remove(j)
                progressed = True
                if b0 in worlds and b1 in worlds:
                    continue
                l0 = (np.asarray(j["local0"][0]), np.asarray(j["local0"][1]))
                l1 = (np.asarray(j["local1"][0]), np.asarray(j["local1"][1]))
                if j["kind"] in ("revolute", "prismatic"):
                    v = np.full(n, j["value"]) if "value" in j else q.get(j["name"])
                    if v is None:
                        v = np.full(n, np.nan)
                    m = motion(j["kind"], j["axis"], v)
                    rel = (m[:, :3, 3], W.mats_to_quats(m[:, :3, :3]))
                else:
                    rel = (np.broadcast_to(np.asarray(j["rest"][0]), (n, 3)),
                           np.broadcast_to(np.asarray(j["rest"][1]), (n, 4)))
                if b0 in worlds:  # frame1 = frame0 . rel; body1 = frame1 . local1^-1
                    f0 = G.compose(*worlds[b0], *l0)
                    f1 = G.compose(*f0, *rel)
                    worlds[b1] = G.compose(*f1, *G.relative(*l1, np.zeros(3), np.array([0, 0, 0, 1.0])))
                else:  # frame0 = frame1 . rel^-1; body0 = frame0 . local0^-1
                    f1 = G.compose(*worlds[b1], *l1)
                    f0 = G.compose(*f1, *G.relative(*rel, np.zeros(3), np.array([0, 0, 0, 1.0])))
                    worlds[b0] = G.compose(*f0, *G.relative(*l0, np.zeros(3), np.array([0, 0, 0, 1.0])))
        if not progressed:
            break
    return worlds


def _episode_recorder(values, objs, t_steps, notes):
    kin, facts = values["kinematics"], values["facts"]
    n = len(t_steps)
    mpu = float(facts.get("meters_per_unit") or 1.0)
    worlds = {}
    for oid, o in objs.items():
        robot = kin["robots"].get(oid)
        if o["kind"] == "robot":
            if robot is None or not robot.get("tree"):
                raise RebuildError(f"{o['name']}: the recipe has no joint frames for it. " + NEEDS_V2)
            worlds.update(_tree_worlds(robot["tree"], o["root"], o["q"], n))
        else:
            worlds[oid] = (o["root"][:, :3], o["root"][:, 3:])
    for path, h in (kin.get("held") or {}).items():  # recorded, but neither a body nor an object: as the snapshot has it
        pose = (np.broadcast_to(np.asarray(h["pose"][0]), (n, 3)), np.broadcast_to(np.asarray(h["pose"][1]), (n, 4)))
        if h.get("body") is None:
            worlds.setdefault(path, pose)
        elif h["body"] in worlds:
            worlds.setdefault(path, G.compose(*worlds[h["body"]], *pose))
    layout = values.get("layout") or {}
    data, dattrs = {}, {}
    for t in values["recorder_manifest"]["tracks"]:
        kind, group = t.get("type"), t.get("group")
        if kind == "sim_time":
            for path, v in values.items():
                if isinstance(v, np.ndarray) and path.startswith(f"{group}/"):
                    data[path] = v
            continue
        if kind == "articulation":
            paths, names = t.get("link_paths", []), ("positions", "orientations")
        elif kind in ("rigid_body", "xform"):
            paths, names = [t["prim_path"]], ("position", "orientation")
        else:
            continue  # tracks the reader left out (its notes say so); nothing of them is in C3D
        ps, qs = [], []
        for path in paths:
            if path not in worlds:
                notes.append(f"{path}: not in C3D's pose stream; NaN")
                ps.append(np.full((n, 3), np.nan))
                qs.append(np.full((n, 4), np.nan))
                continue
            p, q = worlds[path]
            if t.get("space") == "local" and kind != "articulation":
                parent = kin.get("local_parents", {}).get(path, {})
                pw = worlds.get(parent.get("parent"))
                if pw is None:
                    pose = parent.get("pose") or [[0, 0, 0], [0, 0, 0, 1]]
                    pw = (np.broadcast_to(np.asarray(pose[0]), (n, 3)), np.broadcast_to(np.asarray(pose[1]), (n, 4)))
                p, q = G.relative(*pw, p, q)
            ps.append(p / mpu)
            qs.append(_signs(np.asarray(q))[:, [3, 0, 1, 2]])  # wxyz, as the recorder writes them
        p, q = (np.stack(ps, axis=1), np.stack(qs, axis=1)) if kind == "articulation" else (ps[0], qs[0])
        for name, a in zip(names, (p, q)):
            path = f"{group}/{name}"
            spec = layout.get(path, {})
            data[path] = a.astype(np.dtype(spec.get("dtype", "<f4")))
            dattrs[path] = spec.get("attrs", {})
    for path, spec in layout.items():
        if path not in data:
            notes.append(f"{path}: not kept in C3D, left out")
        else:
            dattrs.setdefault(path, spec.get("attrs", {}))
    file_facts = {"recorder_manifest": values["recorder_manifest"], "facts": facts}
    return Rebuilt("episode_recorder", values["episode"]["key"], dict(values["episode"]["attrs"] or {}), data, dattrs,
                   notes, file_facts)


def rebuild(values, poses):
    """values: a session's recipe (recipe.read); poses: its pose stream, decoded (decode.objects). -> Rebuilt."""
    if not isinstance(values.get("kinematics"), dict) or values.get("t0_us") is None:
        raise RebuildError(NEEDS_V2)
    notes = []
    t_steps = _step_times(values)
    objs = _objects(values, poses, t_steps, notes)
    if values["recorder"] == "isaaclab":
        return _isaac_lab(values, objs, notes)
    return _episode_recorder(values, objs, t_steps, notes)
