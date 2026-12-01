"""The rig step: a model's glTF arranged into the node tree Session Replay animates.

Robots: NVIDIA's glTF (Asset Converter) + NVIDIA's URDF (USD-to-URDF exporter) -> one node per URDF link, named by the
link and parented as in the URDF (as Cognitive3D's pose stream maps a URDF):
  * Below its "World" node (the Z-up -> Y-up turn) the converter's glTF is in the USD's frame, one node per prim; links
    may be nested (Franka) or flat siblings (ANYmal, the cabinet).
  * A link node's rest transform is its URDF origin, in the viewer frame (gltf.viewer).
  * A link's meshes hang under one "<link>__frame" node carrying the offset from the URDF link frame to the USD prim
    frame (the exporter moves the cabinet's links onto joint frames), turned into the viewer frame.
Objects and scenes: the converter's "World" turn is replaced by the viewer turn, after moving the object's own frame to
the origin.

Rigs (rig.json): the root link takes the object pose (j 0); every link under a moving joint (j 1..) takes its
child-in-parent transform `pre . motion(q) . post` each sample (local_poses), which replaces the node's rest value.
Fixed links keep their rest. URDF rigs have no `post`; box rigs (boxes.py) use both.
"""
import xml.etree.ElementTree as ET

import numpy as np

from .gltf import B4, node_rt, trs, viewer, worlds


TURN = np.eye(4)  # the Asset Converter's Z-up -> Y-up turn on its "World" node: (x, y, z) -> (x, z, -y)
TURN[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]


class RigError(Exception):
    pass


def rpy2m(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def read_urdf(text):
    """-> (link names, joints [{name, type, parent, child, origin 4x4, axis}])."""
    u = ET.fromstring(text)
    joints = []
    for j in u.findall("joint"):
        o, a = j.find("origin"), j.find("axis")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        origin = np.eye(4)
        origin[:3, :3], origin[:3, 3] = rpy2m(*rpy), xyz
        joints.append({"name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
                       "child": j.find("child").get("link"), "origin": origin,
                       "axis": [float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()]})
    return [lk.get("name") for lk in u.findall("link")], joints


def motion(kind, axis, q):
    """(N,) joint values -> (N, 4, 4) motion about / along a unit axis."""
    q = np.atleast_1d(np.asarray(q, dtype=np.float64))
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    m = np.tile(np.eye(4), (len(q), 1, 1))
    if kind == "prismatic":
        m[:, :3, 3] = q[:, None] * a
    else:
        k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        s, c = np.sin(q)[:, None, None], np.cos(q)[:, None, None]
        m[:, :3, :3] = np.eye(3) + s * k + (1 - c) * (k @ k)
    return m


def local_poses(rig, values):
    """{joint name: (N,) values} -> {link: (N, 4, 4)} child-in-parent transforms, Isaac frame, for each moving link."""
    out = {}
    for lk in rig["links"][1:]:
        m = np.asarray(lk["pre"]) @ motion(lk["type"], lk["axis"], values[lk["joint"]])
        if lk.get("post") is not None:
            m = m @ np.asarray(lk["post"])
        out[lk["link"]] = m
    return out


def robot(doc, urdf_text, mesh, joints=None, held=None):
    """Rig a robot. doc: the converter's glTF; joints: the joint names the pose data has (each must be a moving URDF
    joint); held: {joint name: value} the stage holds the robot at, the pose the glTF's prims and the URDF's origins
    are in (0 for any not given). -> (new doc, rig). The buffer, meshes, materials and images are reused as they are."""
    links, ujoints = read_urdf(urdf_text)
    nodes = doc["nodes"]
    node_of = {}
    for i, n in enumerate(nodes):
        if n.get("name") in links and n["name"] not in node_of:
            node_of[n["name"]] = i
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    world = {}

    def walk(i, m):
        world[i] = m @ trs(nodes[i])
        for c in nodes[i].get("children", []):
            walk(c, world[i])
    for r in roots:
        walk(r, _unturn(nodes[r]) @ np.linalg.inv(trs(nodes[r])) if nodes[r].get("name") == "World" else np.eye(4))
    child_of = {j["child"]: j for j in ujoints}
    try:
        root = next(lk for lk in links if lk not in child_of)
        while root not in node_of:  # a URDF "world" link: start at the first link the glTF has
            root = next(j["child"] for j in ujoints if j["parent"] == root)
    except StopIteration:
        raise RigError("no URDF link of the robot is in its glTF") from None
    tree = {}
    for j in ujoints:
        if j["child"] in node_of and j["parent"] in node_of:
            tree.setdefault(j["parent"], []).append(j["child"])
    # NVIDIA's URDF exporter writes each joint's origin with the joint at the value the stage holds, not at 0: its
    # links are where the stage's prims are. An Episode Recorder snapshot exported after a run holds the arm where the
    # run left it, so the recorded values would count that pose twice. Each moving joint's origin is turned
    # back by its held value, so the rig's 0 is the joint's; the meshes still hang off the URDF as exported.
    held = held or {}
    for j in ujoints:
        j["exported"] = j["origin"]
        if j["type"] in ("revolute", "continuous", "prismatic") and held.get(j["name"]):
            kind = "prismatic" if j["type"] == "prismatic" else "revolute"
            j["origin"] = j["origin"] @ motion(kind, j["axis"], -held[j["name"]])[0]
    urdf_at, pending = {root: np.eye(4)}, [root]  # URDF link frames as exported (the stage's pose), from the root link
    while pending:
        lk = pending.pop()
        for j in ujoints:
            if j["parent"] == lk and j["child"] not in urdf_at:
                urdf_at[j["child"]] = urdf_at[lk] @ j["exported"]
                pending.append(j["child"])
    w_root_inv = np.linalg.inv(world[node_of[root]])
    link_set = set(node_of.values())
    out = []

    def copy(i):  # a subtree that holds no link
        n = {k: v for k, v in nodes[i].items() if k != "children"}
        kids = [copy(c) for c in nodes[i].get("children", []) if c not in link_set]
        if kids:
            n["children"] = kids
        out.append(n)
        return len(out) - 1

    def add_link(link, parent):
        i = node_of[link]
        t = np.eye(4) if parent is None else child_of[link]["origin"]
        kids = [copy(c) for c in nodes[i].get("children", []) if c not in link_set]
        if "mesh" in nodes[i]:
            out.append({"name": f"{link}__mesh", "mesh": nodes[i]["mesh"]})
            kids.append(len(out) - 1)
        d = np.linalg.inv(urdf_at[link]) @ w_root_inv @ world[i]  # the prim frame in the URDF link frame
        frame = {"name": f"{link}__frame", **node_rt(B4 @ _rigid_part(d))}
        if not np.allclose(_scale_part(d), 1, atol=1e-6):
            frame["scale"] = [float(v) for v in _scale_part(d)]
        if kids:
            frame["children"] = kids
        out.append(frame)
        kids = [len(out) - 1] + [add_link(c, link) for c in tree.get(link, [])]
        out.append({"name": link, **node_rt(viewer(t)), "children": kids})
        return len(out) - 1

    root_index = add_link(root, None)
    moving = [j for j in ujoints if j["type"] in ("revolute", "continuous", "prismatic") and j["child"] in node_of]
    rig = {"mesh": mesh, "root": root,
           "links": [{"j": 0, "link": root, "type": "root"}] +
                    [{"j": k, "link": j["child"], "parent": j["parent"], "joint": j["name"],
                      "type": "prismatic" if j["type"] == "prismatic" else "revolute", "axis": j["axis"],
                      "pre": j["origin"].tolist(), "post": None} for k, j in enumerate(moving, start=1)]}
    if joints is not None:
        have = {lk["joint"] for lk in rig["links"][1:]}
        missing = [n for n in joints if n not in have]
        if missing:
            raise RigError(f"the URDF exporter's robot has no moving joint {missing[0]}, which the pose data has")
    new = {k: v for k, v in doc.items() if k not in ("nodes", "scenes", "scene")}
    new["nodes"], new["scenes"], new["scene"] = out, [{"nodes": [root_index]}], 0
    return new, rig


def _rigid_part(m):
    r = m[:3, :3] / _scale_part(m)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, m[:3, 3]
    return out


def _scale_part(m):
    return np.linalg.norm(m[:3, :3], axis=0)


def _unturn(node):
    """The converter's "World" node turns Z-up into Y-up (and may scale units to metres). -> the matrix that maps its
    children into the USD world in metres: the node without the turn. RigError when it does more than turn and scale."""
    m = TURN.T @ trs(node)
    if not np.allclose(m[:3, :3], np.diag(np.diag(m[:3, :3])), atol=1e-9) or not np.allclose(m[:3, 3], 0, atol=1e-9):
        raise RigError("the converter's World node does more than turn the axes")
    return m


def placed(doc, name, frame=None):
    """An object or a scene: the converter's "World" turn replaced by the viewer turn, after moving `frame` (the
    object's own frame in the USD world, rigid 4x4 in metres; None for a scene) to the origin. One root node, `name`."""
    doc = dict(doc)
    nodes = [dict(n) for n in doc.get("nodes", [])]  # a scene with nothing to draw comes out with no nodes
    roots = doc["scenes"][doc.get("scene", 0)].get("nodes", []) if doc.get("scenes") else []
    for r in roots:
        if nodes[r].get("name") == "World":
            keep = _unturn(nodes[r])
            nodes[r] = {k: v for k, v in nodes[r].items() if k not in ("matrix", "translation", "rotation", "scale")}
            nodes[r]["name"] = "usd_world"
            if not np.allclose(keep, np.eye(4)):
                nodes[r]["scale"] = [float(v) for v in np.diag(keep)[:3]]
    f = np.eye(4) if frame is None else np.linalg.inv(np.asarray(frame, dtype=np.float64))
    nodes.append({"name": f"{name}__frame", **node_rt(B4 @ f), "children": list(roots)})
    nodes.append({"name": name, "children": [len(nodes) - 1]})
    doc["nodes"], doc["scenes"], doc["scene"] = nodes, [{"nodes": [len(nodes) - 1]}], 0
    return doc


def object_rig(mesh, root):
    return {"mesh": mesh, "root": root, "links": [{"j": 0, "link": root, "type": "root"}]}


def fk(doc, rig, values, sample=0):
    """World transforms (viewer frame) of every named node of a rigged glTF at one sample, with each moving link's
    node set from local_poses: what Session Replay draws, for tests."""
    lp = {k: v[sample] for k, v in local_poses(rig, values).items()}
    nodes = doc["nodes"]
    out = {}

    def walk(i, m):
        n = nodes[i]
        local = viewer(lp[n["name"]]) if n.get("name") in lp else trs(n)
        out[n.get("name", i)] = m @ local
        for c in n.get("children", []):
            walk(c, out[n.get("name", i)])
    for r in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return out


__all__ = ["RigError", "robot", "placed", "object_rig", "local_poses", "fk", "read_urdf", "motion", "worlds"]
