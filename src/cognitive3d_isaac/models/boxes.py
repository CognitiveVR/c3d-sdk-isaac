"""Boxes: models from the USD alone, with no NVIDIA tool (pxr only). The `boxes` setting, and the fallback when a
converter fails, so a session always has something to draw.

Robots get one box per rigid body, around that body's visible geometry, on the link tree usd_joints.py reads; the
rig's links are the bodies' frames, so a moving link's transform is `L0 . motion(q) . L1^-1` from the joint's two
local frames (reversed when the tree runs from body1 to body0). Objects get one box; scenes one box per visible prim.
"""
import numpy as np
from pxr import Sdf, Usd, UsdGeom

from . import gltf as G
from .rig import object_rig

_PURPOSES = (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)


def visible_gprims(stage, root="/", skip=()):
    """Visible render geometry under root, leaving out the subtrees in skip."""
    skip = [Sdf.Path(s) for s in skip]
    it = iter(Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()))
    for p in it:
        if any(p.GetPath().HasPrefix(s) for s in skip) or not p.IsActive():
            it.PruneChildren()
            continue
        if not p.IsA(UsdGeom.Gprim):
            continue
        img = UsdGeom.Imageable(p)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible or img.ComputePurpose() not in _PURPOSES:
            continue
        yield p


def _bbox_cache():
    return UsdGeom.BBoxCache(Usd.TimeCode.Default(), list(_PURPOSES), useExtentsHint=True)


def corners(cache, prim, mpu):
    """The 8 world corners (metres) of a prim's own bounding box, or None when it has no extent."""
    bb = cache.ComputeWorldBound(prim)
    r = bb.GetRange()
    if r.IsEmpty():
        return None
    lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
    c = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    m = np.array(bb.GetMatrix()).T  # Gf transforms row vectors
    return (m @ c.T).T[:, :3] * mpu


def _box(points):
    if not points:
        return None
    p = np.concatenate(points)
    return p.min(axis=0).tolist(), p.max(axis=0).tolist()


def _into(frame, pts):
    inv = np.linalg.inv(frame)
    return pts @ inv[:3, :3].T + inv[:3, 3]


def _names(paths):
    """Node names: the prim name, or the path when two share it."""
    names = [str(Sdf.Path(p).name) for p in paths]
    return {p: (n if names.count(n) == 1 else str(p).strip("/").replace("/", "__")) for p, n in zip(paths, names)}


def robot(sj, art, mesh, labels=None):
    """sj: usd_joints.StageJoints; art: one of its articulations; labels: joint path -> the name the pose data uses
    (default: the prim name). -> (doc, blob, rig)."""
    labels = labels or {}
    stage, cache = sj.stage, _bbox_cache()
    frame = {b: G.rigid(*sj.world_pose(b)[:2]) for b in art.bodies}
    body_set = set(art.bodies)
    pts = {b: [] for b in art.bodies}
    for p in visible_gprims(stage, art.asset_prim):
        path = p.GetPath()
        owner = next((str(a) for a in path.GetPrefixes()[::-1] if str(a) in body_set), art.root_body)
        c = corners(cache, p, sj.mpu)
        if c is not None:
            pts[owner].append(_into(frame[owner], c))
    name = _names(art.bodies)
    parent = {}
    for b, kids in art.children.items():
        for j, c in kids:
            parent[c] = (b, j)
    nodes = []

    def add(body):
        kids = [add(c) for _, c in art.children.get(body, [])]
        nodes.append({"name": f"{name[body]}__frame", **G.node_rt(G.B4), "box": _box(pts[body])})
        rest = np.eye(4) if body == art.root_body else np.linalg.inv(frame[parent[body][0]]) @ frame[body]
        nodes.append({"name": name[body], **G.node_rt(G.viewer(rest)), "children": [len(nodes) - 1] + kids})
        return len(nodes) - 1

    root_index = add(art.root_body)
    links = [{"j": 0, "link": name[art.root_body], "type": "root"}]
    for j in art.joints:  # breadth-first: PhysX's order
        if not j.movable:
            continue
        child = j.body1 if parent.get(j.body1, (None, None))[1] is j else j.body0
        l0, l1 = G.rigid(*j.local0), G.rigid(*j.local1)
        forward = child == j.body1
        links.append({"j": len(links), "link": name[child], "parent": name[parent[child][0]],
                      "joint": labels.get(j.path, j.name), "type": j.kind,
                      "axis": [float(v) for v in (j.axis if forward else -j.axis)],
                      "pre": (l0 if forward else l1).tolist(),
                      "post": np.linalg.inv(l1 if forward else l0).tolist()})
    doc, blob = G.boxes_doc(nodes, [root_index])
    return doc, blob, {"mesh": mesh, "root": name[art.root_body], "links": links}


def thing(stage, prim_path, frame, mesh, node_name, mpu=None, skip=()):
    """One object: a box around its visible geometry, in its own frame (rigid 4x4, world, metres), leaving out the
    subtrees in skip (what moves on its own under it)."""
    mpu = mpu or UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    cache = _bbox_cache()
    pts = [_into(frame, c) for p in visible_gprims(stage, prim_path, skip) if (c := corners(cache, p, mpu)) is not None]
    nodes = [{"name": f"{node_name}__frame", **G.node_rt(G.B4), "box": _box(pts)},
             {"name": node_name, "children": [0]}]
    doc, blob = G.boxes_doc(nodes, [1])
    return doc, blob, object_rig(mesh, node_name)


def scene(stage, skip=(), node_name="scene"):
    """The static scene: one world-aligned box per visible prim."""
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    cache = _bbox_cache()
    nodes = []
    for p in visible_gprims(stage, "/", skip):
        c = corners(cache, p, mpu)
        if c is not None:
            nodes.append({"name": p.GetName(), "box": (c.min(axis=0).tolist(), c.max(axis=0).tolist())})
    nodes.append({"name": f"{node_name}__frame", **G.node_rt(G.B4), "children": list(range(len(nodes)))})
    nodes.append({"name": node_name, "children": [len(nodes) - 1]})
    return G.boxes_doc(nodes, [len(nodes) - 1])
