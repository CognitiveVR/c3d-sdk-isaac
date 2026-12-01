"""Articulations in a USD stage, read with pxr: their bodies, joints and root body, and the joint orders PhysX and
Newton give them.

The search covers the whole stage, not just the prims under an articulation root: assets such as UR10 and Go2 keep
their joints in a `joints` scope beside the links. Joints with `physics:excludeFromArticulation` or
`physics:jointEnabled` false are left out, as the physics engines leave them out of the articulation.

Joint orders (checked against Isaac's own on every fixture):
  * PhysX: breadth-first from the root body, a body's joints in USD order.
  * Newton: depth-first from the root body, a body's joints by joint path.
Fixed joints are part of the tree (they carry bodies) but have no value, so they don't appear in the orders.
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from .usd_fields import register

register()  # Kit's prim metadata, so copies of Isaac Sim's stages keep it quietly

KINDS = {"PhysicsRevoluteJoint": "revolute", "PhysicsPrismaticJoint": "prismatic", "PhysicsFixedJoint": "fixed"}
AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
MOVABLE = ("revolute", "prismatic")


@dataclass
class Joint:
    path: str
    name: str
    kind: str  # revolute, prismatic, fixed, or the USD type name of anything else (spherical, D6, ...)
    body0: str | None  # None: the world
    body1: str | None
    axis: np.ndarray  # in the joint frame
    local0: tuple  # (position in metres, xyzw quaternion): the joint frame in body0's frame (the world's when None)
    local1: tuple
    lower: float = -math.inf  # rad or m
    upper: float = math.inf
    state: float | None = None  # the value JointStateAPI holds in the stage (rad or m), if authored
    order: int = 0  # position in USD traversal order

    @property
    def movable(self):
        return self.kind in MOVABLE

    def other(self, body):
        return self.body1 if body == self.body0 else self.body0


@dataclass
class Articulation:
    root_prim: str  # the prim with ArticulationRootAPI
    asset_prim: str  # the deepest prim holding the root prim and every body
    root_body: str
    anchor: Joint | None  # a fixed joint tying the root body to the world: a fixed base
    bodies: list[str]  # breadth-first from the root body
    joints: list[Joint]  # tree joints, breadth-first (fixed ones included)
    children: dict = field(default_factory=dict)  # body -> [(joint, child body)] in USD order
    loops: list[Joint] = field(default_factory=list)  # joints that close a loop: not in the tree

    @property
    def movable(self):
        return [j for j in self.joints if j.movable]

    @property
    def unsupported(self):
        return [j for j in self.joints if j.kind not in MOVABLE and j.kind != "fixed"]

    def physx_order(self):
        return [j.name for j in self.joints if j.movable]

    def newton_order(self):
        out = []

        def walk(body):
            for j, child in sorted(self.children.get(body, []), key=lambda e: e[0].path):
                if j.movable:
                    out.append(j.name)
                walk(child)

        walk(self.root_body)
        return out


def _gf_quat(q):
    return np.array([*q.GetImaginary(), q.GetReal()], dtype=np.float64)


class StageJoints:
    """Every rigid body and joint of a stage, and its articulations."""

    def __init__(self, stage):
        self.stage = stage
        self.mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
        self._xf = UsdGeom.XformCache(Usd.TimeCode.Default())
        self.bodies = []  # USD order
        joint_prims, roots = [], []
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                self.bodies.append(str(prim.GetPath()))
            if prim.IsA(UsdPhysics.Joint):
                joint_prims.append(prim)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                roots.append(prim)
        self._body_set = set(self.bodies)
        self.joints = []
        for i, prim in enumerate(joint_prims):
            j = self._joint(prim, i)
            if j is not None:
                self.joints.append(j)
        self.articulations = self._articulations(roots)

    def world_pose(self, path):
        """A prim's pose in the stage as authored: (position in metres, xyzw quaternion, scale)."""
        t = Gf.Transform(self._xf.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path)))
        return (np.array(t.GetTranslation(), dtype=np.float64) * self.mpu,
                _gf_quat(t.GetRotation().GetQuat()), np.array(t.GetScale(), dtype=np.float64))

    def _body(self, targets):
        """A body relationship's rigid body: the target or its nearest rigid-body ancestor; None for the world."""
        if not targets:
            return None
        p = Sdf.Path(targets[0])
        while p != Sdf.Path.absoluteRootPath and not p.isEmpty:
            if str(p) in self._body_set:
                return str(p)
            p = p.GetParentPath()
        return None

    def _frame(self, body, pos_attr, rot_attr):
        p = pos_attr.Get()
        r = rot_attr.Get()
        p = np.array(p if p is not None else (0, 0, 0), dtype=np.float64)
        q = _gf_quat(r) if r is not None else np.array([0, 0, 0, 1.0])
        if body is not None:
            p = p * self.world_pose(body)[2]  # joint frames are in the body's scaled space
        return p * self.mpu, q / np.linalg.norm(q)

    def _joint(self, prim, order):
        j = UsdPhysics.Joint(prim)
        if j.GetExcludeFromArticulationAttr().Get() or j.GetJointEnabledAttr().Get() is False:
            return None
        type_name = str(prim.GetTypeName())
        kind = KINDS.get(type_name, type_name)
        b0, b1 = self._body(j.GetBody0Rel().GetTargets()), self._body(j.GetBody1Rel().GetTargets())
        if b0 is None and b1 is None:
            return None
        axis, lower, upper, state = np.zeros(3), -math.inf, math.inf, None
        if kind in MOVABLE:
            typed = UsdPhysics.RevoluteJoint(prim) if kind == "revolute" else UsdPhysics.PrismaticJoint(prim)
            axis = np.array(AXES[typed.GetAxisAttr().Get() or "X"])
            scale = math.radians(1) if kind == "revolute" else self.mpu
            lo, hi = typed.GetLowerLimitAttr().Get(), typed.GetUpperLimitAttr().Get()
            lower = lo * scale if lo is not None and math.isfinite(lo) else -math.inf
            upper = hi * scale if hi is not None and math.isfinite(hi) else math.inf
            attr = prim.GetAttribute(f"state:{'angular' if kind == 'revolute' else 'linear'}:physics:position")
            if attr and attr.HasAuthoredValue():
                state = attr.Get() * scale
        return Joint(path=str(prim.GetPath()), name=prim.GetName(), kind=kind, body0=b0, body1=b1, axis=axis,
                     local0=self._frame(b0, j.GetLocalPos0Attr(), j.GetLocalRot0Attr()),
                     local1=self._frame(b1, j.GetLocalPos1Attr(), j.GetLocalRot1Attr()),
                     lower=lower, upper=upper, state=state, order=order)

    def _articulations(self, roots):
        links = {}  # body -> [joint] between two bodies, USD order
        for j in self.joints:
            if j.body0 is not None and j.body1 is not None:
                links.setdefault(j.body0, []).append(j)
                links.setdefault(j.body1, []).append(j)
        out, taken = [], set()
        for prim in roots:
            path = str(prim.GetPath())
            start = self._start_body(prim, path)
            if start is None or start in taken:
                continue
            component, queue = {start}, deque([start])
            while queue:
                for j in links.get(queue.popleft(), []):
                    for b in (j.body0, j.body1):
                        if b not in component:
                            component.add(b)
                            queue.append(b)
            taken |= component
            anchors = [j for j in self.joints if j.kind == "fixed" and (j.body0 is None) != (j.body1 is None)
                       and (j.body0 or j.body1) in component]
            anchor = anchors[0] if anchors else None
            if anchor is not None:
                root_body = anchor.body0 or anchor.body1
            elif path in component:
                root_body = path
            else:
                driven = {j.body1 for b in component for j in links.get(b, [])}
                root_body = next(b for b in self.bodies if b in component and b not in driven) \
                    if any(b not in driven for b in component) else start
            out.append(self._tree(path, root_body, anchor, links))
        return out

    def _start_body(self, prim, path):
        if path in self._body_set:
            return path
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            return self._body(j.GetBody1Rel().GetTargets()) or self._body(j.GetBody0Rel().GetTargets())
        under = Sdf.Path(path)
        return next((b for b in self.bodies if Sdf.Path(b).HasPrefix(under)), None)

    def _tree(self, root_prim, root_body, anchor, links):
        bodies, joints, children, loops = [root_body], [], {}, []
        seen, used, queue = {root_body}, set(), deque([root_body])
        while queue:
            body = queue.popleft()
            for j in links.get(body, []):  # USD order
                if j.path in used:
                    continue
                used.add(j.path)
                child = j.other(body)
                if child in seen:
                    loops.append(j)
                    continue
                seen.add(child)
                bodies.append(child)
                joints.append(j)
                children.setdefault(body, []).append((j, child))
                queue.append(child)
        asset = Sdf.Path(root_prim)
        for b in bodies:
            asset = asset.GetCommonPrefix(Sdf.Path(b))
        return Articulation(root_prim=root_prim, asset_prim=str(asset), root_body=root_body, anchor=anchor,
                            bodies=bodies, joints=joints, children=children, loops=loops)


def open_stage(path):
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise OSError(f"USD can't open {path}")
    return stage
