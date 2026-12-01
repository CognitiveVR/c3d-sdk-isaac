"""Isaac Sim Episode Recorder files (schema version 2) read into the episode model.

The file holds world poses of links, rigid bodies and Xforms per sample; robots are rebuilt from the stage snapshot
(`stage_snapshot.usd`, written by Export Scene and shared by every file in the folder):
  * each articulation in the snapshot is one robot, with every body its joints connect, whichever track recorded it,
    each kept once (UR10's links come both in its articulation track and as rigid bodies; Go2's legs only as rigid
    bodies);
  * a joint's value comes from its two bodies' recorded poses and its frames on them;
  * the root pose is the root body's.
Other recorded rigid bodies and Xforms are one-joint objects named by prim path, unless one never moves in the file and
sits where the snapshot has it: that one is drawn as part of the scene, and the replay recipe holds it still (Episode
Recorder records every Xform under its root by default, a whole warehouse, and each became a model). Times: the
episode's `started_at` plus (`sim_time` - its first `sim_time`): `sim_time` counts from the simulation's start. With the
window's default pose backend (`usd`), poses trail `sim_time` by one physics step; times stay as recorded. The success
flag isn't an outcome
(the window stores True whenever the user stops), so every episode ends as `outcome_unknown`.
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import geometry as g
from ..recording import Episode, JointInfo, NoEpisodes, Object, Recording, Refused

SCHEMA_VERSION = 2
STILL_M, STILL_RAD = 1e-3, 1e-3  # a recorded prim this close to its snapshot pose throughout the file never moved
POSE_TRACKS = ("articulation", "rigid_body", "xform")
NEVER_OPENED = "no episodes: Episode Recorder's session in it never opened, so there's nothing to upload"
NO_EPISODES = "no episodes: none was recorded in its Episode Recorder session, so there's nothing to upload"
NO_SNAPSHOT = ("no stage snapshot: its robots' joints and models come from it. Click Export Scene in the Episode "
               "Recorder window, then record again")


def _text(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def _plain(v):
    """HDF5 attribute -> JSON-friendly value."""
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _epoch_us(iso):
    return int(round(datetime.fromisoformat(_text(iso)).timestamp() * 1_000_000))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique_names(paths):
    """Shortest path suffix that tells each prim apart: /World/cube_1/Cube -> cube_1/Cube."""
    parts = {p: p.strip("/").split("/") for p in paths}
    names = {}
    for p, ps in parts.items():
        for k in range(1, len(ps) + 1):
            name = "/".join(ps[-k:])
            if sum(1 for q in parts.values() if "/".join(q[-k:]) == name) == 1:
                break
        names[p] = name
    return names


def _branch(v, joint):
    """Revolute angles: unwrapped over time, on the 2*pi branch that puts the first sample inside the limits, nearest
    the value the stage holds (0 when it holds none)."""
    ok = np.isfinite(v)
    if not ok.any():
        return v
    v = v.copy()
    v[ok] = np.unwrap(v[ok])  # a NaN would turn every later sample into NaN
    first = v[ok][:1]
    ref = joint.state if joint.state is not None else 0.0
    cands = sorted(range(-4, 5), key=lambda k: (not (joint.lower - 1e-3 <= first[0] + 2 * np.pi * k <= joint.upper + 1e-3),
                                                abs(first[0] + 2 * np.pi * k - ref)))
    return v + 2 * np.pi * cands[0]


def joint_values(joint, p0, q0, p1, q1):
    """A revolute (rad) or prismatic (m) joint's value from its bodies' world poses ((N, 3), (N, 4))."""
    f0p, f0q = g.compose(p0, q0, *joint.local0)
    f1p, f1q = g.compose(p1, q1, *joint.local1)
    rp, rq = g.relative(f0p, f0q, f1p, f1q)
    if joint.kind == "revolute":
        return 2 * np.arctan2(rq[..., :3] @ joint.axis, rq[..., 3])
    return rp @ joint.axis


class EpisodeRecorderReader:
    def __init__(self, path, h5):
        from ..usd_joints import StageJoints, open_stage  # pxr: Isaac Sim's, or usd-core in tests

        self.path, self.h5 = Path(path), h5
        version = int(h5.attrs.get("schema_version", 0))
        if version != SCHEMA_VERSION:
            raise Refused(f"Episode Recorder schema version {version}; this plugin reads version {SCHEMA_VERSION}")
        if not len(h5.get("episodes") or ()):  # Open Session failing leaves a file with no manifest either
            raise NoEpisodes(NO_EPISODES if "manifest" in h5 else NEVER_OPENED)
        self.tracks = json.loads(_text(h5["manifest/tracks"][()]))
        snap_name = _text(h5.attrs.get("stage_snapshot", "") or "")
        if not snap_name:
            raise Refused(NO_SNAPSHOT)
        self.snapshot = self.path.parent / snap_name
        if not self.snapshot.is_file():
            raise Refused(f"the stage snapshot {snap_name} it links is missing. " + NO_SNAPSHOT.split(". ", 1)[1])
        stage = open_stage(self.snapshot)
        from pxr import UsdGeom

        if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
            raise Refused("the stage is Y-up; only Z-up stages (Isaac Sim's default) are read")
        self.sj = StageJoints(stage)
        self.notes = []
        self._sources()
        self.keys = self._episode_keys()
        self._objects()
        self._facts()
        self._kinematics = None

    # -- the file's tracks: which prim's pose comes from where
    def _sources(self):
        self.time_group = None
        self.pose = {}  # prim path -> (group, link index or None, space)
        by_type = sorted(self.tracks, key=lambda t: POSE_TRACKS.index(t["type"]) if t["type"] in POSE_TRACKS else 9)
        for t in by_type:
            kind = t.get("type")
            if kind == "sim_time":
                self.time_group = t["group"]
            elif kind == "articulation":
                for i, link in enumerate(t.get("link_paths", [])):
                    self.pose.setdefault(link, (t["group"], i, "world"))
            elif kind in ("rigid_body", "xform"):
                self.pose.setdefault(t["prim_path"], (t["group"], None, t.get("space", "world")))
            else:
                self.notes.append(f"{kind} track {t.get('prim_path') or t.get('group')} left out: not sent to C3D")
        if self.time_group is None:
            raise Refused("the file has no sim_time track, so its samples have no times")
        stage = self.sj.stage
        missing = [p for p in self.pose if not stage.GetPrimAtPath(p).IsValid()]
        missing += [t["prim_path"] for t in self.tracks if t["type"] == "articulation"
                    and not stage.GetPrimAtPath(t["prim_path"]).IsValid()]
        if missing:
            raise Refused(f"the stage snapshot doesn't hold {missing[0]}, which the file recorded: it was exported "
                          "from another stage. Export the scene again and record again")

    # -- what moves: robots from the snapshot, then every other recorded rigid body or Xform
    def _objects(self):
        from pxr import Sdf

        self.robots = [a for a in self.sj.articulations if any(b in self.pose for b in a.bodies)]
        recorded_arts = [t["prim_path"] for t in self.tracks if t["type"] == "articulation"]
        for p in recorded_arts:
            if not any(p == a.root_prim or p == a.asset_prim or Sdf.Path(p).HasPrefix(a.asset_prim)
                       for a in self.robots):
                raise Refused(f"the stage snapshot has no articulation at {p}, which the file recorded as one")

        def in_robot(path, a):
            p = Sdf.Path(path)
            return any(p.HasPrefix(b) for b in a.bodies) or (
                p.HasPrefix(a.asset_prim) and any(Sdf.Path(b).HasPrefix(p) for b in a.bodies))

        self.loose = [p for p, (_, i, _) in self.pose.items() if i is None and not any(in_robot(p, a) for a in self.robots)]
        still = self._still(self.loose)
        if still:
            self.notes.append(f"{len(still)} recorded prim{'s' if len(still) > 1 else ''} never moved and "
                              f"{'sit' if len(still) > 1 else 'sits'} where the stage snapshot has "
                              f"{'them' if len(still) > 1 else 'it'}: drawn as part of the scene")
            self.loose = [p for p in self.loose if p not in still]
        names = _unique_names([a.asset_prim for a in self.robots] + self.loose)
        self.robot_names = [names[a.asset_prim] for a in self.robots]
        self.loose_names = [names[p] for p in self.loose]
        self.held = {}
        for a in self.robots:
            for j in a.unsupported:
                self.notes.append(f"{a.asset_prim}: {j.kind} joint {j.path} isn't read; its child moves with its parent")
            for j in a.loops:
                self.notes.append(f"{a.asset_prim}: joint {j.path} closes a loop; left out")
            held = [j for j in a.movable if any(b is not None and b not in self.pose for b in (j.body0, j.body1))]
            if held:
                self.notes.append(f"{a.asset_prim}: {', '.join(j.name for j in held)} held at the stage's value: "
                                  "a body of each wasn't recorded")
            self.held[a.root_prim] = {j.path for j in held}
        self.joint_names = {}  # names unique within a robot: the prim name, else the path under the asset
        for a in self.robots:
            per = {}
            for j in a.movable:
                per[j.path] = j.name if sum(1 for x in a.movable if x.name == j.name) == 1 else \
                    j.path[len(a.asset_prim):].strip("/")
            self.joint_names[a.root_prim] = per

    def _still(self, paths):
        """The recorded prims that never move in any episode the file uploads and sit where the snapshot has them."""
        still = set(paths)
        for key in self.keys:
            if not still:
                break
            ep = self.h5["episodes"][key]
            n, cache = int(ep.attrs["num_frames"]), {}
            for path in list(still):
                sp, sq, _ = self.sj.world_pose(path)
                wp, wq = self._world(ep, n, cache, path)
                turn = 2 * np.arccos(np.clip(np.abs(np.sum(np.asarray(wq) * sq, axis=-1)), 0, 1))
                if not (np.all(np.isfinite(wp)) and np.abs(wp - sp).max() <= STILL_M and turn.max() <= STILL_RAD):
                    still.discard(path)
        return still

    def _episode_keys(self):
        keys, left = episode_keys(self.h5)
        self.notes += [f"{k} left out: unfinished or empty (no num_frames)" for k in left]
        return keys

    def _facts(self):
        a = self.h5.attrs
        self.snapshot_sha256 = _sha256(self.snapshot)
        sidecar = self.snapshot.with_name(self.snapshot.stem + ".sidecar.json")
        snap_created = None
        if sidecar.is_file():
            try:
                snap_created = json.loads(sidecar.read_text()).get("created_at")
            except (OSError, ValueError):
                pass
        ended = [_text(self.h5["episodes"][k].attrs["ended_at"]) for k in self.keys
                 if "ended_at" in self.h5["episodes"][k].attrs]
        if snap_created and ended and _epoch_us(snap_created) > max(_epoch_us(e) for e in ended):
            self.notes.append("the stage snapshot was exported after this file was recorded; models come from it as it "
                              "is now")
        manifest = {k: json.loads(_text(v[()])) for k, v in self.h5["manifest"].items()}
        self.facts = {"schema_version": int(a["schema_version"]), "created_at": _plain(a.get("created_at")),
                      "tool_version": _plain(a.get("tool_version")), "session_id": _plain(a.get("session_id")),
                      "sampling": manifest.get("sampling"), "stage_snapshot": self.snapshot.name,
                      "stage_snapshot_sha256": self.snapshot_sha256, "stage_snapshot_created_at": snap_created,
                      "meters_per_unit": self.sj.mpu,
                      "episode_times": {k: [_epoch_us(_text(self.h5["episodes"][k].attrs["started_at"])),
                                            _epoch_us(_text(self.h5["episodes"][k].attrs["ended_at"]))
                                            if "ended_at" in self.h5["episodes"][k].attrs else None]
                                        for k in self.keys}}
        self.manifest = manifest

    def models(self):
        """What models are built from: the snapshot, its robots and the loose objects the file recorded."""
        def kind(path):
            return "xform" if any(t.get("prim_path") == path and t["type"] == "xform" for t in self.tracks) else "rigid"
        return {"stage": str(self.snapshot), "stage_sha256": self.snapshot_sha256,
                "robots": [{"id": a.asset_prim, "name": name, "prim": a.asset_prim, "articulation_root": a.root_prim,
                            "root_body": a.root_body, "joints": self.joint_names[a.root_prim]}
                           for a, name in zip(self.robots, self.robot_names)],
                "objects": [{"id": path, "name": name, "prim": path, "kind": kind(path)}
                            for path, name in zip(self.loose, self.loose_names)]}

    def kinematics(self):
        """What a rebuild needs from the snapshot to put each recorded body back where it was, from a robot's root
        pose and joint values (recipe version 2): every tree joint's bodies and frames, the stage's value of a held
        joint and the rest pose of one that doesn't move; and the stage pose of the parent of each track recorded in
        local space; and each recorded prim that is neither a robot's body nor an object of its own (an articulation
        track's root prim, an Xform under a body), held where the snapshot has it: on its nearest body, or still."""
        if self._kinematics is not None:
            return self._kinematics
        from pxr import Sdf
        identity = (np.zeros(3), np.array([0, 0, 0, 1.0]))
        robots = {}
        for a in self.robots:
            joints = []
            for j in a.joints:
                s0 = self.sj.world_pose(j.body0)[:2] if j.body0 else identity
                s1 = self.sj.world_pose(j.body1)[:2] if j.body1 else identity
                e = {"path": j.path, "kind": j.kind, "body0": j.body0, "body1": j.body1, "axis": j.axis.tolist(),
                     "local0": [j.local0[0].tolist(), j.local0[1].tolist()],
                     "local1": [j.local1[0].tolist(), j.local1[1].tolist()]}
                if j.movable:
                    e["name"] = self.joint_names[a.root_prim][j.path]
                    if j.path in self.held[a.root_prim]:
                        e["value"] = float(joint_values(j, *s0, *s1))
                else:
                    f0, f1 = g.compose(*s0, *j.local0), g.compose(*s1, *j.local1)
                    rp, rq = g.relative(*f0, *f1)
                    e["rest"] = [rp.tolist(), rq.tolist()]
                joints.append(e)
            robots[a.asset_prim] = {"root_body": a.root_body, "bodies": list(a.bodies), "joints": joints}  # a tree
        parents, held = {}, {}
        bodies = {b for a in self.robots for b in a.bodies}
        for path, (_, _, space) in self.pose.items():
            if space == "local":
                parent = str(Sdf.Path(path).GetParentPath())
                p, q, _ = self.sj.world_pose(parent)
                parents[path] = {"parent": parent, "pose": [p.tolist(), q.tolist()]}
            if path in bodies or path in self.loose:
                continue
            body = next((str(a) for a in Sdf.Path(path).GetAncestorsRange() if str(a) in bodies), None)
            p, q, _ = self.sj.world_pose(path)
            if body is not None:
                p, q = g.relative(*self.sj.world_pose(body)[:2], p, q)
            held[path] = {"body": body, "pose": [np.asarray(p).tolist(), np.asarray(q).tolist()]}
        self._kinematics = {"robots": robots, "local_parents": parents, "held": held}
        return self._kinematics

    # -- one episode
    def _world(self, ep, n, cache, path):
        """(N, 3), (N, 4) world pose of a prim: recorded, or the snapshot's (held still) when it wasn't recorded."""
        if path in cache:
            return cache[path]
        src = self.pose.get(path)
        if src is None:
            p, q, _ = self.sj.world_pose(path)
            out = (np.broadcast_to(p, (n, 3)), np.broadcast_to(q, (n, 4)))
        else:
            group, i, space = src
            grp = ep[group]
            if i is None:
                p = grp["position"][:n].astype(np.float64)
                q = grp["orientation"][:n]
            else:
                p = grp["positions"][:n, i].astype(np.float64)
                q = grp["orientations"][:n, i]
            p, q = p * self.sj.mpu, g.normalize(g.wxyz_to_xyzw(q))
            if space == "local":
                from pxr import Sdf

                pp, pq = self._world(ep, n, cache, str(Sdf.Path(path).GetParentPath()))
                p, q = g.compose(pp, pq, p, q)
            out = (p, q)
        cache[path] = out
        return out

    def read(self, key):
        ep = self.h5["episodes"][key]
        n = int(ep.attrs["num_frames"])
        sim_time = ep[f"{self.time_group}/sim_time"][:n].astype(np.float64)
        t_us = np.round((sim_time - sim_time[0]) * 1e6).astype(np.int64)
        cache, objects = {}, []
        for a, name in zip(self.robots, self.robot_names):
            rp, rq = self._world(ep, n, cache, a.root_body)
            joints, cols = [], []
            for j in a.movable:
                if j.path in self.held[a.root_prim]:
                    s0 = self.sj.world_pose(j.body0)[:2] if j.body0 else (np.zeros(3), np.array([0, 0, 0, 1.0]))
                    s1 = self.sj.world_pose(j.body1)[:2] if j.body1 else (np.zeros(3), np.array([0, 0, 0, 1.0]))
                    v = np.full(n, float(joint_values(j, *s0, *s1)))
                else:
                    w0 = self._world(ep, n, cache, j.body0) if j.body0 else (np.zeros((n, 3)), np.tile([0, 0, 0, 1.0], (n, 1)))
                    w1 = self._world(ep, n, cache, j.body1) if j.body1 else (np.zeros((n, 3)), np.tile([0, 0, 0, 1.0], (n, 1)))
                    v = joint_values(j, *w0, *w1)
                if j.kind == "revolute":
                    v = _branch(v, j)
                joints.append(JointInfo(self.joint_names[a.root_prim][j.path], j.kind, j.lower, j.upper))
                cols.append(v)
            objects.append(Object(id=a.asset_prim, name=name, kind="robot", root=np.concatenate([rp, rq], axis=1),
                                  joints=joints, q=np.stack(cols, axis=1) if cols else np.zeros((n, 0)),
                                  source={"stage": str(self.snapshot), "stage_sha256": self.snapshot_sha256,
                                          "prim": a.asset_prim, "articulation_root": a.root_prim,
                                          "root_body": a.root_body}))
        for path, name in zip(self.loose, self.loose_names):
            p, q = self._world(ep, n, cache, path)
            kind = "xform" if any(t.get("prim_path") == path and t["type"] == "xform" for t in self.tracks) else "rigid"
            objects.append(Object(id=path, name=name, kind=kind, root=np.concatenate([p, q], axis=1),
                                  source={"stage": str(self.snapshot), "stage_sha256": self.snapshot_sha256,
                                          "prim": path}))
        attrs = {k: _plain(v) for k, v in ep.attrs.items()}
        layout = {}  # every dataset of the episode: what a rebuild writes back, and how

        def note(name, obj):
            if hasattr(obj, "dtype"):
                layout[name] = {"dtype": obj.dtype.str, "shape": list(obj.shape[1:]),
                                "attrs": {k: _plain(v) for k, v in obj.attrs.items()}}
        ep.visititems(note)
        time_data = {f"{self.time_group}/{k}": v[:n] for k, v in ep[self.time_group].items() if hasattr(v, "dtype")}
        return Episode(index=int(attrs.get("episode_index", key.rsplit("_", 1)[-1])), key=key,
                       start_us=_epoch_us(attrs["started_at"]), t_us=t_us, outcome="outcome_unknown", objects=objects,
                       properties={"episode_index": attrs.get("episode_index"), "started_at": attrs.get("started_at"),
                                   "ended_at": attrs.get("ended_at"), "user_metadata": attrs.get("user_metadata")},
                       replay={"manifest": self.manifest, "episode_attrs": attrs, "layout": layout,
                               "time": time_data, "kinematics": self.kinematics()})


def episode_keys(h5):
    """-> (the episodes to upload, by episode_index: those with frames; the ones left out). From attributes alone, so
    the panel lists a file's episodes before they're read (readers.identify)."""
    eps = h5.get("episodes", {})
    keys, left = [], []
    for k in sorted(eps, key=lambda k: int(eps[k].attrs.get("episode_index", k.rsplit("_", 1)[-1]))):
        (keys if int(eps[k].attrs.get("num_frames", 0) or 0) > 0 else left).append(k)
    return keys, left


def read(path, h5):
    r = EpisodeRecorderReader(path, h5)
    title = ", ".join(r.robot_names) or Path(path).stem
    return Recording(path=Path(path), recorder="episode_recorder", title=title, facts=r.facts,
                     models=r.models(), notes=r.notes,
                     keys=r.keys, _read=r.read, _close=h5.close)
