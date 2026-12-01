"""Isaac Lab recorder datasets (Isaac Lab's HDF5 dataset file handler) read into the episode model.

Layout: `data/` with `@env_args` (JSON: `env_name`, `sim_args` {dt, decimation, ...}), and `data/demo_N/` with
`@num_samples`, `@success`, `actions`, `initial_state/` and `states/<kind>/<name>/...`. Isaac Lab 3.0 files carry
`@format_version` 1 (xyzw quaternions); older ones have none and write wxyz.

Joint positions have no names, and their order depends on the physics backend, which the file doesn't record. Both
candidate orders come from each articulation's USD (usd_joints.py); the data picks one: an articulation whose orders
differ decides for the whole file when exactly one order fits: at most 5% of samples beyond a joint limit by more than
0.05, and initial states nearer the defaults than under the other order by a factor of 2. The 5% lets a robot touch its
limits as it falls (Isaac Lab's H1 on Newton: 2.8% of samples, by up to 0.094 rad, against 99.7% under the wrong order).
One backend writes the whole file, so the deciding articulations must agree. A file whose order can't be told is
refused.

Roots are relative to the env origin; the file doesn't say which env or where it was, so episodes sit at the scene
origin. The file has no clock time: sample k is k steps after the episode's start, which the uploader places.

Camera images: a task whose policy observations include image_rgb terms on camera sensors records their
frames in `obs/<term>`. The recorder writes `obs` before each step and `states` after it (Isaac Lab's
envs/mdp/recorders/recorders.py), so frame k is the image of the state after step k-1 (the initial state for k = 0): it
sits one step before sample k, and is placed by that state (checked against Isaac Lab's own camera poses and images on
the stack_visuomotor fixture). Frames are read from the file as they're encoded, never the episode's at once.
"""
import json
import re
from pathlib import Path

import numpy as np

from .. import geometry as g
from ..recording import Episode, EpisodeCamera, JointInfo, Object, Recording, Refused
from .isaac_lab_task import terrain_left_out

FORMAT_VERSION = 1
LIMIT_TOLERANCE = 0.05
MAX_OUTSIDE = 0.05  # share of samples allowed beyond a limit
DEFAULTS_FACTOR = 2.0
BACKENDS = ("physx", "newton")
NO_TASK = ("the file names no task (env_args has no env_name). Isaac Lab's record_demos.py and Mimic write it; "
           "for your own recording script, set env_cfg.env_name as record_demos.py does")
UNTOLD = ("can't tell whether PhysX or Newton wrote this file, and the joint order differs between them for {arts}: "
          "the recorded motion fits both orders")


def _plain(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.generic):
        return v.item()
    return v


def demo_number(key):
    m = re.fullmatch(r"demo_(\d+)", key)
    return int(m.group(1)) if m else None


def demo_keys(data):
    """-> (the demos to upload, by number: those with samples; the ones left out). From attributes alone, so the panel
    lists a file's episodes before they're read (readers.identify)."""
    keys, left = [], []
    for k in sorted((k for k in data if demo_number(k) is not None), key=demo_number):
        (keys if int(data[k].attrs.get("num_samples", 0) or 0) > 0 else left).append(k)
    return keys, left


def _pose(a, xyzw):
    a = np.asarray(a, dtype=np.float64)
    q = a[:, 3:7] if xyzw else g.wxyz_to_xyzw(a[:, 3:7])
    return np.concatenate([a[:, :3], g.normalize(q)], axis=1)


def _datasets(group, prefix=""):
    """(path, dataset) for every dataset under an HDF5 group, by its path in it."""
    for k, v in group.items():
        if hasattr(v, "keys"):
            yield from _datasets(v, f"{prefix}{k}/")
        else:
            yield f"{prefix}{k}", v


def frames(ds, a, b, channel_first):
    """Frames a..b-1 of a camera term's dataset as (b - a, H, W, 3) uint8 RGB."""
    x = ds[a:b]
    if channel_first:
        x = x.transpose(0, 2, 3, 1)
    return x[..., -3:]  # a frame stack keeps the newest frame last (isaaclab utils/images.py:246)


class Vote:
    """One articulation's evidence for each candidate order, gathered episode by episode."""

    def __init__(self, orders, limits, defaults):
        self.orders = orders  # backend -> names
        self.lo = {b: np.array([limits[n][0] for n in names]) for b, names in orders.items()}
        self.hi = {b: np.array([limits[n][1] for n in names]) for b, names in orders.items()}
        self.dflt = {b: np.array([defaults[n] for n in names]) for b, names in orders.items()}
        self.out = dict.fromkeys(orders, 0)
        self.samples = 0
        self.init_err = dict.fromkeys(orders, 0.0)
        self.inits = 0

    def add(self, q, q0):
        q, q0 = np.asarray(q, np.float64), np.asarray(q0, np.float64)
        for b in self.orders:
            self.out[b] += int(((q < self.lo[b] - LIMIT_TOLERANCE) | (q > self.hi[b] + LIMIT_TOLERANCE)).any(axis=1).sum())
            self.init_err[b] += float(np.abs(q0 - self.dflt[b]).mean(axis=1).sum())
        self.samples += len(q)
        self.inits += len(q0)

    def scores(self):
        return {b: {"outside_limits": self.out[b] / max(self.samples, 1),
                    "initial_error": self.init_err[b] / max(self.inits, 1)} for b in self.orders}

    def winner(self):
        """The one order the data fits, or None."""
        s = self.scores()
        fits = [b for b in s if s[b]["outside_limits"] <= MAX_OUTSIDE and all(
            s[b]["initial_error"] * DEFAULTS_FACTOR <= s[o]["initial_error"] for o in s if o != b)]
        return fits[0] if len(fits) == 1 else None


def decide(votes):
    """{articulation: Vote} for the articulations whose orders differ -> (backend, deciding articulations).
    Refused when nothing decides or the deciders disagree."""
    winners = {a: v.winner() for a, v in votes.items()}
    picked = {w for w in winners.values() if w}
    if len(picked) > 1:
        raise Refused(f"the joint orders point to different physics backends ({winners}); the file can't be read")
    if not picked:
        raise Refused(UNTOLD.format(arts=", ".join(votes)))
    backend = picked.pop()
    return backend, [a for a, w in winners.items() if w == backend]


class IsaacLabReader:
    def __init__(self, path, h5, task_packages=(), lab=None):
        if lab is None:
            from .isaac_lab_task import IsaacLab
            lab = IsaacLab()
        self.path, self.h5, self.notes, self._lab = Path(path), h5, [], lab
        fv = h5.attrs.get("format_version")
        if fv is not None and int(fv) != FORMAT_VERSION:
            raise Refused(f"Isaac Lab dataset format version {int(fv)}; this plugin reads version {FORMAT_VERSION} "
                          "and older files without one")
        self.xyzw = fv is not None
        data = h5["data"]
        self.env_args = json.loads(_plain(data.attrs["env_args"]))
        task_name = self.env_args.get("env_name") or ""
        if not task_name:
            raise Refused(NO_TASK)
        self.task = lab.task(task_name, task_packages)
        sim = self.env_args.get("sim_args") or {}
        if sim.get("dt") and sim.get("decimation"):
            self.step_s = float(sim["dt"]) * int(sim["decimation"])
        else:
            self.step_s = self.task.step_s
            self.notes.append("the file doesn't record its step time; it comes from the task's config")
        self.keys = self._keys(data)
        self._objects(data, lab)
        self._cameras(data, lab)

    def _keys(self, data):
        keys, left = demo_keys(data)
        self.notes += [f"{k} left out: no samples" for k in left]
        if not keys:
            raise Refused("the file holds no episode with samples")
        return keys

    def _objects(self, data, lab):
        states = data[self.keys[0]]["states"]
        self.articulations = list(states.get("articulation", {}))
        self.rigid = list(states.get("rigid_object", {}))
        for kind in states:
            if kind not in ("articulation", "rigid_object"):
                self.notes.append(f"{kind.replace('_', ' ')} states ({', '.join(states[kind])}) aren't drawn in "
                                  "Session Replay; they're kept for import")
        joints, votes = {}, {}
        for a in self.articulations:
            ent = self.task.entities.get(a)
            if ent is None or ent.kind != "articulation":
                raise Refused(f"the task {self.task.name} has no articulation named {a}: the file was recorded with "
                              "another version of the task")
            j = joints[a] = lab.joints(ent)
            width = states[f"articulation/{a}/joint_position"].shape[1]
            if width != len(j.physx):
                raise Refused(f"{a} has {width} joint positions in the file and {len(j.physx)} joints in its USD")
            if j.physx != j.newton:
                votes[a] = Vote({"physx": j.physx, "newton": j.newton}, j.limits, j.defaults)
        for a in self.rigid:
            if a not in self.task.entities:
                raise Refused(f"the task {self.task.name} has no object named {a}: the file was recorded with another "
                              "version of the task")
        self.backend, decided_by, scores = None, [], {}
        if votes:
            for k in self.keys:
                demo = data[k]
                n = int(demo.attrs["num_samples"])
                for a, v in votes.items():
                    v.add(demo[f"states/articulation/{a}/joint_position"][:n],
                          demo[f"initial_state/articulation/{a}/joint_position"][:])
            scores = {a: v.scores() for a, v in votes.items()}
            self.backend, decided_by = decide(votes)
        self.names = {a: (j.newton if self.backend == "newton" else j.physx) for a, j in joints.items()}
        self.joints = joints
        self.joint_order = {"backend": self.backend, "decided_by": decided_by, "scores": scores,
                            "same_on_both": [a for a in joints if a not in votes]}
        self.num_envs = (self.env_args.get("sim_args") or {}).get("num_envs")
        self.terrain_left_out = {}
        for ent in self.task.entities.values():
            why = terrain_left_out(ent, self.num_envs) if ent.kind == "terrain" else None
            if why:
                self.terrain_left_out[ent.name] = why
                self.notes.append(f"terrain left out: {why}")

    def _cameras(self, data, lab):
        """The cameras whose images the file holds and the plugin sends: the policy's image_rgb terms on a
        camera sensor (isaac_lab_task.image_terms), with frames as Isaac Lab's recorder wrote them, and a place to hang
        each camera. Why any other camera term is left out goes in the notes."""
        self.cameras, self._arts = [], {}
        terms = list(getattr(self.task, "cameras", None) or [])
        if not terms:
            return
        obs = data[self.keys[0]].get("obs")
        for c in terms:
            name, term = c["name"], c["term"]
            ds = obs.get(term) if obs is not None and hasattr(obs, "get") else None
            if ds is None or not hasattr(ds, "shape"):
                self.notes.append(f"camera {name}: its images ({term}) aren't in the file")
                continue
            why = None
            if c["kind"] != "rgb":
                why = f"its {c['kind']} images aren't sent; only colour images go up, as video"
            elif c["normalize"]:
                why = "its images are normalized for the policy (normalize=True), so they aren't pictures"
            else:
                fs, h, w = c["frame_stack"], c["height"], c["width"]
                want = (3 * fs, h, w) if c["channel_first"] else (h, w, 3 * fs)
                if ds.dtype != np.uint8 or tuple(ds.shape[1:]) != want:
                    why = f"its images are {ds.dtype} {tuple(ds.shape[1:])}, not uint8 {want} as its config says"
            if why is None:
                try:
                    place = lab.placement(c, self.task.entities)
                except Refused as e:
                    why = str(e)
            if why:
                self.notes.append(f"camera {name} left out: {why}")
                continue
            from .. import cameras as C
            hfov, vfov = C.fov(c["spawn"], c["width"], c["height"])
            self.cameras.append({**c, "placement": place, "hfov": hfov, "vfov": vfov})

    def _camera_poses(self, demo, n, cam):
        """(n, 7): where the camera was for each frame. Frame k is the image taken before step k (obs is recorded
        before each step, states after it), so it is placed by the state after step k-1, or the initial state for k=0."""
        from .. import cameras as C

        place = cam["placement"]
        lp, lq = np.asarray(place["local"][:3]), np.asarray(place["local"][3:])
        if place["kind"] == "env":
            return np.tile(np.concatenate([lp, lq]), (n, 1))
        a = place["entity"]
        kind = "articulation" if place["kind"] == "body" else "rigid_object"

        def before(field):  # the field for each frame: the initial state, then the states after steps 0..n-2
            states = demo[f"states/{kind}/{a}/{field}"][:n]
            first = f"initial_state/{kind}/{a}/{field}"
            first = demo[first][:1] if first in demo else states[:1]
            return np.concatenate([first, states[:n - 1]]).astype(np.float64)

        root = _pose(before("root_pose"), self.xyzw)
        p, q = root[:, :3], root[:, 3:]
        if place["kind"] == "body":
            if a not in self._arts:
                self._arts[a] = self._lab.kinematics(self.task.entities[a])
            values = dict(zip(self.names[a], before("joint_position").T))
            p, q = C.body_pose(self._arts[a], place["body"], p, q, values)
        p, q = g.compose(p, q, lp, lq)
        return np.concatenate([p, g.normalize(q)], axis=1)

    def _episode_cameras(self, demo, n, t_us):
        out = []
        step_us = int(round(self.step_s * 1e6))
        for cam in self.cameras:
            ds = demo["obs"][cam["term"]]
            m = min(n, len(ds))

            def read(a, b, ds=ds, cam=cam):
                return frames(ds, a, b, cam["channel_first"])

            out.append(EpisodeCamera(name=cam["name"], width=cam["width"], height=cam["height"], hfov=cam["hfov"],
                                     vfov=cam["vfov"], t_us=t_us[:m] - step_us,
                                     pose=self._camera_poses(demo, n, cam)[:m], read=read))
        return out

    def camera_sources(self, keys):
        """What encoding these episodes' cameras needs, from the file alone (video.jobs_for): one entry per camera per
        episode, with where its frames are."""
        out = []
        for k in keys:
            demo = self.h5["data"][k]
            n = int(demo.attrs["num_samples"])
            for cam in self.cameras:
                ds = demo["obs"][cam["term"]]
                out.append({"episode": k, "camera": cam["name"], "hdf5": str(self.path), "dataset": ds.name,
                            "channel_first": cam["channel_first"], "width": cam["width"], "height": cam["height"],
                            "frames": min(n, len(ds))})
        return out

    def facts(self):
        sim = self.env_args.get("sim_args") or {}
        return {"format_version": FORMAT_VERSION if self.xyzw else None, "task": self.task.name,
                "step_s": self.step_s, "sim_dt": sim.get("dt", self.task.sim_dt),
                "decimation": sim.get("decimation", self.task.decimation), "num_envs": sim.get("num_envs"),
                "physics": self.backend, "joint_order": self.joint_order,
                "total": _plain(self.h5["data"].attrs.get("total")), "cameras": [c["name"] for c in self.cameras],
                "episode_samples": {k: int(self.h5["data"][k].attrs["num_samples"]) for k in self.keys}}

    def models(self):
        from dataclasses import asdict
        return {"task": self.task.name, "entities": {k: asdict(e) for k, e in self.task.entities.items()},
                "articulations": self.articulations, "rigid": self.rigid, "num_envs": self.num_envs,
                "joint_names": self.names,
                "terrain_left_out": self.terrain_left_out}

    def _kept(self, demo):
        """What the replay recipe keeps of an episode, bit-exact: every dataset but the poses the pose stream carries
        and the camera images. -> ({path: array}, {path left out: why})."""
        posed = {f"states/articulation/{a}/{f}" for a in self.articulations for f in ("root_pose", "joint_position")}
        posed |= {f"states/rigid_object/{r}/root_pose" for r in self.rigid}
        video = {f"obs/{c['term']}": c["name"] for c in self.cameras}
        kept, left = {}, {}
        for path, ds in _datasets(demo):
            if path in posed:
                continue
            if path.startswith("obs/") and ds.ndim >= 4:  # (samples, height, width, channels): far too large for it
                left[path] = f"camera {video[path]}'s images, in C3D as video" if path in video else "images"
            elif ds.dtype.kind == "O":
                left[path] = "variable-length values"
            else:
                kept[path] = ds[()]
        return kept, left

    def read(self, key):
        demo = self.h5["data"][key]
        n = int(demo.attrs["num_samples"])
        t_us = np.round(np.arange(n) * self.step_s * 1e6).astype(np.int64)
        objects = []
        for a in self.articulations:
            j, names = self.joints[a], self.names[a]
            ent = self.task.entities[a]
            objects.append(Object(
                id=a, name=a, kind="robot", root=_pose(demo[f"states/articulation/{a}/root_pose"][:n], self.xyzw),
                joints=[JointInfo(nm, j.kinds[nm], *j.limits[nm]) for nm in names],
                q=demo[f"states/articulation/{a}/joint_position"][:n].astype(np.float64),
                source={"task": self.task.name, "entity": a, "usd": ent.usd_path, "variants": ent.variants,
                        "prim_path": ent.prim_path}))
        for r in self.rigid:
            ent = self.task.entities[r]
            objects.append(Object(id=r, name=r, kind="rigid",
                                  root=_pose(demo[f"states/rigid_object/{r}/root_pose"][:n], self.xyzw),
                                  source={"task": self.task.name, "entity": r, "spawn": ent.spawn,
                                          "usd": ent.usd_path, "prim_path": ent.prim_path}))
        attrs = {k: _plain(v) for k, v in demo.attrs.items()}
        success = attrs.get("success")
        outcome = ("succeeded" if success else "aborted" if self.task.success_term else "outcome_unknown") \
            if success is not None else "outcome_unknown"
        kept, left = self._kept(demo)
        replay = {"env_args": self.env_args, "attrs": attrs, "datasets": kept, "left_out": left,
                  "velocities": [p for p in kept if p.startswith("states/")
                                 and p.endswith(("/joint_velocity", "/root_velocity"))]}  # what `recipe: basic` drops
        return Episode(index=demo_number(key), key=key, start_us=None, t_us=t_us, outcome=outcome, objects=objects,
                       properties={"num_samples": n, "success": success, "seed": attrs.get("seed")}, replay=replay,
                       cameras=self._episode_cameras(demo, n, t_us))


def read(path, h5, task_packages=(), lab=None):
    r = IsaacLabReader(path, h5, task_packages, lab)
    return Recording(path=Path(path), recorder="isaaclab", title=r.task.name, facts=r.facts(), models=r.models(),
                     notes=r.notes, keys=r.keys, _read=r.read, _close=h5.close, _cameras=r.camera_sources)
