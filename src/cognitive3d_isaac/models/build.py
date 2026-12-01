"""Models for a recording: what to build, the cache, one Isaac Sim run for NVIDIA's converters, the rig step, and
boxes when a converter fails.

    models = build(recording, mode="full")      # [Model]: the scene first, then one per robot and object

A model is cached under a key that hashes everything it's built from (the USD it depends on, the task config of its
entity, the mode, and the plugin and Isaac Sim versions), so it is built once. Its C3D name is `<base>_<hash8>` of the
files it produced (gltf.content_name), so a changed model gets a new name.
"""
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import __version__
from . import boxes, gltf as G, rig as R

BUILD_VERSION = 11  # raise when the builder's output changes, so cached models are rebuilt (2: unique node names, a
# material on every primitive; 3: material values and normals where the converter reads them, no fallback colours
# on bound meshes, no lone KHR_materials_volume; 4: the scene's content name in its glTF; 5: a robot's
# meshes placed for the joint values its stage holds; 6: Unreal-made MDL materials' colours, textures at
# most 1,024 px and PNG or JPEG; 7: materials the converter can't read baked by NVIDIA's MDL distiller, a
# glowing black material drawn in its glow's colour; 8: no material extension required, so Session Replay
# loads a scene whose baked materials carry KHR_materials_clearcoat; 9: UDIM textures as atlases, a texture map the
# converter didn't write left out instead of the model going up as boxes, and copies of a mesh sharing its data;
# 10: a model over 2M triangles or 48M texture pixels simplified and its textures scaled, so C3D's optimizer could
# take it; 11: no triangle or pixel budget, a model goes up whole: the simplified warehouse's tires and robot looked
# rough in Session Replay)
MODES = ("full", "boxes", "off")
SDK_VERSION = f"cognitive3d-isaac-{__version__}"


@dataclass
class Model:
    kind: str  # "scene", "robot" or "object"
    id: str  # the object's id in the episodes; "scene" for the scene
    name: str  # the C3D mesh name, <base>_<hash8> (for the scene: its content name; its files are scene.*)
    mode: str  # "full", "boxes", or "off" (an empty scene, and box rigs whose files never go up)
    dir: Path
    files: list
    rig: dict | None = None
    notes: list = field(default_factory=list)
    drawn: bool = True  # False: an object with nothing to draw (a guide prim): no model goes up, and no pose

    @property
    def paths(self):
        return [self.dir / f for f in self.files]


@dataclass
class _Spec:
    kind: str
    id: str
    base: str
    parts: dict  # what the cache key hashes
    compose: object  # () -> dict: "stage" plus what the steps need
    title: str = ""


def default_cache():
    root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(root) / "cognitive3d-isaac" / "models"


def isaac_sim_version():
    from .. import versions

    return versions.isaac_sim() or "unknown"


def _is_url(path):
    return "://" in str(path)


def usd_digest(path):
    """A hash of a local USD file and every layer and asset it depends on; a remote one (NVIDIA's asset server, by
    Isaac Sim version) is named by its URL."""
    if not path or _is_url(path):
        return str(path)
    from pxr import UsdUtils

    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    h = hashlib.sha256()
    for f in sorted({lay.realPath for lay in layers if lay.realPath} | set(map(str, assets))):
        h.update(f.encode())
        if os.path.isfile(f):
            h.update(hashlib.sha256(Path(f).read_bytes()).digest())
    for u in sorted(map(str, unresolved)):
        h.update(b"?" + u.encode())
    return h.hexdigest()


# -- what to build


def specs(recording, task_packages=()):
    """The scene, then each robot and object the episodes move."""
    if recording.recorder == "episode_recorder":
        return _er_specs(recording)
    return _lab_specs(recording, tuple(task_packages))


def _er_specs(rec):
    from ..usd_joints import StageJoints, open_stage

    m = rec.models
    snap, sha = m["stage"], m["stage_sha256"]
    folder = Path(snap).parent.name or Path(snap).stem
    moving = [r["prim"] for r in m["robots"]] + [o["prim"] for o in m["objects"]]

    def robot(r):
        def compose():
            sj = StageJoints(open_stage(snap))
            art = next(a for a in sj.articulations if a.root_prim == r["articulation_root"])
            from .stages import isolate
            return {"sj": sj, "art": art, "labels": r["joints"], "urdf_root": r["prim"],
                    "full_stage": lambda: isolate(open_stage(snap), r["prim"]), "joints": list(r["joints"].values()),
                    "held": held_values(sj, art)}
        return _Spec("robot", r["id"], r["name"], {"stage": sha, "prim": r["prim"]}, compose)

    def inside(path):  # what moves under a prim on its own: an object's model leaves it out
        return sorted(m for m in moving if m != path and m.startswith(path.rstrip("/") + "/"))

    def thing(o):
        def compose():
            from .stages import bound_materials, deactivate, isolate
            sj = StageJoints(open_stage(snap))
            frame = G.rigid(*sj.world_pose(o["prim"])[:2])
            skip = inside(o["prim"])

            def full_stage():
                st = open_stage(snap)
                return deactivate(isolate(st, o["prim"], also=bound_materials(st, o["prim"], skip)), skip)
            return {"stage": sj.stage, "prim": o["prim"], "frame": frame, "skip": skip, "full_stage": full_stage}
        return _Spec("object", o["id"], o["name"], {"stage": sha, "prim": o["prim"], "without": inside(o["prim"])},
                     compose)

    def scene():
        from .stages import deactivate
        return {"stage": open_stage(snap), "skip": moving,
                "full_stage": lambda: deactivate(open_stage(snap), moving)}

    return [_Spec("scene", "scene", folder, {"stage": sha, "without": sorted(moving)}, scene, title=folder)] + \
        [robot(r) for r in m["robots"]] + [thing(o) for o in m["objects"]]


def _lab_specs(rec, packages):
    from ..readers.isaac_lab_task import config

    m = rec.models
    ents = m["entities"]
    task = m["task"]

    def robot(a):
        e = ents[a]
        variants = tuple(sorted(e["variants"].items()))

        def compose():
            from ..usd_joints import StageJoints
            from .stages import open_asset
            stage = open_asset(e["usd_path"], variants)
            sj = StageJoints(stage)
            arts = sj.articulations
            if e.get("articulation_root"):
                arts = [x for x in arts if x.root_prim.endswith("/" + e["articulation_root"].strip("/"))]
            root = stage.GetDefaultPrim() or next(iter(stage.GetPseudoRoot().GetChildren()))
            return {"sj": sj, "art": arts[0], "labels": None, "urdf_root": str(root.GetPath()),
                    "full_stage": lambda: open_asset(e["usd_path"], variants), "joints": m["joint_names"][a],
                    "held": held_values(sj, arts[0])}
        base = Path(str(e["usd_path"])).stem if e.get("usd_path") else a
        return _Spec("robot", a, base, {"usd": usd_digest(e["usd_path"]), "variants": variants,
                                        "root": e.get("articulation_root")}, compose)

    def thing(r):
        e = ents[r]

        def compose():
            from .stages import body_of, new_stage, spawn
            cfg = getattr(config(task, packages).scene, r)
            stage = new_stage()
            path = spawn(stage, cfg, at_origin=True)
            from ..usd_joints import StageJoints
            body = body_of(stage, path)
            frame = G.rigid(*StageJoints(stage).world_pose(body)[:2])
            return {"stage": stage, "prim": path, "frame": frame, "full_stage": lambda: stage}
        base = Path(str(e["usd_path"])).stem if e.get("usd_path") else r
        return _Spec("object", r, base, {"cfg": e["digest"], "usd": usd_digest(e.get("usd_path"))}, compose)

    left_out = set(m.get("terrain_left_out") or {})
    statics = [k for k, e in ents.items() if e["kind"] in ("static", "terrain") and k not in left_out]

    def scene():
        from .stages import lab_scene
        stage = lab_scene(config(task, packages), include_terrain=not left_out, num_envs=m.get("num_envs") or 1)
        return {"stage": stage, "skip": (), "full_stage": lambda: stage}

    env_seed = next((e["terrain"].get("env_seed") for e in ents.values() if e["kind"] == "terrain" and e["terrain"]),
                    None)  # the generated tiles' heights come from it
    parts = {"task": task, "num_envs": m.get("num_envs"), "env_seed": env_seed,
             "entities": {k: [ents[k]["digest"], usd_digest(ents[k].get("usd_path"))] for k in sorted(statics)}}
    return [_Spec("scene", "scene", task, parts, scene, title=task)] + \
        [robot(a) for a in m["articulations"]] + [thing(r) for r in m["rigid"]]


# -- building


def _key(spec, mode):
    parts = {"kind": spec.kind, "id": spec.id, "base": spec.base, "mode": mode, "parts": spec.parts,
             "builder": BUILD_VERSION, "plugin": __version__, "isaac_sim": isaac_sim_version()}
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _cached(d):
    f = d / "model.json"
    if not f.is_file():
        return None
    j = json.loads(f.read_text())
    return Model(**{**j, "dir": d})


def _store(model):
    j = asdict(model)
    j.pop("dir")
    (model.dir / "model.json").write_text(json.dumps(j, indent=1))
    return model


def held_values(sj, art):
    """{joint name: value (rad or m)} of each movable joint as the stage holds its bodies: the pose the converter's glTF
    is in. An Episode Recorder snapshot exported after a run holds the robot where the run left it."""
    import numpy as np

    from ..readers.episode_recorder import joint_values

    def pose(body):
        if body is None:  # the world
            return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
        return sj.world_pose(body)[:2]

    return {j.name: float(joint_values(j, *pose(j.body0), *pose(j.body1))) for j in art.movable}


def _boxes(spec, c, out, why=None, mode="boxes"):
    if spec.kind == "robot":
        doc, blob, rig = boxes.robot(c["sj"], c["art"], None, c["labels"])
    elif spec.kind == "object":
        doc, blob, rig = boxes.thing(c["stage"], c["prim"], c["frame"], None, G.safe(spec.base), skip=c.get("skip", ()))
    else:
        doc, blob = boxes.scene(c["stage"], c["skip"])
        rig = None
    notes = [f"built as boxes: {why}"] if why else []
    return _finish(spec, doc, blob, {}, rig, out, mode, notes)


def _finish(spec, doc, blob, images, rig, out, mode, notes):
    G.for_replay(doc, keep=[lk["link"] for lk in rig["links"]] if rig else (), blob=blob)
    doc, blob = G.share_accessors(doc, blob)  # the converter writes each copy of a mesh in full
    images, same = G.share_images(doc, images)
    notes = list(notes) + ([f"{same} texture file(s) were copies of another and went up once"] if same else [])
    drawn = spec.kind != "object" or G.draws(doc)
    if not drawn:
        notes = notes + ["nothing of its own to draw: left out of the sessions"]
    name = G.content_name(spec.base + ("_boxes" if mode in ("boxes", "off") else ""), doc, blob, images)
    if rig is not None:
        rig["mesh"] = name
    if spec.kind == "scene":
        files = G.save(G.marked(doc, name), blob, images, out, "scene")
        (out / "settings.json").write_text(json.dumps({"scale": 1, "sceneName": spec.title, "sdkVersion": SDK_VERSION}))
        files.append("settings.json")
    else:
        files = G.save(doc, blob, images, out, name)
        (out / f"{name}.rig.json").write_text(json.dumps(rig, indent=1))
    return _store(Model(spec.kind, spec.id, name, mode, out, files, rig, notes, drawn))


def _full(spec, c, raw, out, notes=()):
    missing = []
    doc, blob, images = G.load(raw / "model.gltf", missing)
    notes = list(notes)
    if missing:  # one map left out costs that map, not the model
        names = sorted(Path(u).name for u in missing)
        notes.append(f"drawn without {len(names)} texture map(s) Isaac Sim's converter didn't write: "
                     + ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else ""))
    if spec.kind == "robot":
        doc, rig = R.robot(doc, (raw / "model.urdf").read_text(), None, joints=c["joints"], held=c.get("held"))
    elif spec.kind == "object":
        doc, rig = R.placed(doc, G.safe(spec.base), c["frame"]), R.object_rig(None, G.safe(spec.base))
    else:
        doc, rig = R.placed(doc, "scene"), None
    return _finish(spec, doc, blob, images, rig, out, "full", notes)


def build_all(recordings, mode="full", cache=None, task_packages=(), kit_python=None, log=print, progress=None):
    """[Recording] -> [[Model]], in the same order. Every full model that isn't cached is converted in one Isaac Sim
    run. A model whose converter fails goes up as boxes, with a note saying why. progress(step, done, total), step
    "preparing" (each model looked up or its stage made ready), then "converting" and "finishing" (the models Isaac
    Sim converts), so the panel can say how far it is."""
    if mode not in MODES:
        raise ValueError(f"models must be one of {MODES}, not {mode}")
    cache = Path(cache or default_cache())
    tick = progress or (lambda *a: None)
    every = [(rec, list(specs(rec, task_packages))) for rec in recordings]
    total, seen = sum(len(sp) for _, sp in every), 0
    results, todo, queued = [], [], {}
    for rec, rec_specs in every:
        row = []
        for spec in rec_specs:
            seen += 1
            tick("preparing", seen, total)
            if mode == "off" and spec.kind == "scene":
                key = _key(spec, mode)
                out = cache / key[:24]
                row.append(_cached(out) or _empty_scene(spec, out))
                continue
            key = _key(spec, mode)
            out = cache / key[:24]
            model = _cached(out)
            if model is None and key in queued:  # another file in this batch uses the same model
                queued[key].append((len(results), len(row)))
            elif model is None:
                if out.exists():
                    shutil.rmtree(out)
                out.mkdir(parents=True)
                c = spec.compose()
                if mode in ("boxes", "off"):  # off: box rigs drive the pose stream; their files never go up
                    model = _boxes(spec, c, out, mode=mode)
                else:
                    raw = out / "raw"
                    raw.mkdir()
                    from .stages import export
                    export(c["full_stage"](), raw / "model.usd", for_urdf=spec.kind == "robot")
                    job = {"usd": str(raw / "model.usd"), "gltf": str(raw / "model.gltf"),
                           "urdf": str(raw / "model.urdf") if spec.kind == "robot" else None,
                           "root": c.get("urdf_root")}
                    todo.append((spec, c, out, job, key))
                    queued[key] = [(len(results), len(row))]
            row.append(model)
        results.append(row)
    if todo:
        outcomes = _convert([t[3] for t in todo], cache, kit_python, log,
                            lambda done: tick("converting", done, len(todo)))
        for k, ((spec, c, out, job, key), res) in enumerate(zip(todo, outcomes), start=1):
            tick("finishing", k, len(todo))
            raw = out / "raw"
            if res.get("ok"):
                try:
                    model = _full(spec, c, raw, out, res.get("notes", ()))
                except Exception as e:  # noqa: BLE001 - the rig step's failure becomes a boxes note
                    model = _boxes(spec, c, out, f"the rig step failed: {e}")
            else:
                model = _boxes(spec, c, out, res.get("error") or "the converter failed")
            shutil.rmtree(raw, ignore_errors=True)
            for i, k in queued[key]:
                results[i][k] = model
    return results


def build(recording, mode="full", **kw):
    return build_all([recording], mode, **kw)[0]


def _empty_scene(spec, out):
    out.mkdir(parents=True, exist_ok=True)
    doc, blob = G.empty_doc("scene")
    return _finish(spec, doc, blob, {}, None, out, "off", ["models are off"])


def _kill_tree(proc):
    """Ends a child started in a group of its own, with whatever it started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        import signal

        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def _convert(jobs, cache, kit_python, log, converted=None, module="cognitive3d_isaac.models.kit", what=None):
    """Runs kit.py (or another `module` with its main) in a child process: Isaac Sim with no window, once for every job.
    converted(n) as jobs end."""
    run = cache / "runs" / hashlib.sha256(json.dumps(jobs).encode()).hexdigest()[:16]
    run.mkdir(parents=True, exist_ok=True)
    jobs_file = run / "jobs.json"
    jobs_file.write_text(json.dumps(jobs, indent=1))
    result = jobs_file.with_suffix(".result.json")
    result.unlink(missing_ok=True)
    done_file = jobs_file.with_suffix(".progress")
    done_file.unlink(missing_ok=True)
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log(what or f"models: starting Isaac Sim to convert {len(jobs)} model(s)")
    import time

    from .. import versions

    with open(run / "kit.log", "w") as out:
        # a group of its own, so a stop ends Isaac Sim too: a standalone install's launcher runs it as its own child
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else
                 {"start_new_session": True})
        proc = subprocess.Popen([kit_python or versions.kit_python(), "-m", module, str(jobs_file)],
                                stdout=out, stderr=subprocess.STDOUT, env=env, **group)
        t0, last = time.monotonic(), -1
        try:
            while proc.poll() is None:
                if time.monotonic() - t0 > 3600:
                    break
                n = done_file.read_text().count("\n") if done_file.is_file() else 0
                if converted is not None and n != last:
                    converted(n)  # may raise: the upload was stopped
                    last = n
                time.sleep(0.5)
        finally:
            if proc.poll() is None:  # timed out, or stopped: Isaac Sim's child run doesn't outlive the upload
                _kill_tree(proc)
    if not result.is_file():
        why = f"Isaac Sim didn't finish (exit {proc.returncode}; log: {run / 'kit.log'})"
        return [{"ok": False, "error": why} for _ in jobs]
    return json.loads(result.read_text())
