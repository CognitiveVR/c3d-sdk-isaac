"""What an Isaac Lab task's registered config says, read in Isaac Lab's Python without launching the simulation
(`resolve_task_config`, about 2 s per task, cached per process), and its articulations' joints from their USD.

Everything Isaac Lab is imported here and only when an Isaac Lab file is read, so the rest of the package works
without it. Isaac Lab's Mimic tasks are registered too, as Isaac Lab's recorder registers them, and a task
from the user's own package is found and registered by itself (task_finder.py).
"""
import functools
import hashlib
import importlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..recording import Refused

NEEDS_LAB = "reading Isaac Lab datasets needs Isaac Lab 3.0 in this Python (run c3d-isaac with Isaac Lab's Python)"


@dataclass
class Entity:
    name: str
    kind: str  # "articulation", "rigid_object", "static", "light", "terrain" or "other"
    cfg: str  # the config class name
    prim_path: str | None = None
    spawn: str | None = None  # the spawner config class name
    usd_path: str | None = None
    variants: dict = field(default_factory=dict)
    init_joint_pos: dict = field(default_factory=dict)
    articulation_root: str | None = None  # ArticulationCfg.articulation_root_prim_path
    terrain: dict | None = None
    init_pos: tuple = (0.0, 0.0, 0.0)  # init_state: where it was spawned (env frame for {ENV_REGEX_NS} prims)
    init_rot: tuple = (0.0, 0.0, 0.0, 1.0)  # xyzw, as Isaac Lab 3.0 writes it
    digest: str | None = None  # a hash of the entity's whole config: a model built from it is rebuilt when it changes


@dataclass
class Task:
    name: str
    sim_dt: float
    decimation: int
    success_term: bool
    entities: dict  # name -> Entity
    cameras: list = field(default_factory=list)  # the policy's camera image terms, as dicts (image_terms)

    @property
    def step_s(self):
        return self.sim_dt * self.decimation


def _digest(cfg):
    from isaaclab.utils import class_to_dict

    text = json.dumps(class_to_dict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def terrain_left_out(entity, num_envs):
    """Why a task's terrain can't be rebuilt where the robot was, or None when it can (decided 2026-11-12, the env seed
    2026-11-16). A plane or a USD terrain always can. Generated terrain needs:
    - a seed on the generator, which picks each tile's type and difficulty;
    - the env config's own seed: Isaac Lab seeds NumPy and torch with it before it builds the scene, and random_rough
      and boxes tiles draw their heights from those, so without it they come out differently every run;
    - envs on a grid, else the curriculum puts each env on a random tile, which the file doesn't record;
    - one env, else the file doesn't say which env each episode ran in."""
    t = entity.terrain or {}
    if t.get("type") != "generator":
        return None
    why = []
    if t.get("seed") is None:
        why.append("the task's terrain generator has no seed, so the terrain can't be rebuilt as it was recorded; set "
                   "a seed on the terrain generator")
    if t.get("env_seed") in (None, -1):
        why.append("the task's env config sets no seed, so tiles with random heights can't be rebuilt as recorded; "
                   "set seed on the task's env config")
    if t.get("use_terrain_origins", True):
        why.append("the task puts each env on a terrain tile the curriculum picks at random, and the file doesn't "
                   "record which, so the robot can't be placed on it; set use_terrain_origins=False on the terrain")
    if num_envs is not None and int(num_envs) != 1:
        why.append(f"the file was recorded with {int(num_envs)} envs and doesn't say which env each episode ran in; "
                   "record with one env")
    return "; ".join(why) or None


def _plain(obj):
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    return {k: v for k, v in vars(obj).items() if not k.startswith("_") and v is not None}


_MODULE = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", re.ASCII)


def mimic_source(tasks_file):
    """The folder that holds Isaac Lab's Mimic package in the checkout isaaclab_tasks (its __init__.py: tasks_file) is
    installed from, `<checkout>/source/isaaclab_mimic`, or None (a wheel install, say)."""
    for parent in list(Path(tasks_file).resolve().parents)[:4]:
        if (parent / "isaaclab_mimic" / "isaaclab_mimic" / "__init__.py").is_file():
            return parent / "isaaclab_mimic"
    return None


@functools.cache
def mimic():
    """Registers Isaac Lab's Mimic tasks (the ...-Mimic-v0 ones), as Isaac Lab's recorder does: record_demos.py
    imports isaaclab_mimic.envs. The installed package when there is one; else its source in the Isaac Lab
    checkout, put on this process's path and nothing installed: installing the plugin is the only install, and whatever
    a feature needs ships in its pip install or is already in Isaac Sim or Isaac Lab. Mimic
    needs only isaaclab, isaaclab_assets and isaaclab_tasks. -> None, or why Mimic's tasks aren't registered. Two
    contrib stack ids are registered by both isaaclab_tasks and Mimic; Mimic's wins, as in the recorder."""
    try:
        importlib.import_module("isaaclab_mimic.envs")
        return None
    except ModuleNotFoundError as e:
        if e.name != "isaaclab_mimic":
            return f"Isaac Lab's Mimic package can't be imported: {type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001 - whatever Mimic raises on import
        return f"Isaac Lab's Mimic package can't be imported: {type(e).__name__}: {e}"
    import isaaclab_tasks

    src = mimic_source(isaaclab_tasks.__file__)
    if src is None:
        return "Isaac Lab's Mimic package isn't installed, and its source isn't in this Isaac Lab's folder"
    sys.path.append(str(src))
    try:
        importlib.import_module("isaaclab_mimic.envs")
    except Exception as e:  # noqa: BLE001
        return f"Isaac Lab's Mimic tasks can't be loaded from {src}: {type(e).__name__}: {e}"
    return None


def package_names(text):
    """Task packages as typed: module names separated by commas or spaces, in order, each once. Raises ValueError for
    anything that isn't a module name, a folder or a file most likely."""
    out = []
    for name in re.split(r"[,\s]+", (text or "").strip()):
        if not name:
            continue
        if "/" in name or "\\" in name or name.endswith(".py"):
            raise ValueError(f"{name}: give the module's name, like my_tasks, not a folder or a file")
        if not _MODULE.fullmatch(name):
            raise ValueError(f"{name} isn't a module name (like my_tasks or my_package.tasks)")
        if name not in out:
            out.append(name)
    return out


@functools.lru_cache(maxsize=64)
def config(name, packages=()):
    """The task's registered env config. Refused when Isaac Lab is missing or the task isn't registered here."""
    try:
        import isaaclab_tasks  # noqa: F401  (registers Isaac Lab's own tasks)
        from isaaclab_tasks.utils import resolve_task_config
    except ImportError as e:
        raise Refused(NEEDS_LAB) from e
    no_mimic = mimic()
    for p in packages:
        try:
            importlib.import_module(p)
        except Exception as e:  # noqa: BLE001 - whatever the user's package raises on import
            raise Refused(f"the task package {p} can't be imported: {type(e).__name__}: {e}. Install it into this "
                          "Python, or remove it from Task packages in Settings (or from --task-package)") from e
    import gymnasium as gym

    if name not in gym.registry:
        # a task from the user's own package: find and import the module that registers it
        from .task_finder import find_registering_module

        found, why = find_registering_module(name, lambda: name in gym.registry)
        if found is None:
            tried = f" (tried: {'; '.join(why)})" if why else ""
            raise Refused(f"task {name} isn't registered in this Isaac Lab, and no package this Python can import "
                          f"registers it{tried}. Install the package that defines it into the Python Isaac Sim runs "
                          "in, as Isaac Lab's own setup does (pip install -e on its folder)"
                          + (f". {no_mimic}" if no_mimic else ""))
    try:
        cfg, _ = resolve_task_config(name, None, overrides=[])  # overrides=[]: never read this process's argv
    except Exception as e:  # noqa: BLE001 - the task's own config failing to load
        raise Refused(f"task {name} is registered, but its config can't be loaded: {type(e).__name__}: "
                      f"{str(e).strip()}") from e
    return cfg


@functools.lru_cache(maxsize=64)
def task(name, packages=()):
    """The task's config, as Entities. Refused when Isaac Lab is missing or the task isn't registered here."""
    cfg = config(name, packages)
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.terrains import TerrainImporterCfg

    entities = {}
    for ename, ent in vars(cfg.scene).items():
        if isinstance(ent, TerrainImporterCfg):
            gen = getattr(ent, "terrain_generator", None)
            entities[ename] = Entity(ename, "terrain", type(ent).__name__, prim_path=ent.prim_path,
                                     usd_path=getattr(ent, "usd_path", None),
                                     terrain={"type": ent.terrain_type,
                                              "generator": type(gen).__name__ if gen is not None else None,
                                              "seed": getattr(gen, "seed", None) if gen is not None else None,
                                              "use_terrain_origins": bool(getattr(ent, "use_terrain_origins", True)),
                                              "env_seed": getattr(cfg, "seed", None)},
                                     digest=_digest(ent))
            continue
        if not isinstance(ent, AssetBaseCfg):
            continue  # sensors and scene settings
        kind = ("articulation" if isinstance(ent, ArticulationCfg) else
                "rigid_object" if isinstance(ent, RigidObjectCfg) else
                "static" if type(ent) is AssetBaseCfg else "other")
        spawn = getattr(ent, "spawn", None)
        init = getattr(ent, "init_state", None)
        if spawn is not None and "Light" in type(spawn).__name__:
            kind = "light"
        entities[ename] = Entity(
            ename, kind, type(ent).__name__, prim_path=ent.prim_path,
            spawn=type(spawn).__name__ if spawn is not None else None,
            usd_path=getattr(spawn, "usd_path", None), variants=_plain(getattr(spawn, "variants", None)),
            init_joint_pos=dict(getattr(init, "joint_pos", None) or {}) if kind == "articulation" else {},
            articulation_root=getattr(ent, "articulation_root_prim_path", None),
            init_pos=tuple(float(v) for v in getattr(init, "pos", (0, 0, 0))),
            init_rot=tuple(float(v) for v in getattr(init, "rot", (0, 0, 0, 1))), digest=_digest(ent))
    terms = getattr(cfg, "terminations", None)
    return Task(name=name, sim_dt=float(cfg.sim.dt), decimation=int(cfg.decimation),
                success_term=getattr(terms, "success", None) is not None, entities=entities,
                cameras=image_terms(cfg))


def _defaults(func):
    """An observation function's keyword defaults: a term's config leaves out what it doesn't set, and the
    observation manager fills it from these."""
    import inspect

    target = func.__call__ if isinstance(func, type) else func
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return {}
    return {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}


def image_terms(cfg):
    """The terms of the policy's observations, the group Isaac Lab's recorder writes as `obs`
    (envs/mdp/recorders/recorders.py:44-45), that read a camera sensor, each as a dict: the term and sensor names, the
    term's kind ("rgb" for image_rgb, "depth" for image_depth, else the function's name) and its image parameters, and
    what placing the camera needs from the sensor's config."""
    from isaaclab.managers import ObservationTermCfg
    from isaaclab.sensors import CameraCfg

    try:
        from isaaclab.envs.mdp.observations import image_depth, image_rgb
    except ImportError:  # an Isaac Lab without them has no image terms of theirs
        image_depth = image_rgb = None
    group = getattr(getattr(cfg, "observations", None), "policy", None)
    out = []
    for term_name, term in (vars(group).items() if group is not None else ()):
        if not isinstance(term, ObservationTermCfg):
            continue
        params = {**_defaults(term.func), **dict(term.params or {})}
        sensor = params.get("sensor_cfg")
        sname = getattr(sensor, "name", None)
        scfg = getattr(cfg.scene, sname, None) if sname else None
        if not isinstance(scfg, CameraCfg):
            continue
        func = term.func
        is_cls = isinstance(func, type)
        kind = ("rgb" if is_cls and image_rgb is not None and issubclass(func, image_rgb) else
                "depth" if is_cls and image_depth is not None and issubclass(func, image_depth) else
                getattr(func, "__name__", type(func).__name__))
        spawn = scfg.spawn
        out.append({
            "term": term_name, "name": sname, "kind": kind, "prim_path": scfg.prim_path,
            "offset": {"pos": [float(v) for v in scfg.offset.pos], "rot": [float(v) for v in scfg.offset.rot],
                       "convention": scfg.offset.convention},
            "spawn": None if spawn is None else {
                "projection": getattr(spawn, "projection_type", "pinhole"),
                "focal_length": getattr(spawn, "focal_length", None),
                "horizontal_aperture": getattr(spawn, "horizontal_aperture", None),
                "vertical_aperture": getattr(spawn, "vertical_aperture", None)},
            "width": int(scfg.width), "height": int(scfg.height),
            "data_type": params.get("data_type"), "normalize": bool(params.get("normalize", True)),
            "frame_stack": int(params.get("frame_stack") or 1), "channel_first": bool(params.get("channel_first"))})
    return out


@functools.lru_cache(maxsize=16)
def asset_joints(usd_path, variants=()):
    """usd_joints.StageJoints of an asset, opened the way Isaac Lab spawns it: fetched with its dependencies
    (retrieve_file_path), variants selected on its default prim."""
    from ..models.stages import open_asset
    from ..usd_joints import StageJoints

    return StageJoints(open_asset(usd_path, variants))


@functools.lru_cache(maxsize=64)
def articulation(usd_path, variants=(), root=None):
    """usd_joints.Articulation of an asset (asset_joints)."""
    arts = asset_joints(usd_path, variants).articulations
    if root:
        arts = [a for a in arts if a.root_prim.endswith("/" + root.strip("/"))]
    if len(arts) != 1:
        raise Refused(f"{usd_path} holds {len(arts)} articulations{' at ' + root if root else ''}; expected one")
    return arts[0]


@dataclass
class Joints:
    """What the reader needs about one articulation."""
    physx: list  # joint names in PhysX's order
    newton: list  # and in Newton's
    kinds: dict  # name -> "revolute" or "prismatic"
    limits: dict  # name -> (lower, upper), rad or m
    defaults: dict  # name -> default position from the config


class IsaacLab:
    """Tasks and joints from the Isaac Lab installed in this Python (tests pass a stand-in to the reader)."""

    def task(self, name, packages=()):
        return task(name, tuple(packages))

    def placement(self, camera, entities):
        return placement(camera, entities)

    def kinematics(self, entity):
        """The articulation's USD joints, for placing a camera on it (usd_joints.Articulation)."""
        return articulation(entity.usd_path, tuple(sorted(entity.variants.items())), entity.articulation_root)

    def joints(self, entity):
        if not entity.usd_path:
            raise Refused(f"{entity.name} is spawned from {entity.spawn}, not a USD file; such assets aren't read yet")
        a = articulation(entity.usd_path, tuple(sorted(entity.variants.items())), entity.articulation_root)
        if a.unsupported:
            raise Refused(f"{entity.name} has {a.unsupported[0].kind} joints, which aren't read yet")
        names = a.physx_order()
        return Joints(physx=names, newton=a.newton_order(), kinds={j.name: j.kind for j in a.movable},
                      limits={j.name: (j.lower, j.upper) for j in a.movable},
                      defaults=defaults(entity.init_joint_pos, names))


def defaults(init_joint_pos, names):
    """Default joint positions from the config's patterns, as Isaac Lab matches them (unmatched joints: 0)."""
    from isaaclab.utils.string import resolve_matching_names_values

    out = dict.fromkeys(names, 0.0)
    if init_joint_pos:
        try:
            _, matched, values = resolve_matching_names_values(init_joint_pos, list(names))
            out.update(zip(matched, values))
        except ValueError:
            import re
            for pattern, v in init_joint_pos.items():
                for n in names:
                    if re.fullmatch(pattern, n):
                        out[n] = v
    return out


def placement(camera, entities):
    """Where a camera hangs (cameras.py says how Isaac Lab places one), from its image term's dict
    (image_terms) and the task's entities: {"kind": "env" | "body" | "root", "entity", "body", "local"}: the camera's ROS
    optical frame in the env origin ("env"), in a robot's rigid body ("body") or in a rigid object's root ("root"), as
    [px, py, pz, qx, qy, qz, qw]. Raises Refused with why it can't be placed."""
    import numpy as np

    from .. import cameras as C
    from .. import geometry as g

    if camera.get("spawn") is None:
        raise Refused("it's a camera the task's assets already hold (its config spawns none), which isn't placed yet")
    off = camera["offset"]
    op, oq = C.optical_offset(off["pos"], off["rot"], off["convention"])
    path = camera["prim_path"]
    if path.rsplit("/", 1)[0] == C.ENV:
        return {"kind": "env", "entity": None, "body": None, "local": [*op, *oq]}
    owners = sorted((e for e in entities.values() if e.prim_path and C.under(path, e.prim_path) is not None),
                    key=lambda e: len(e.prim_path), reverse=True)
    if not owners:
        raise Refused(f"it hangs under {path.rsplit('/', 1)[0]}, which isn't the env or anything the file records")
    ent = owners[0]
    rest = C.under(path, ent.prim_path)
    if ent.kind == "rigid_object":
        if rest.count("/") > 0:
            raise Refused(f"it hangs inside {ent.name}, below the object's own prim, which isn't placed yet")
        return {"kind": "root", "entity": ent.name, "body": None, "local": [*op, *oq]}
    if ent.kind != "articulation" or not ent.usd_path:
        raise Refused(f"it hangs on {ent.name}, which the file doesn't record the motion of")
    sj = asset_joints(ent.usd_path, tuple(sorted(ent.variants.items())))
    stage = sj.stage
    root = str((stage.GetDefaultPrim() or next(iter(stage.GetPseudoRoot().GetChildren()))).GetPath())
    own = C.match_prim(stage, root, rest)  # Isaac Lab puts the camera below its prim path when that is a body
    if own is not None and own in sj._body_set:
        parent = own
    else:
        parent = C.match_prim(stage, root, rest.rsplit("/", 1)[0] if "/" in rest else "")
    if parent is None:
        raise Refused(f"its parent {path.rsplit('/', 1)[0]} isn't in {ent.name}'s USD")
    body = C.body_of(sj, parent)
    art = articulation(ent.usd_path, tuple(sorted(ent.variants.items())), ent.articulation_root)
    if body is None or body not in art.bodies:
        raise Refused(f"its parent {parent} isn't on one of {ent.name}'s moving bodies")
    rp, rq = C.relative(sj, body, parent)
    lp, lq = g.compose(rp, rq, op, oq)
    return {"kind": "body", "entity": ent.name, "body": body, "local": [*np.asarray(lp).tolist(), *g.normalize(lq).tolist()]}
