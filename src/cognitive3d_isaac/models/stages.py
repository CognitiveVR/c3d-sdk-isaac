"""The USD stages models are built from, composed without Isaac Sim running: pxr, plus Isaac Lab's own spawners for
Isaac Lab tasks (they compose into an in-memory stage through `use_stage`). Nothing here
writes to the user's files: changes go to the session layer, or to flattened copies in the model cache.
"""
import contextlib
import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from ..usd_fields import register

register()  # Kit's prim metadata, so a flattened copy keeps it quietly

ENV0 = "/World/envs/env_0"
_LIMITS = ("urdf:limit:velocity", "urdf:limit:effort")


def isolate(stage, keep, also=()):
    """Deactivate (session layer) every prim that is neither on the path to `keep` (or to one in `also`) nor under it."""
    kept = [Sdf.Path(p) for p in (keep, *also)]
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for anc in sorted({a for k in kept for a in [Sdf.Path.absoluteRootPath, *k.GetPrefixes()[:-1]]}):
            prim = stage.GetPrimAtPath(anc)
            if not prim.IsValid() or not prim.IsActive():
                continue
            for child in prim.GetChildren():
                if not any(k.HasPrefix(child.GetPath()) or child.GetPath().HasPrefix(k) for k in kept):
                    child.SetActive(False)
    return stage


def bound_materials(stage, root, skip=()):
    """The materials bound to geometry under root (but not under skip) that live outside it: an object's model keeps
    them, as Isaac's ground keeps its material beside its mesh, not under it."""
    root, skip = Sdf.Path(root), [Sdf.Path(s) for s in skip]
    out = set()
    it = iter(Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()))
    for p in it:
        if any(p.GetPath().HasPrefix(s) for s in skip):
            it.PruneChildren()
            continue
        if p.IsA(UsdGeom.Gprim) or p.IsA(UsdGeom.Subset):
            mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
            if mat and not mat.GetPath().HasPrefix(root):
                out.add(str(mat.GetPath()))
    return sorted(out)


def deactivate(stage, paths):
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for p in paths:
            prim = stage.GetPrimAtPath(p)
            if prim.IsValid():
                prim.SetActive(False)
    return stage


def export(stage, path, for_urdf=False):
    """The composed stage flattened into one file of ours, with shapes as meshes and materials and normals as the
    Asset Converter reads them. for_urdf: also give every revolute and prismatic joint the velocity and effort limits
    NVIDIA's URDF exporter insists on (Isaac Lab sets them at run time; they don't shape the rig)."""
    uninstance_materials(stage)
    layer = stage.Flatten()
    flat = Usd.Stage.Open(layer)
    anchor_udim(stage, flat)
    meshify(flat)
    bake_materials(flat)
    bake_normals(flat)
    if for_urdf:
        for p in flat.Traverse():
            if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint):
                for attr in _LIMITS:
                    if not p.HasAttribute(attr) and not (attr.endswith("velocity") and p.HasAttribute("newton:velocityLimit")):
                        p.CreateAttribute(attr, Sdf.ValueTypeNames.Float).Set(1000.0)
    layer.Export(str(path))
    return path


def anchor_udim(stage, flat):
    """Each UDIM texture path (`name.<UDIM>.png`) in the flattened copy made absolute, from the layer it's written in.
    Flatten anchors only paths that name a file, and none is named `<UDIM>`, so one written as `Textures/x.<UDIM>.png`
    (iw_hub's AMR) stayed relative to a folder the copy isn't in, and its tiles weren't found."""
    import os

    from . import udim

    for prim in stage.Traverse():
        if not (prim.IsA(UsdShade.Shader) or prim.IsA(UsdShade.NodeGraph)):
            continue
        for attr in prim.GetAttributes():
            if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            value = attr.Get()
            if not value or udim.UDIM not in value.path or os.path.isabs(value.path):
                continue
            spec = next((sp for sp in attr.GetPropertyStack() if sp.HasDefaultValue() and sp.default
                         and getattr(sp.default, "path", None) == value.path), None)
            folder = os.path.dirname(spec.layer.realPath) if spec is not None and spec.layer.realPath else None
            if not folder:
                continue
            path = os.path.normpath(os.path.join(folder, value.path))
            if udim.tiles(path):
                flat.GetAttributeAtPath(attr.GetPath()).Set(Sdf.AssetPath(path))


def _prim_paths(layer):
    paths = []
    layer.Traverse(Sdf.Path.absoluteRootPath, lambda p: paths.append(p) if p.IsPrimPath() else None)
    return paths


# -- USD's shape primitives as meshes: NVIDIA's Asset Converter skips them (UR10 reach's CuboidCfg table and an
# Episode Recorder scene's Ground cube came out missing)

_SHAPES = {"Cube", "Sphere", "Cylinder", "Cone", "Capsule", "Plane"}
_SEG = 32


def _axis(pts, axis):
    """Points built along Z, turned so Z becomes the shape's axis (a cyclic swap: a proper rotation)."""
    if axis == "X":
        return pts[:, [2, 0, 1]]
    if axis == "Y":
        return pts[:, [1, 2, 0]]
    return pts


def _ring(r, z, n=_SEG):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], axis=1)


def _lathe(rows):
    """Rows of points from top to bottom, each a ring or a single point closing an end -> (points, counts, indices),
    wound so the faces look outward."""
    starts, n, counts, idx = [], 0, [], []
    for r in rows:
        starts.append(n)
        n += len(r)
    for k in range(len(rows) - 1):
        sa, sb, a, b = starts[k], starts[k + 1], rows[k], rows[k + 1]
        if len(a) == 1:
            for j in range(len(b)):
                counts.append(3)
                idx += [sa, sb + j, sb + (j + 1) % len(b)]
        elif len(b) == 1:
            for j in range(len(a)):
                counts.append(3)
                idx += [sa + j, sb, sa + (j + 1) % len(a)]
        else:
            for j in range(len(a)):
                counts.append(4)
                idx += [sa + j, sb + j, sb + (j + 1) % len(a), sa + (j + 1) % len(a)]
    return np.concatenate(rows), counts, idx


def _join(parts):
    pts, counts, idx, n = [], [], [], 0
    for p, c, i in parts:
        pts.append(p)
        counts += c
        idx += [n + k for k in i]
        n += len(p)
    return np.concatenate(pts), counts, idx


def _shape_mesh(prim):
    """(points, face vertex counts, face vertex indices) for a shape primitive, in its own space."""
    t = prim.GetTypeName()

    def get(name, default):
        a = prim.GetAttribute(name)
        return a.Get() if a and a.HasValue() else default

    if t == "Cube":
        h, faces = get("size", 2.0) / 2, []
        for n in range(3):
            u, v = (n + 1) % 3, (n + 2) % 3
            for sgn in (1, -1):
                quad = np.zeros((4, 3))
                for k, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
                    quad[k, n], quad[k, u], quad[k, v] = sgn * h, a * h, b * h * sgn
                faces.append((quad, [4], [0, 1, 2, 3]))
        return _join(faces)
    if t == "Plane":
        w, ln = get("width", 2.0) / 2, get("length", 2.0) / 2
        quad = np.array([[-w, -ln, 0], [w, -ln, 0], [w, ln, 0], [-w, ln, 0]])
        return _axis(quad, get("axis", "Z")), [4], [0, 1, 2, 3]
    r, h = get("radius", 1.0), get("height", 2.0) / 2
    top, bottom = np.array([[0.0, 0, h]]), np.array([[0.0, 0, -h]])
    if t == "Sphere":
        rings = [_ring(r * math.sin(math.pi * k / 16), r * math.cos(math.pi * k / 16)) for k in range(1, 16)]
        return _lathe([np.array([[0.0, 0, r]])] + rings + [np.array([[0.0, 0, -r]])])
    if t == "Cylinder":
        p, c, i = _join([_lathe([top, _ring(r, h)]), _lathe([_ring(r, h), _ring(r, -h)]), _lathe([_ring(r, -h), bottom])])
    elif t == "Cone":
        p, c, i = _join([_lathe([top, _ring(r, -h)]), _lathe([_ring(r, -h), bottom])])
    else:  # Capsule: a cylinder of `height` between two half spheres
        cap = [(r * math.sin(math.pi / 2 * k / 8), r * math.cos(math.pi / 2 * k / 8)) for k in range(1, 9)]
        rows = [np.array([[0.0, 0, h + r]])] + [_ring(rr, h + z) for rr, z in cap] + \
               [_ring(rr, -h - z) for rr, z in cap[::-1]] + [np.array([[0.0, 0, -h - r]])]
        p, c, i = _lathe(rows)
    return _axis(p, get("axis", "Z")), c, i


def meshify(stage):
    """Every shape primitive in the stage (prototypes too) becomes a Mesh of the same shape, keeping its transform,
    material and colour. Only ever run on a flattened copy of ours."""
    layer = stage.GetRootLayer()
    for path in _prim_paths(layer):
        spec = layer.GetPrimAtPath(path)
        if spec is None or spec.typeName not in _SHAPES:
            continue
        prim = stage.GetPrimAtPath(path)
        pts, counts, idx = _shape_mesh(prim)
        for name in ("size", "radius", "height", "axis", "width", "length", "extent"):
            if name in spec.properties:
                spec.RemoveProperty(spec.properties[name])
        spec.typeName = "Mesh"
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in idx]))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, pts.min(axis=0))), Gf.Vec3f(*map(float, pts.max(axis=0)))]))
    return stage


# -- materials and normals as NVIDIA's Asset Converter reads them (Isaac Lab's Franka came out white,
# metallic and blotched)

_FALLBACK = ("primvars:displayColor", "primvars:displayOpacity")


def uninstance_materials(stage):
    """Instancing off (session layer) for every instance that holds a shader. A material inside an instance links to
    values on a prim of that instance, which a flattened prototype can't name, so bake_materials could not resolve
    them; converted models barely share meshes anyway."""
    def holds_shader(prim):
        return any(p.IsA(UsdShade.Shader) for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        while True:  # an instance inside an instance shows up once the outer one is off
            todo = [p for p in stage.Traverse() if p.IsInstance() and holds_shader(p)]
            if not todo:
                return stage
            for p in todo:
                p.SetInstanceable(False)


def _reads_fallback(material):
    """Whether a material's own network reads the display colour or opacity (a UsdPrimvarReader on either)."""
    for p in Usd.PrimRange(material.GetPrim()):
        sh = UsdShade.Shader(p)
        if not sh or not str(sh.GetIdAttr().Get() or "").startswith("UsdPrimvarReader"):
            continue
        var = sh.GetInput("varname")
        if var and str(var.Get() or "") in ("displayColor", "displayOpacity"):
            return True
    return False


def _bound(prim):
    """The materials bound to a gprim or to its material subsets."""
    mats = []
    for p in [prim] + [s.GetPrim() for s in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()]:
        for purpose in (UsdShade.Tokens.full, UsdShade.Tokens.preview):
            mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial(purpose)
            if mat:
                mats.append(mat)
    return mats


def apply_binding_api(stage, paths):
    """MaterialBindingAPI on every prim that binds a material without it. Assets written before USD asked for the API
    still bind this way; USD honours the binding, but warns "Found material bindings on prim ... but
    MaterialBindingAPI is not applied" each time it's computed, and the Asset Converter reads the file again. Only on
    a flattened copy of ours: the user's files are never written."""
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if prim and not prim.HasAPI(UsdShade.MaterialBindingAPI) and any(
                r.GetName().startswith("material:binding") for r in prim.GetRelationships()):
            UsdShade.MaterialBindingAPI.Apply(prim)


def bake_materials(stage):
    """Two things USD allows that the Asset Converter doesn't follow, written out the way it reads them. Only ever run
    on a flattened copy of ours.

    * A shader input linked to a value on its material (the material's interface: how the MuJoCo USD Converter writes
      Isaac Lab's Franka) gets that value itself. The converter drops linked inputs, and glTF's defaults then make the
      part white and fully metallic. Links to other shaders' outputs (textures, primvar readers) stay.
    * A gprim with a material bound loses its display colour and opacity, unless the material reads them: in USD they
      are only the fallback for an unbound gprim, but the converter writes them as vertex colours, which tint the
      material's colour.
    """
    layer = stage.GetRootLayer()
    paths = _prim_paths(layer)
    apply_binding_api(stage, paths)
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdShade.Shader):
            continue
        for inp in UsdShade.Shader(prim).GetInputs():
            if not inp.HasConnectedSource():
                continue
            src = inp.GetValueProducingAttributes()
            if len(src) != 1 or UsdShade.Output.IsOutput(src[0]) or not src[0].HasValue():
                continue
            value = src[0].Get()
            inp.GetAttr().ClearConnections()
            inp.Set(value)
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Gprim):
            continue
        mats = _bound(prim)
        if not mats or any(_reads_fallback(m) for m in mats):
            continue
        spec = layer.GetPrimAtPath(path)
        for prop in [p for name in _FALLBACK for p in (name, name + ":indices")]:
            if spec is not None and prop in spec.properties:
                spec.RemoveProperty(spec.properties[prop])
    return stage


def bake_normals(stage):
    """A mesh's `primvars:normals` (which in USD win over its `normals`) become its `normals`, flattened, with their
    interpolation: the Asset Converter ignores the primvar and computes normals of its own, which on Isaac Lab's
    Franka point against a third of the faces and draw the white parts blotched grey. Only ever run on a flattened copy
    of ours."""
    layer = stage.GetRootLayer()
    for path in _prim_paths(layer):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.PointBased):
            continue
        pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals")
        if not pv or not pv.GetAttr().HasAuthoredValue():
            continue
        values, interp = pv.ComputeFlattened(), pv.GetInterpolation()
        spec = layer.GetPrimAtPath(path)
        for prop in ("primvars:normals", "primvars:normals:indices"):
            if prop in spec.properties:
                spec.RemoveProperty(spec.properties[prop])
        mesh = UsdGeom.PointBased(prim)
        mesh.CreateNormalsAttr().Set(values)
        mesh.SetNormalsInterpolation(interp)
    return stage


def new_stage():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    return stage


def spawn_path(ent_cfg):
    spawn = ent_cfg.spawn
    return (getattr(spawn, "spawn_path", None) or ent_cfg.prim_path).replace("{ENV_REGEX_NS}", ENV0)


def spawn(stage, ent_cfg, at_origin=False):
    """An Isaac Lab entity spawned the way Isaac Lab spawns it (assets/asset.py), at its initial pose or the origin."""
    from isaaclab.sim.utils.stage import use_stage

    path = spawn_path(ent_cfg)
    pos = (0.0, 0.0, 0.0) if at_origin else tuple(ent_cfg.init_state.pos)
    rot = (0.0, 0.0, 0.0, 1.0) if at_origin else tuple(ent_cfg.init_state.rot)
    with use_stage(stage):
        prim = ent_cfg.spawn.func(path, ent_cfg.spawn, translation=pos, orientation=rot)
    if not prim:
        raise RuntimeError(f"Isaac Lab couldn't spawn {path}")
    return path


def body_of(stage, path):
    """The rigid body an Isaac Lab rigid object reports the pose of: the prim, or the first body under it."""
    for p in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(p.GetPath())
    return path


def lab_scene(cfg, include_terrain=True, num_envs=1):
    """An Isaac Lab task's static scene: its static assets at their initial poses and its terrain, as the scene and
    TerrainImporter spawn them. Lights, robots and objects are left out."""
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.terrains import TerrainImporterCfg

    stage = new_stage()
    for name, ent in vars(cfg.scene).items():
        if isinstance(ent, TerrainImporterCfg):
            if include_terrain:
                _terrain(stage, ent, int(num_envs or 1), seed=getattr(cfg, "seed", None))
        elif isinstance(ent, AssetBaseCfg) and not isinstance(ent, (ArticulationCfg, RigidObjectCfg)) \
                and ent.spawn is not None and "Light" not in type(ent.spawn).__name__:
            spawn(stage, ent)
    return stage


@contextlib.contextmanager
def _seeded(seed):
    """Isaac Lab's seeding before it builds a scene (utils/seed.py configure_seed: random, NumPy, and torch on the CPU
    and every GPU), for the generated tiles that draw their heights from those states. Each state is put
    back afterwards, so the process (Isaac Sim's own, in the panel) carries on as it was. No seed: nothing is seeded."""
    if seed is None:
        yield
        return
    import random

    import torch

    cuda = torch.cuda.is_available()
    saved = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
             torch.cuda.get_rng_state_all() if cuda else None)
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)  # every GPU too
        yield
    finally:
        random.setstate(saved[0])
        np.random.set_state(saved[1])
        torch.set_rng_state(saved[2])
        if cuda:
            torch.cuda.set_rng_state_all(saved[3])


def _terrain(stage, cfg, num_envs=1, seed=None):
    """Mirrors TerrainImporter: a plane, a USD file, or the generator's mesh (only asked for when it can be placed).
    seed: the env config's, which Isaac Lab seeds with before it builds the scene. With it, the mesh is the run's
    vertex for vertex (checked against a run): Isaac Lab draws nothing from those states
    between seeding and the terrain, and boxes tiles draw on the GPU whenever there is one, whatever device is asked
    for (trimesh/mesh_terrains.py random_grid_terrain)."""
    import math

    import isaaclab.sim as sim_utils
    from isaaclab.sim.utils.stage import use_stage
    from isaaclab.terrains.utils import create_prim_from_mesh
    from isaaclab.utils import instantiate

    path = f"{cfg.prim_path}/terrain"
    with use_stage(stage):
        if cfg.terrain_type == "plane":
            color = getattr(cfg.visual_material, "diffuse_color", None) if cfg.visual_material is not None else None
            rows = int(math.ceil(num_envs / math.sqrt(num_envs)))
            cols = int(math.ceil(num_envs / rows))
            spacing = cfg.env_spacing or 0.0
            plane = sim_utils.GroundPlaneCfg(physics_material=cfg.physics_material, color=color,
                                             size=((rows - 1) * spacing + 100.0, (cols - 1) * spacing + 100.0))
            plane.func(path, plane)
        elif cfg.terrain_type == "usd":
            usd = sim_utils.UsdFileCfg(usd_path=cfg.usd_path)
            usd.func(path, usd)
        elif cfg.terrain_type == "generator":
            with _seeded(seed):
                gen = instantiate(cfg.terrain_generator, device="cpu")
            create_prim_from_mesh(path, gen.terrain_mesh, visual_material=cfg.visual_material,
                                  physics_material=cfg.physics_material)


def open_asset(usd_path, variants=()):
    """An asset USD opened as Isaac Lab opens it (retrieve_file_path fetches it with its dependencies), with the
    task's variant selections on the session layer."""
    from isaaclab.utils.assets import retrieve_file_path

    from ..usd_joints import open_stage

    stage = open_stage(retrieve_file_path(usd_path))
    prim = stage.GetDefaultPrim() or next(iter(stage.GetPseudoRoot().GetChildren()), None)
    if variants:
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for vset, sel in variants:
                prim.GetVariantSets().GetVariantSet(vset).SetVariantSelection(sel)
    return stage
