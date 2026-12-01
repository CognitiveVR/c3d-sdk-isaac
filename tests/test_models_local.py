"""The model builder with Isaac Sim (local only: `tools/test_isaac.sh`): NVIDIA's converters on the ten gate fixtures,
in one Isaac Sim run, then the rigs against what the Episode Recorder saw and the scenes against what they should hold."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

pytestmark = pytest.mark.isaac
pytest.importorskip("isaaclab")
from cognitive3d_isaac.models import gltf as G, rig as R  # noqa: E402
from cognitive3d_isaac.readers.episode_recorder import EpisodeRecorderReader  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
ER = ["franka_blocks", "gen3", "go2", "h1", "ur10"]
LAB = ["stack_physx", "anymal_physx", "lift_franka", "reach_ur10", "h1_flat"]


def er_file(folder):
    return next((FIX / "episode_recorder" / folder).glob("*.hdf5"))


@pytest.fixture(scope="module")
def built(gate):
    return gate


def nodes(model):
    return [n.get("name") for n in json.loads((model.dir / "scene.gltf").read_text()).get("nodes", [])]


def test_every_gate_model_is_built_full_with_no_task_specific_code(built):
    for name, (_, models) in built.items():
        for m in models:
            assert m.mode == "full" and not m.notes, (name, m.id, m.notes)


def test_every_gate_model_names_each_node_once_and_gives_each_mesh_a_material(built):
    """What Session Replay needs to draw a rig in one piece and nothing in pink (gltf.for_replay)."""
    for name, (_, models) in built.items():
        for m in models:
            doc = json.loads((m.dir / ("scene.gltf" if m.kind == "scene" else f"{m.name}.gltf")).read_text())
            names = [n.get("name") for n in doc.get("nodes", [])]
            assert len(set(names)) == len(names) and all(names), (name, m.name)
            assert all("material" in p for mesh in doc.get("meshes", []) for p in mesh["primitives"]), (name, m.name)
            if m.rig:
                assert {lk["link"] for lk in m.rig["links"]} <= set(names)


# the extensions Session Replay's loader registers; it refuses a model that requires any other
REPLAY_EXTENSIONS = {"KHR_draco_mesh_compression", "KHR_lights_punctual", "KHR_texture_transform",
                     "EXT_texture_transform", "EXT_texture_webp", "KHR_materials_unlit", "KHR_materials_specular",
                     "KHR_materials_ior", "KHR_materials_emissive_strength", "EXT_meshopt_compression",
                     "KHR_mesh_quantization", "KHR_texture_basisu"}


def test_every_gate_model_requires_only_extensions_session_replay_reads(built):
    for name, (_, models) in built.items():
        for m in models:
            doc = json.loads((m.dir / ("scene.gltf" if m.kind == "scene" else f"{m.name}.gltf")).read_text())
            assert set(doc.get("extensionsRequired", [])) <= REPLAY_EXTENSIONS, (name, m.name)


def test_materials_keep_their_usd_colours(built):
    """Isaac Lab's Franka (Lift) keeps its colours on its materials, linked from the shaders inside instances;
    it draws white and black, nothing metallic, untinted by its meshes' fallback grey."""
    _, models = built["lift_franka"]
    robot = next(m for m in models if m.kind == "robot")
    doc = json.loads((robot.dir / f"{robot.name}.gltf").read_text())
    pbr = {m["name"]: m.get("pbrMetallicRoughness") or {} for m in doc["materials"]}
    assert max(pbr["black"]["baseColorFactor"][:3]) < 0.1 and min(pbr["off_white"]["baseColorFactor"][:3]) > 0.7
    assert all(p.get("metallicFactor") == 0 for p in pbr.values()), pbr
    assert not any("COLOR_0" in p["attributes"] for mesh in doc["meshes"] for p in mesh["primitives"])


def test_normals_follow_the_usd_ones(built):
    """The Franka's normals (face-varying primvars in USD, all agreeing with their faces) come through: no
    triangle's normals point against it."""
    _, models = built["lift_franka"]
    robot = next(m for m in models if m.kind == "robot")
    doc, blob, _ = G.load(robot.dir / f"{robot.name}.gltf")

    def acc(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
        out = np.frombuffer(blob, dt, a["count"] * n, v.get("byteOffset", 0) + a.get("byteOffset", 0))
        return out.reshape(-1, n) if n > 1 else out

    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            pos, nrm, idx = acc(p["attributes"]["POSITION"]), acc(p["attributes"]["NORMAL"]), acc(p["indices"]).reshape(-1, 3)
            face = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
            big = np.linalg.norm(face, axis=1) > 1e-12
            against = np.einsum("ij,ij->i", face[big], nrm[idx[big]].sum(axis=1)) < 0
            assert against.mean() < 0.01, (mesh.get("name"), against.mean())


@pytest.mark.parametrize("name", LAB)
def test_isaac_lab_rigs_have_every_joint_the_data_names(name, built):
    rec, models = built[name]
    for m in models:
        if m.kind == "robot":
            assert {lk["joint"] for lk in m.rig["links"][1:]} >= set(rec.models["joint_names"][m.id])


@pytest.mark.parametrize("folder", ER)
def test_episode_recorder_rigs_put_every_link_where_the_recorder_saw_it(folder, built):
    links_where_seen(folder, built[folder][1])


def links_where_seen(folder, models):
    by_id = {m.id: m for m in models}
    h5 = h5py.File(er_file(folder))
    r = EpisodeRecorderReader(er_file(folder), h5)
    for key in r.keys:
        ep = r.read(key)
        n = len(ep.t_us)
        cache = {}
        for a, obj in zip(r.robots, [o for o in ep.objects if o.kind == "robot"]):
            m = by_id[obj.id]
            doc = json.loads((m.dir / f"{m.name}.gltf").read_text())
            values = {j.name: obj.q[:, i] for i, j in enumerate(obj.joints)}
            for s in range(0, n, max(1, n // 12)):
                drawn = R.fk(doc, m.rig, values, s)
                root = G.B4 @ G.rigid(obj.root[s, :3], obj.root[s, 3:]) @ G.B4.T
                for b in a.bodies:
                    frame = f"{Path(b).name}__frame"
                    if frame not in drawn or r.pose.get(b, (None, None))[1] is None:
                        continue
                    p, _ = r._world(h5["episodes"][key], n, cache, b)
                    assert np.abs((root @ drawn[frame])[:3, 3] - G.B @ p[s]).max() < 5e-5, (b, key, s)
    h5.close()


def test_a_snapshot_exported_mid_run_draws_the_arm_where_it_was_in_its_colours(tmp_path):
    """A Franka Pick Place recording: the snapshot was exported after a run, with the arm away from 0;
    the cube is coloured by displayColor alone; each Franka link's visual mesh is in the USD twice; Episode Recorder
    recorded the ground plane's Xform, its mesh and its collision plane; the stage has a DomeLight."""
    from cognitive3d_isaac.models.build import build
    from cognitive3d_isaac.readers import open_recording

    steps = []
    with open_recording(er_file("franka_pick_place")) as rec:
        models = build(rec, "full", cache=tmp_path / "models", log=print, progress=lambda *a: steps.append(a))
    n = len(models)  # each model prepared, converted by Isaac Sim and finished, counted as it goes
    assert ("preparing", n, n) in steps and ("converting", n, n) in steps and steps[-1] == ("finishing", n, n)
    links_where_seen("franka_pick_place", models)
    docs = {m.id: json.loads((m.dir / (f"{m.name}.gltf" if m.kind != "scene" else "scene.gltf")).read_text())
            for m in models}

    def drawn_materials(doc):
        mats = doc.get("materials", [])
        return [mats[p["material"]] for n in doc["nodes"] if "mesh" in n for p in doc["meshes"][n["mesh"]]["primitives"]]

    robot = next(m for m in models if m.kind == "robot")
    names = {mt["name"] for mt in drawn_materials(docs[robot.id])}
    assert "c3d_default" not in names and {"PlasticWhite", "PlasticGray"} <= names
    [cube] = drawn_materials(docs["/World/Cube"])
    assert cube["pbrMetallicRoughness"]["baseColorFactor"] == [0.0, 0.0, 1.0, 1.0]
    # the ground never moves: part of the scene, drawn in its material's colour without the grid texture
    assert {m.id: m.drawn for m in models if m.kind == "object"} == {"/World/Cube": True}
    scene = docs["scene"]
    [floor] = [mt for mt in drawn_materials(scene) if mt["name"].startswith("visualMaterial")]
    assert "baseColorTexture" not in floor.get("pbrMetallicRoughness", {})
    assert "KHR_lights_punctual" not in scene.get("extensionsUsed", []) + scene.get("extensionsRequired", [])


def test_materials_the_converter_writes_white_are_baked_by_nvidias_distiller(tmp_path):
    """The Asset Converter writes white every MDL material but OmniPBR, OmniGlass and glTF's; Isaac's
    warehouses bind Unreal-made ones, one copy per mesh. Each kind here (tests/fixtures/materials) is baked once by
    NVIDIA's MDL distiller, into maps of its own (the distiller names every one mtl-<input>.jpg, and the converter
    copies textures into one folder by name). A material with a UsdPreviewSurface of its own, and an OmniPBR, are
    the converter's; the TGA texture it copies over is made a PNG of at most 1,024 px."""
    import shutil

    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    from cognitive3d_isaac.models.build import _convert

    for f in (FIX / "materials").glob("*.mdl"):
        shutil.copy(f, tmp_path / f.name)
    for name, rgb in (("T_Red", (200, 30, 30)), ("T_Blue", (30, 30, 200)), ("T_Big", (30, 200, 30))):
        Image.new("RGB", (2048, 1024), rgb).save(tmp_path / f"{name}.tga")
    st = Usd.Stage.CreateNew(str(tmp_path / "flat.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)

    def material(name, mdl=None, sub=None, **inputs):
        mat = UsdShade.Material.Define(st, f"/World/Looks/{name}")
        sh = UsdShade.Shader.Define(st, f"/World/Looks/{name}/Shader")
        sh.SetSourceAsset(Sdf.AssetPath(mdl), "mdl")
        sh.SetSourceAssetSubIdentifier(sub, "mdl")
        for k, (kind, v) in inputs.items():
            sh.CreateInput(k, kind).Set(v)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
        return mat

    def quad(name, mat, x):
        q = UsdGeom.Mesh.Define(st, f"/World/{name}")
        q.CreatePointsAttr([Gf.Vec3f(x, 0, 0), Gf.Vec3f(x + 1, 0, 0), Gf.Vec3f(x + 1, 1, 0), Gf.Vec3f(x, 1, 0)])
        q.CreateFaceVertexCountsAttr([4])
        q.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdGeom.PrimvarsAPI(q).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
            Vt.Vec2fArray([(0, 0), (1, 0), (1, 1), (0, 1)]))
        UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(mat)

    asset = Sdf.ValueTypeNames.Asset
    both = material("Both", "./Plain.mdl", "Plain")
    preview = UsdShade.Shader.Define(st, "/World/Looks/Both/Preview")
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 0))
    both.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
    for i, (name, mat) in enumerate([
            ("Orange", material("Orange", "./Orange.mdl", "Orange")),
            ("Lamp", material("Glow", "./Glow.mdl", "Glow")),
            ("RedA", material("RedA", "./Textured.mdl", "Textured")),  # two copies of one material: one bake
            ("RedB", material("RedB", "./Textured.mdl", "Textured")),
            ("Blue", material("Blue", "./Textured.mdl", "Textured", image=(asset, Sdf.AssetPath("./T_Blue.tga")))),
            ("Both", both),
            ("Pbr", material("Pbr", "OmniPBR.mdl", "OmniPBR", diffuse_texture=(asset, Sdf.AssetPath("./T_Big.tga"))))]):
        quad(name, mat, 2 * i)
    st.Save()
    out = tmp_path / "out" / "model.gltf"
    [res] = _convert([{"usd": str(tmp_path / "flat.usda"), "gltf": str(out), "urdf": None, "root": None}],
                     tmp_path / "cache", None, print)
    assert res["ok"] and res["baked"] == 4 and not res["notes"], res
    doc, blob, images = G.load(out)
    G.for_replay(doc, blob=blob)
    assert set(doc.get("extensionsRequired", [])) <= REPLAY_EXTENSIONS, doc.get("extensionsUsed")
    drawn = {n["name"]: doc["materials"][doc["meshes"][n["mesh"]]["primitives"][0]["material"]]
             for n in doc["nodes"] if "mesh" in n}
    pbr = {name: m.get("pbrMetallicRoughness", {}) for name, m in drawn.items()}

    def texture(name):
        uri = doc["images"][doc["textures"][pbr[name]["baseColorTexture"]["index"]]["source"]]["uri"]
        with Image.open(images[uri]) as img:
            return uri, img.format, img.size, img.convert("RGB").getpixel((img.width // 2, img.height // 2))

    assert pbr["Lamp"]["baseColorFactor"][:3] == pytest.approx([2 / 3, 1.0, 1.0], abs=0.02)  # its glow (G.for_replay)
    assert drawn["RedA"] is drawn["RedB"]
    orange, red, blue = texture("Orange"), texture("RedA"), texture("Blue")  # OmniPBR's colour is a texture lookup
    assert len({orange[0], red[0], blue[0]}) == 3 and orange[1:3] == red[1:3] == blue[1:3] == ("JPEG", (1024, 1024))
    assert orange[3] == pytest.approx((255, 188, 0), abs=8)  # linear 0.5, as sRGB
    assert red[3] == pytest.approx((200, 30, 30), abs=8) and blue[3] == pytest.approx((30, 30, 200), abs=8)
    assert pbr["Both"]["baseColorFactor"][:3] == [1.0, 1.0, 0.0]
    assert texture("Pbr")[1:] == ("PNG", (1024, 512), (30, 200, 30))


def test_scenes_hold_the_static_assets_and_none_of_what_moves(built):
    stack = nodes(built["stack_physx"][1][0])
    assert "Table" in stack and "GroundPlane" in stack and not {"Robot", "Cube_1", "Cube_2", "Cube_3"} & set(stack)
    assert "Table" in nodes(built["reach_ur10"][1][0])  # a CuboidCfg: a USD Cube, which the converter skips unmeshed
    assert "terrain" in nodes(built["h1_flat"][1][0])
    for folder in ER:
        rec, models = built[folder]
        names = set(nodes(models[0]))
        assert "Ground" in names
        assert not {Path(r["prim"]).name for r in rec.models["robots"]} & names


def test_terrain_left_out_leaves_an_empty_scene_and_says_why(built):
    rec, models = built["anymal_physx"]
    assert nodes(models[0]) == ["scene__frame", "scene"]
    assert any("terrain left out" in n and "no seed" in n and "curriculum" in n for n in rec.notes)


def test_a_seeded_grid_terrain_is_rebuilt():
    from pxr import Usd, UsdGeom

    from cognitive3d_isaac.models.stages import lab_scene
    from cognitive3d_isaac.readers.isaac_lab_task import config

    cfg = config("Isaac-Velocity-Rough-AnymalD").copy()
    cfg.scene.terrain.terrain_generator.seed = 7
    cfg.scene.terrain.terrain_generator.num_rows, cfg.scene.terrain.terrain_generator.num_cols = 2, 2
    cfg.scene.terrain.use_terrain_origins = False
    stage = lab_scene(cfg)
    meshes = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/ground")) if p.IsA(UsdGeom.Mesh)]
    assert meshes and len(UsdGeom.Mesh(meshes[0]).GetPointsAttr().Get()) > 1000


# -- generated terrain, rebuilt as Isaac Lab builds it

_MESH_HASH = """
import hashlib
import numpy as np
def mesh_hash(points, faces):
    data = np.asarray(points, np.float32).tobytes() + np.asarray(faces, np.int32).reshape(-1).tobytes()
    return hashlib.sha256(data).hexdigest()
"""
ISAAC_LAB_BUILD = _MESH_HASH + """
import sys
import torch
import c3d_test_tasks
from cognitive3d_isaac.readers.isaac_lab_task import config
from isaaclab.utils import instantiate
from isaaclab.utils.seed import configure_seed
cfg = config(sys.argv[1], ("c3d_test_tasks",))
configure_seed(cfg.seed)  # as ManagerBasedEnv does, then the scene's TerrainImporter on the sim's device
device = "cuda:0" if torch.cuda.is_available() else "cpu"
m = instantiate(cfg.scene.terrain.terrain_generator, device=device).terrain_mesh
print(mesh_hash(m.vertices, m.faces))
"""
PLUGIN_BUILD = _MESH_HASH + """
import json, sys
import torch
from pxr import Usd, UsdGeom
import c3d_test_tasks
from cognitive3d_isaac.models.stages import lab_scene
from cognitive3d_isaac.readers.isaac_lab_task import config
cfg = config(sys.argv[1], ("c3d_test_tasks",))
gen = cfg.scene.terrain.terrain_generator
names, p = list(gen.sub_terrains), np.array([s.proportion for s in gen.sub_terrains.values()], float)
rng = np.random.default_rng(gen.seed)  # the tiles the generator picks: TerrainGenerator._generate_random_terrains
kinds = sorted({names[[rng.choice(len(p), p=p / p.sum()), rng.uniform()][0]]
                for _ in range(gen.num_rows * gen.num_cols)})
np.random.seed(3)
torch.manual_seed(3)
before = (np.random.get_state()[1].copy(), torch.get_rng_state().clone())
stage = lab_scene(cfg)
kept = bool((np.random.get_state()[1] == before[0]).all() and torch.equal(torch.get_rng_state(), before[1]))
root = stage.GetPrimAtPath(cfg.scene.terrain.prim_path + "/terrain")
mesh = UsdGeom.Mesh(next(q for q in Usd.PrimRange(root) if q.IsA(UsdGeom.Mesh)))
print(json.dumps({"hash": mesh_hash(mesh.GetPointsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()),
                  "kinds": kinds, "states_kept": kept}))
"""


def _run(code, *args):
    import os
    import subprocess
    import sys

    tests = Path(__file__).parent
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tests), os.environ.get("PYTHONPATH", "")])}
    p = subprocess.run([sys.executable, "-c", code, *args], env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout.strip().splitlines()[-1]


def test_generated_terrain_is_rebuilt_vertex_for_vertex_as_isaac_lab_builds_it():
    """Each in a fresh process, as an upload is: Isaac Lab's own build (configure_seed with the env's seed, then the
    generator, as ManagerBasedEnv and TerrainImporter do; the same as an actual run's stage on 2026-11-16) and the
    plugin's scene. The tiles include random_rough and boxes, whose heights come from the seeded states; the plugin
    puts those states back."""
    from c3d_test_tasks import ROUGH

    theirs = _run(ISAAC_LAB_BUILD, ROUGH)
    ours = json.loads(_run(PLUGIN_BUILD, ROUGH))
    assert {"random_rough", "boxes"} <= set(ours["kinds"]), ours["kinds"]
    assert ours["hash"] == theirs and ours["states_kept"]
    assert json.loads(_run(PLUGIN_BUILD, ROUGH))["hash"] == theirs  # and again
