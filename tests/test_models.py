"""The model builder without Isaac Sim (CI): the rig step on saved converter outputs, boxes from USD, shapes as
meshes, the viewer turn, names, the terrain rule, the fallback when Isaac Sim can't run, and uploads against a local
stand-in for C3D. test_models_local.py runs NVIDIA's converters on the gate fixtures."""
import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import h5py
import numpy as np
import pytest

from cognitive3d_isaac.models import boxes, gltf as G, rig as R
from cognitive3d_isaac.models.build import build, build_all
from cognitive3d_isaac.models.upload import C3D, Record, scene_key, upload
from cognitive3d_isaac.readers import open_recording
from cognitive3d_isaac.readers.episode_recorder import EpisodeRecorderReader
from cognitive3d_isaac.readers.isaac_lab_task import Entity, terrain_left_out
from conftest import er_folder, need

FIX = Path(__file__).parent / "fixtures"
ROBOTS = ["franka", "anymal_d", "sektion_cabinet"]
ER = ["franka_blocks", "gen3", "go2", "h1", "ur10"]


def converted(robot):
    d = need(FIX / "models" / robot)
    return json.loads((d / "converter.gltf").read_text()), (d / "exporter.urdf").read_text()


def er_file(folder):
    return next(er_folder(folder).glob("*.hdf5"))


def urdf_fk(joints, root, values, s):
    out, stack = {root: np.eye(4)}, [root]
    while stack:
        link = stack.pop()
        for j in joints:
            if j["parent"] == link and j["child"] not in out:
                q = values[j["name"]][s] if j["name"] in values else 0.0
                kind = "prismatic" if j["type"] == "prismatic" else "revolute"
                out[j["child"]] = out[link] @ j["origin"] @ R.motion(kind, j["axis"], q)[0]
                stack.append(j["child"])
    return out


# -- the rig step


@pytest.mark.parametrize("robot", ROBOTS)
def test_rig_step_gives_the_saved_rig(robot):
    doc, urdf = converted(robot)
    new, _ = R.robot(doc, urdf, "x")
    saved = json.loads(need(FIX / "models" / robot / "rigged.gltf").read_text())
    assert [n.get("name") for n in new["nodes"]] == [n.get("name") for n in saved["nodes"]]
    assert max(float(np.abs(G.trs(a) - G.trs(b)).max()) for a, b in zip(new["nodes"], saved["nodes"])) < 1e-12


@pytest.mark.parametrize("robot", ROBOTS)
def test_each_node_has_its_own_name_and_each_mesh_a_material(robot):
    """Session Replay binds a rig's meshes to nodes by name: the converter's `visuals`, one per link, would all take
    the last link's pose. And it draws a primitive with no material in pink."""
    doc, urdf = converted(robot)
    new, rig = R.robot(doc, urdf, "x")
    links = [lk["link"] for lk in rig["links"]]
    before = [n.get("name") for n in new["nodes"]]
    assert len(set(before)) < len(before)  # the converter's names repeat
    G.for_replay(new, keep=links)
    names = [n.get("name") for n in new["nodes"]]
    assert len(set(names)) == len(names) and all(names)
    assert [n for n, m in zip(before, names) if n in links] == [m for n, m in zip(before, names) if n in links]
    assert all(f"{lk}__frame" in names for lk in links)
    parent = {c: i for i, n in enumerate(new["nodes"]) for c in n.get("children", [])}
    for i, (old, name) in enumerate(zip(before, names)):
        if old != name and i in parent:  # renamed after the link it hangs under
            j = i
            while nodes_name(new, j) not in links:
                j = parent[j]
            assert name.startswith(f"{nodes_name(new, j)}__")
    assert all("material" in p for m in new["meshes"] for p in m["primitives"])


def nodes_name(doc, i):
    return doc["nodes"][i].get("name")


def test_a_mesh_without_a_material_gets_a_grey_one():
    doc = {
        "nodes": [{"name": "Ground", "mesh": 0}, {"mesh": 0}, {"name": "Ground"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}
    G.for_replay(doc)
    assert doc["materials"][-1]["name"] == "c3d_default" and doc["meshes"][0]["primitives"][0]["material"] == 0
    assert len({n["name"] for n in doc["nodes"]}) == 3


def test_volume_without_transmission_is_dropped_so_session_replay_loads_the_model():
    """The Asset Converter requires KHR_materials_volume on every material with an opacity, and Session
    Replay's loader refuses it; without transmission it does nothing, so it goes. With transmission it stays."""
    volume = {"KHR_materials_volume": {"thicknessFactor": 1.0}}
    doc = {"extensionsUsed": ["KHR_materials_volume", "KHR_materials_specular"],
           "extensionsRequired": ["KHR_materials_volume"],
           "materials": [{"name": "black", "extensions": dict(volume)},
                         {"name": "shiny", "extensions": {**volume, "KHR_materials_specular": {}}}]}
    G.for_replay(doc)
    assert "extensions" not in doc["materials"][0] and doc["materials"][1]["extensions"] == {"KHR_materials_specular": {}}
    assert doc["extensionsUsed"] == ["KHR_materials_specular"] and "extensionsRequired" not in doc
    glass = {"extensionsUsed": ["KHR_materials_volume", "KHR_materials_transmission"],
             "materials": [{"extensions": {**volume, "KHR_materials_transmission": {"transmissionFactor": 1.0}}}]}
    G.for_replay(glass)
    assert "KHR_materials_volume" in glass["materials"][0]["extensions"] and "KHR_materials_volume" in glass["extensionsUsed"]


def test_no_material_extension_is_required_so_session_replay_loads_the_model():
    """The Asset Converter lists every extension it writes as required, and Session Replay's loader refuses a model
    that requires one it doesn't read: KHR_materials_clearcoat, on the materials NVIDIA's distiller bakes.
    Material extensions stay, as used; any other required one stays required."""
    used = ["KHR_materials_specular", "KHR_materials_ior", "KHR_materials_clearcoat", "KHR_draco_mesh_compression"]
    coat = {"KHR_materials_clearcoat": {"clearcoatFactor": 0.5}, "KHR_materials_ior": {"ior": 1.5}}
    doc = {"extensionsUsed": list(used), "extensionsRequired": list(used),
           "materials": [{"name": "steel", "extensions": dict(coat)}]}
    G.for_replay(doc)
    assert doc["extensionsRequired"] == ["KHR_draco_mesh_compression"] and doc["extensionsUsed"] == used
    assert doc["materials"][0]["extensions"] == coat
    only = {"extensionsUsed": ["KHR_materials_clearcoat"], "extensionsRequired": ["KHR_materials_clearcoat"],
            "materials": [{"extensions": {"KHR_materials_clearcoat": {}}}]}
    G.for_replay(only)
    assert "extensionsRequired" not in only and only["extensionsUsed"] == ["KHR_materials_clearcoat"]


def tiny(colours=None, material=None, uv=False, extra=None):
    """A glTF with one triangle, its vertex colours (3 RGBA rows, normalized uint16) if given. -> (doc, blob)"""
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    idx = np.array([0, 1, 2], np.uint16)
    parts, views, acc = [pos.tobytes(), idx.tobytes()], [], []
    attrs = {"POSITION": 0}
    acc.append({"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"})
    acc.append({"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"})
    if colours is not None:
        parts.append((np.asarray(colours) * 65535).round().astype(np.uint16).tobytes())
        acc.append({"bufferView": 2, "componentType": 5123, "normalized": True, "count": 3, "type": "VEC4"})
        attrs["COLOR_0"] = 2
    if uv:
        parts.append(np.zeros((3, 2), np.float32).tobytes())
        acc.append({"bufferView": len(parts) - 1, "componentType": 5126, "count": 3, "type": "VEC2"})
        attrs["TEXCOORD_0"] = len(acc) - 1
    off = 0
    for b in parts:
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b)})
        off += len(b) + (-len(b)) % 4
    blob = b"".join(b + b"\0" * ((-len(b)) % 4) for b in parts)
    prim = {"attributes": attrs, "indices": 1}
    if material is not None:
        prim["material"] = material
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": acc,
           "meshes": [{"primitives": [prim]}], "nodes": [{"name": "a", "mesh": 0}], "scenes": [{"nodes": [0]}],
           "scene": 0, **(extra or {})}
    return doc, blob


def test_a_display_colour_becomes_the_material_colour():
    """Isaac's Cube with primvars:displayColor blue and no material: the converter writes COLOR_0 (alpha 0), which
    Session Replay doesn't draw on models, so the cube drew in the grey fallback."""
    doc, blob = tiny(colours=[[0, 0, 1, 0]] * 3)
    G.for_replay(doc, blob=blob)
    [prim] = doc["meshes"][0]["primitives"]
    assert "COLOR_0" not in prim["attributes"]
    assert doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorFactor"] == [0.0, 0.0, 1.0, 1.0]
    doc, blob = tiny(colours=[[0, 0, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1]])  # many colours: grey, the colours kept
    G.for_replay(doc, blob=blob)
    [prim] = doc["meshes"][0]["primitives"]
    assert "COLOR_0" in prim["attributes"] and doc["materials"][prim["material"]]["name"] == "c3d_default"


def test_a_mesh_the_usd_holds_twice_is_drawn_once():
    """Isaac's Franka: each link's visual Mesh has a child Mesh with the same faces in material subsets; the bare copy
    drew grey over the colours. A child holding other faces doesn't make its parent a copy."""
    doc, _ = tiny()
    doc["materials"] = [{"name": "PlasticWhite"}]
    doc["meshes"].append({"primitives": [dict(doc["meshes"][0]["primitives"][0], material=0)]})
    doc["nodes"] = [{"name": "link", "mesh": 0, "children": [1]}, {"name": "link_subsets", "mesh": 1}]
    G.for_replay(doc)
    assert "mesh" not in doc["nodes"][0] and doc["nodes"][1]["mesh"] == 1
    doc, _ = tiny()
    doc["accessors"].append({"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"})
    doc["meshes"].append({"primitives": [{"attributes": {"POSITION": 0}, "indices": 2}]})
    doc["nodes"] = [{"name": "link", "mesh": 0, "children": [1]}, {"name": "part", "mesh": 1}]
    G.for_replay(doc)
    assert doc["nodes"][0]["mesh"] == 0


def test_a_texture_without_texture_coordinates_is_left_off():
    """Isaac's ground grid is placed by its shader (OmniPBR project_uvw), so its mesh has no texture coordinates:
    glTF requires them, and Session Replay drew one texel. The primitive keeps its material's colour."""
    mat = {"name": "grid", "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.3, 0.4, 1.0],
                                                    "baseColorTexture": {"index": 0}}}
    extra = {"materials": [mat], "textures": [{"source": 0}], "images": [{"uri": "grid.png"}]}
    doc, _ = tiny(material=0, extra=json.loads(json.dumps(extra)))
    G.for_replay(doc)
    used = doc["materials"][doc["meshes"][0]["primitives"][0]["material"]]
    assert used["pbrMetallicRoughness"] == {"baseColorFactor": [0.2, 0.3, 0.4, 1.0]}
    doc, _ = tiny(material=0, uv=True, extra=json.loads(json.dumps(extra)))
    G.for_replay(doc)
    assert doc["meshes"][0]["primitives"][0]["material"] == 0 and len(doc["materials"]) == 1


def test_a_black_material_that_glows_is_drawn_in_its_glow_colour():
    """NVIDIA's MDL distiller bakes Isaac's warehouse lamps (M_Glow) black with a glow; Session Replay draws only the
    base colour, so they were black. Black without a glow, and a textured material, stay as they are."""
    mats = [{"name": "M_Glow", "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 0.0, 1.0]},
             "emissiveFactor": [2.32, 2.94, 2.94]},
            {"name": "Rubber", "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 0.0, 1.0]}},
            {"name": "Screen", "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 0.0, 1.0]},
             "emissiveFactor": [0.5, 0.5, 0.5], "emissiveTexture": {"index": 0}},
            {"name": "Sign", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "emissiveFactor": [1, 1, 1]}]
    doc, _ = tiny(material=0, uv=True, extra={"materials": json.loads(json.dumps(mats)), "textures": [{"source": 0}],
                                              "images": [{"uri": "screen.png"}]})
    G.for_replay(doc)
    glow, rubber, screen, sign = doc["materials"]
    assert glow["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([2.32 / 2.94, 1.0, 1.0, 1.0])
    assert glow["emissiveFactor"] == [2.32, 2.94, 2.94]
    assert rubber == mats[1] and sign == mats[3]
    assert screen["pbrMetallicRoughness"] == {"baseColorFactor": [0.5, 0.5, 0.5, 1.0], "baseColorTexture": {"index": 0}}


def test_lights_are_left_out():
    """The converter writes Isaac's DomeLight as a required KHR_lights_punctual spot light; Session Replay doesn't read
    lights."""
    doc, _ = tiny(extra={"extensions": {"KHR_lights_punctual": {"lights": [{"type": "spot"}]}},
                         "extensionsUsed": ["KHR_lights_punctual"], "extensionsRequired": ["KHR_lights_punctual"]})
    doc["nodes"].append({"name": "DomeLight", "extensions": {"KHR_lights_punctual": {"light": 0}}})
    G.for_replay(doc)
    assert "extensions" not in doc and "extensionsUsed" not in doc and "extensionsRequired" not in doc
    assert "extensions" not in doc["nodes"][1]


def test_a_mesh_node_named_after_its_link_gives_the_name_up_to_the_link():
    """Go2's converter output names base's mesh node `base`, as the link is named."""
    doc = {"nodes": [{"name": "base", "children": [1, 2]}, {"name": "base__frame", "children": [3]},
                     {"name": "hip"}, {"name": "visuals", "children": [4]}, {"name": "base", "mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {}}]}]}
    G.for_replay(doc, keep=["base", "hip"])
    assert [n["name"] for n in doc["nodes"]] == ["base", "base__frame", "hip", "visuals", "base__base"]


@pytest.mark.parametrize("robot", ROBOTS)
def test_rig_follows_the_urdf_at_any_joint_values(robot):
    doc, urdf = converted(robot)
    new, rig = R.robot(doc, urdf, "x")
    _, joints = R.read_urdf(urdf)
    rng = np.random.default_rng(0)
    values = {lk["joint"]: rng.uniform(-0.8, 0.8, 4) * (0.1 if lk["type"] == "prismatic" else 1) for lk in rig["links"][1:]}
    for s in range(4):
        drawn = R.fk(new, rig, values, s)
        for link, w in urdf_fk(joints, rig["root"], values, s).items():
            if link in drawn:
                assert np.abs(drawn[link] - G.B4 @ w @ G.B4.T).max() < 1e-9, link


@pytest.mark.parametrize("robot", ROBOTS)
def test_every_mesh_keeps_its_place_at_rest(robot):
    doc, urdf = converted(robot)
    new, rig = R.robot(doc, urdf, "x")
    world = G.worlds(doc)
    root = next(i for i, n in enumerate(doc["nodes"]) if n.get("name") == rig["root"])
    rel = {i: np.linalg.inv(world[root]) @ world[i] for i in world}  # the World turn cancels out relative to the root
    placed = {}
    for i, w in G.worlds(new).items():
        if "mesh" in new["nodes"][i]:
            placed.setdefault(new["nodes"][i]["mesh"], []).append(w)
    want = [(n["mesh"], rel[i]) for i, n in enumerate(doc["nodes"]) if "mesh" in n]
    assert want
    for mesh, w in want:
        assert min(np.abs(p - G.B4 @ w).max() for p in placed[mesh]) < 1e-9


def _rpy(m):
    return float(np.arctan2(m[2, 1], m[2, 2])), float(-np.arcsin(np.clip(m[2, 0], -1, 1))), float(np.arctan2(m[1, 0], m[0, 0]))


def exported_at(doc, urdf, held):
    """What NVIDIA's tools write for the same robot with its stage held at these joint values: the URDF
    exporter bakes each moving joint's value into its origin, and the converter's prims are where the stage holds
    them."""
    import xml.etree.ElementTree as ET

    links, joints = R.read_urdf(urdf)
    by_name = {j["name"]: j for j in joints}
    tree = ET.fromstring(urdf)
    for el in tree.iter("joint"):
        j = by_name.get(el.get("name"))
        if j is None or j["name"] not in held:
            continue
        kind = "prismatic" if j["type"] == "prismatic" else "revolute"
        m = j["origin"] @ R.motion(kind, j["axis"], held[j["name"]])[0]
        o = el.find("origin")
        if o is None:
            o = ET.SubElement(el, "origin")
        o.set("xyz", " ".join(repr(float(v)) for v in m[:3, 3]))
        o.set("rpy", " ".join(repr(v) for v in _rpy(m[:3, :3])))
    _, rig = R.robot(doc, urdf, "x")
    root = rig["root"]
    zero = {k: np.zeros(1) for k in held}
    u0 = urdf_fk(joints, root, zero, 0)
    uh = urdf_fk(joints, root, {k: np.array([v]) for k, v in held.items()}, 0)
    doc = json.loads(json.dumps(doc))
    nodes, world = doc["nodes"], G.worlds(doc)
    node_of = {}
    for i, n in enumerate(nodes):
        if n.get("name") in links and n["name"] not in node_of:
            node_of[n["name"]] = i
    w_root = world[node_of[root]]
    want = {i: w_root @ uh[lk] @ np.linalg.inv(u0[lk]) @ np.linalg.inv(w_root) @ world[i]
            for lk, i in node_of.items() if lk in uh}
    new = {}

    def walk(i, m):
        if i in want:
            local = np.linalg.inv(m) @ want[i]
            for k in ("translation", "rotation", "scale"):
                nodes[i].pop(k, None)
            nodes[i]["matrix"] = [float(v) for v in local.T.flatten()]
        new[i] = m @ G.trs(nodes[i])
        for c in nodes[i].get("children", []):
            walk(c, new[i])
    for r in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return doc, ET.tostring(tree, encoding="unicode")


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_robot_exported_with_its_joints_away_from_0_draws_as_one_exported_at_0(robot):
    """Isaac Sim's Franka Pick Place snapshot, exported after a run, held joint 2 at -32.6 deg and joint 4 at -161
    deg: the replay added the recorded values on top and the hand drew 0.93 m off."""
    doc, urdf = converted(robot)
    at0, rig0 = R.robot(doc, urdf, "x")
    rng = np.random.default_rng(1)
    held = {lk["joint"]: float(rng.uniform(-0.6, 0.6)) * (0.05 if lk["type"] == "prismatic" else 1)
            for lk in rig0["links"][1:]}
    doc_h, urdf_h = exported_at(doc, urdf, held)
    fixed, rig_h = R.robot(doc_h, urdf_h, "x", held=held)
    unfixed, rig_u = R.robot(doc_h, urdf_h, "x")
    values = {lk["joint"]: rng.uniform(-0.8, 0.8, 3) * (0.05 if lk["type"] == "prismatic" else 1)
              for lk in rig0["links"][1:]}
    worst = 0.0
    for s in range(3):
        want, got, bad = R.fk(at0, rig0, values, s), R.fk(fixed, rig_h, values, s), R.fk(unfixed, rig_u, values, s)
        named = [k for k in want if isinstance(k, str) and (k in got)]
        assert named
        for k in named:
            assert np.abs(got[k] - want[k]).max() < 1e-9, k
        worst = max(worst, max(float(np.abs(bad[k][:3, 3] - want[k][:3, 3]).max()) for k in named))
    assert worst > 0.01  # without the held values, the meshes land elsewhere


def test_a_joint_the_pose_data_has_but_the_urdf_lacks_fails_the_rig():
    doc, urdf = converted("franka")
    with pytest.raises(R.RigError, match="no moving joint not_a_joint"):
        R.robot(doc, urdf, "x", joints=["panda_joint1", "not_a_joint"])


# -- boxes


@pytest.mark.parametrize("folder", ER)
def test_box_rigs_put_links_where_the_recorder_saw_them(folder):
    h5 = h5py.File(er_file(folder))
    r = EpisodeRecorderReader(er_file(folder), h5)
    key = r.keys[0]
    ep = r.read(key)
    n = len(ep.t_us)
    for a, obj in zip(r.robots, [o for o in ep.objects if o.kind == "robot"]):
        doc, _, rig = boxes.robot(r.sj, a, "x", r.joint_names[a.root_prim])
        assert {lk["joint"] for lk in rig["links"][1:]} == {j.name for j in obj.joints}
        values = {j.name: obj.q[:, i] for i, j in enumerate(obj.joints)}
        names = boxes._names(a.bodies)
        cache = {}
        for s in (0, n // 2, n - 1):
            drawn = R.fk(doc, rig, values, s)
            root = G.B4 @ G.rigid(obj.root[s, :3], obj.root[s, 3:]) @ G.B4.T
            for b in a.bodies:
                if r.pose.get(b, (None, None))[1] is None:
                    continue
                p, _ = r._world(h5["episodes"][key], n, cache, b)
                assert np.abs((root @ drawn[names[b]])[:3, 3] - G.B @ p[s]).max() < 5e-4, (b, s)
    h5.close()


def test_shapes_become_meshes_of_the_same_size():
    from pxr import Usd, UsdGeom

    from cognitive3d_isaac.models.stages import meshify

    stage = Usd.Stage.CreateInMemory()
    shapes = {"Cube": {"size": 0.5}, "Sphere": {"radius": 0.3}, "Cylinder": {"radius": 0.2, "height": 1.0, "axis": "X"},
              "Cone": {"radius": 0.2, "height": 1.0}, "Capsule": {"radius": 0.1, "height": 0.5, "axis": "Y"}}
    for t, attrs in shapes.items():
        prim = stage.DefinePrim(f"/{t}", t)
        for k, v in attrs.items():
            prim.GetAttribute(k).Set(v)
    extents = {t: np.array(UsdGeom.Boundable(stage.GetPrimAtPath(f"/{t}")).ComputeExtent(0)) for t in shapes}
    meshify(stage)
    for t in shapes:
        m = UsdGeom.Mesh(stage.GetPrimAtPath(f"/{t}"))
        assert stage.GetPrimAtPath(f"/{t}").GetTypeName() == "Mesh"
        pts = np.array(m.GetPointsAttr().Get())
        assert np.allclose([pts.min(0), pts.max(0)], extents[t], atol=1e-6), t
        counts, idx, k = m.GetFaceVertexCountsAttr().Get(), np.array(m.GetFaceVertexIndicesAttr().Get()), 0
        for c in counts:  # every face looks outward
            f = pts[idx[k:k + c]]
            k += c
            normal = np.cross(f[1] - f[0], f[2] - f[0])
            if np.linalg.norm(normal) < 1e-12:
                normal = np.cross(f[2] - f[1], f[-1] - f[1])
            assert np.dot(normal, f.mean(0)) >= -1e-12, t


def _material_stage():
    """Materials as Isaac Lab's Franka has them (values on the material, linked from the shader, inside an instance),
    a texture link, a material that reads the display colour, and meshes with and without a binding."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateInMemory()

    def surface(path):
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
        sh.CreateIdAttr("UsdPreviewSurface")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat, sh

    def mesh(path, material=None):
        m = UsdGeom.Mesh.Define(stage, path)
        m.CreateDisplayColorPrimvar().Set([Gf.Vec3f(0.5, 0.5, 0.5)])
        m.CreateDisplayOpacityPrimvar().Set([1.0])
        if material is not None:
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
        return m

    # the Franka's way: an instanced material (its shader links to the instance's own inputs) inside an instanced link
    stage.CreateClassPrim("/Materials")
    mat, sh = surface("/Materials/black")
    for name, typ, value in (("diffuseColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.05, 0.05, 0.05)),
                             ("metallic", Sdf.ValueTypeNames.Float, 0.0), ("roughness", Sdf.ValueTypeNames.Float, 0.75)):
        mat.CreateInput(name, typ).Set(value)
        sh.CreateInput(name, typ).ConnectToSource(mat.GetInput(name))
    stage.CreateClassPrim("/Link")
    looks = stage.DefinePrim("/Link/Looks/black")
    looks.GetReferences().AddInternalReference("/Materials/black")
    looks.SetInstanceable(True)
    mesh("/Link/link", UsdShade.Material(looks))
    UsdGeom.Xform.Define(stage, "/World")
    for k in (1, 2):
        inst = stage.DefinePrim(f"/World/link{k}")
        inst.GetReferences().AddInternalReference("/Link")
        inst.SetInstanceable(True)

    tex_mat, tex_sh = surface("/World/Looks/textured")
    tex = UsdShade.Shader.Define(stage, "/World/Looks/textured/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("albedo.png")
    tex_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    reads_mat, reads_sh = surface("/World/Looks/reads_display")
    reader = UsdShade.Shader.Define(stage, "/World/Looks/reads_display/Reader")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    reads_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    mesh("/World/textured", tex_mat)
    mesh("/World/reads_display", reads_mat)
    mesh("/World/unbound")
    return stage


def test_materials_are_written_the_way_the_asset_converter_reads_them(tmp_path):
    """The converter drops a shader input linked to its material's value (glTF then draws white and
    metallic), and writes a bound mesh's fallback display colour as vertex colours that tint it."""
    from pxr import Usd, UsdGeom, UsdShade

    from cognitive3d_isaac.models.stages import export

    stage = _material_stage()
    flat = Usd.Stage.Open(str(export(stage, tmp_path / "model.usd")))
    for k in (1, 2):
        sh = UsdShade.Shader(flat.GetPrimAtPath(f"/World/link{k}/Looks/black/PreviewSurface"))
        for name, want in (("diffuseColor", (0.05, 0.05, 0.05)), ("metallic", 0.0), ("roughness", 0.75)):
            inp = sh.GetInput(name)
            assert not inp.HasConnectedSource() and np.allclose(inp.Get(), want), (k, name)
        assert not UsdGeom.Mesh(flat.GetPrimAtPath(f"/World/link{k}/link")).GetDisplayColorAttr().HasAuthoredValue()
        assert not UsdGeom.Mesh(flat.GetPrimAtPath(f"/World/link{k}/link")).GetDisplayOpacityAttr().HasAuthoredValue()
    textured = UsdShade.Shader(flat.GetPrimAtPath("/World/Looks/textured/PreviewSurface")).GetInput("diffuseColor")
    assert textured.HasConnectedSource()  # a texture stays a texture
    for path in ("/World/textured",):
        assert not UsdGeom.Mesh(flat.GetPrimAtPath(path)).GetDisplayColorAttr().HasAuthoredValue()
    for path in ("/World/reads_display", "/World/unbound"):  # read by its material, or the only colour it has
        assert UsdGeom.Mesh(flat.GetPrimAtPath(path)).GetDisplayColorAttr().Get()[0] == (0.5, 0.5, 0.5), path
    assert stage.GetRootLayer().GetPrimAtPath("/World/link1").instanceable  # the stage's own layers are untouched


def test_normals_are_written_where_the_asset_converter_reads_them(tmp_path):
    """The converter ignores `primvars:normals` (Isaac Lab's Franka: indexed, face-varying) and makes its own,
    which point against a third of the faces; it reads `normals`."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    from cognitive3d_isaac.models.stages import export

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/quad")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1), Gf.Vec3f(0, 0.6, 0.8)]))
    pv.SetIndices(Vt.IntArray([0, 0, 1, 0, 1, 0]))
    flat = Usd.Stage.Open(str(export(stage, tmp_path / "model.usd")))
    out = UsdGeom.Mesh(flat.GetPrimAtPath("/quad"))
    assert not UsdGeom.PrimvarsAPI(out).GetPrimvar("normals").GetAttr().HasAuthoredValue()
    assert out.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying
    assert np.allclose(out.GetNormalsAttr().Get(), [(0, 0, 1), (0, 0, 1), (0, 0.6, 0.8), (0, 0, 1), (0, 0.6, 0.8), (0, 0, 1)])


def test_placed_puts_the_usd_world_in_the_viewer_frame_with_the_object_at_the_origin():
    turn = R.TURN
    doc = {"nodes": [{"name": "World", **G.node_rt(turn), "children": [1]}, {"name": "Cube", "translation": [1, 2, 3]}],
           "scenes": [{"nodes": [0]}], "scene": 0}
    frame = G.rigid([0.5, 0, 0], G.m2q(G.q2m([0, 0, np.sin(0.3), np.cos(0.3)])))
    out = R.placed(doc, "thing", frame)
    w = G.worlds(out)
    cube = next(i for i, n in enumerate(out["nodes"]) if n.get("name") == "Cube")
    want = G.B4 @ np.linalg.inv(frame) @ G.trs({"translation": [1, 2, 3]})
    assert np.allclose(w[cube], want)
    assert out["nodes"][out["scenes"][0]["nodes"][0]]["name"] == "thing"


def test_an_empty_scene_from_the_converter_is_an_empty_scene():
    out = R.placed({"asset": {"version": "2.0"}, "scenes": [{}]}, "scene")
    assert [n["name"] for n in out["nodes"]] == ["scene__frame", "scene"]


def test_names_follow_the_content(tmp_path):
    doc, blob = G.empty_doc()
    a = G.content_name("Franka Panda", doc, blob, {})
    assert a == G.content_name("Franka Panda", doc, blob, {}) and a.startswith("franka_panda_") and len(a) == 21
    assert G.content_name("Franka Panda", doc, blob + b"x", {}) != a


@pytest.mark.parametrize("terrain,envs,why", [
    ({"type": "plane"}, 4, None),
    ({"type": "usd"}, 1, None),
    ({"type": "generator", "seed": 7, "env_seed": 42, "use_terrain_origins": False}, 1, None),
    ({"type": "generator", "seed": None, "env_seed": 42, "use_terrain_origins": False}, 1, "no seed"),
    ({"type": "generator", "seed": 7, "env_seed": None, "use_terrain_origins": False}, 1, "env config sets no seed"),
    ({"type": "generator", "seed": 7, "env_seed": -1, "use_terrain_origins": False}, 1, "env config sets no seed"),
    ({"type": "generator", "seed": 7, "use_terrain_origins": False}, 1, "env config sets no seed"),
    ({"type": "generator", "seed": 7, "env_seed": 42, "use_terrain_origins": True}, 1, "curriculum"),
    ({"type": "generator", "seed": 7, "env_seed": 42, "use_terrain_origins": False}, 4, "4 envs"),
])
def test_generated_terrain_goes_up_only_when_it_can_be_placed(terrain, envs, why):
    got = terrain_left_out(Entity("terrain", "terrain", "TerrainImporterCfg", terrain=terrain), envs)
    assert (got is None) if why is None else (why in got)


# -- building without Isaac Sim


def test_boxes_and_off_build_without_isaac_sim_and_come_from_the_cache(tmp_path):
    recs = [open_recording(er_file(f)) for f in ER]
    try:
        first = build_all(recs, "boxes", cache=tmp_path)
        for rec, models in zip(recs, first):
            assert models[0].kind == "scene" and "scene.gltf" in models[0].files and "settings.json" in models[0].files
            assert [m.id for m in models[1:]] == [r["id"] for r in rec.models["robots"]] + \
                [o["id"] for o in rec.models["objects"]]
            for m in models:
                assert m.mode == "boxes" and all(p.is_file() for p in m.paths)
        stamps = {m.dir: (m.dir / "model.json").stat().st_mtime_ns for row in first for m in row}
        again = build_all(recs, "boxes", cache=tmp_path)
        assert [[m.name for m in row] for row in again] == [[m.name for m in row] for row in first]
        assert all((d / "model.json").stat().st_mtime_ns == t for d, t in stamps.items())
        off = build_all(recs, "off", cache=tmp_path)  # box rigs drive the pose stream; nothing but the scene goes up
        assert [[m.mode for m in row] for row in off] == [["off"] * len(row) for row in first]
        assert all(m.rig is not None for row in off for m in row[1:])
    finally:
        for r in recs:
            r.close()


def test_when_isaac_sim_cant_run_every_model_goes_up_as_boxes_saying_why(tmp_path):
    with open_recording(er_file("gen3")) as rec:
        models = build(rec, "full", cache=tmp_path, kit_python=shutil.which("false"), log=lambda m: None)
    assert [m.mode for m in models] == ["boxes", "boxes"]
    assert all("built as boxes: Isaac Sim didn't finish" in m.notes[0] for m in models)


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="process groups are POSIX")
def test_a_stopped_build_ends_the_isaac_sim_a_launcher_started_too(tmp_path, monkeypatch):
    """A standalone Isaac Sim's python.sh runs Python as its own child, not in its place: a stop ends both."""
    import sys
    import time

    from cognitive3d_isaac.models.build import _convert

    launcher = tmp_path / "python.sh"
    launcher.write_text('#!/bin/sh\n"$C3D_TEST_PY" -c "import os, sys, time; '
                        "open(os.environ['C3D_TEST_PID'], 'w').write(str(os.getpid())); "
                        "open(sys.argv[1][:-5] + '.progress', 'w').write('1\\n'); time.sleep(120)\" \"$3\"\n")
    launcher.chmod(0o755)
    pid_file = tmp_path / "isaac.pid"
    monkeypatch.setenv("C3D_TEST_PY", sys.executable)
    monkeypatch.setenv("C3D_TEST_PID", str(pid_file))

    class Stopped(Exception):
        pass

    def converted(n):
        if n:
            raise Stopped

    with pytest.raises(Stopped):
        _convert([{"job": 1}], tmp_path / "cache", str(launcher), log=lambda m: None, converted=converted)
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(pid, 9)
        pytest.fail("the launcher's child outlived the stop")


# -- uploads, against a stand-in for C3D


class FakeC3D(BaseHTTPRequestHandler):
    scenes, log = {}, []

    def log_message(self, *a):
        pass

    def _files(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        boundary = self.headers["Content-Type"].split("boundary=")[1].encode()
        out = {}
        for part in body.split(b"--" + boundary)[1:-1]:
            head, data = part.split(b"\r\n\r\n", 1)
            name = head.split(b'filename="')[1].split(b'"')[0].decode()
            out[name] = data[:-2]
        return out

    def _reply(self, code, body=b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = self.path.split("?")[0].split("/")[1:]
        self.log.append(("POST", self.path, self.headers["Authorization"]))
        files = self._files()
        if path[:2] == ["v0", "scenes"]:
            if len(path) == 2:
                sid = f"scene-{len(self.scenes) + 1}"
                self.scenes[sid] = {"id": sid, "versions": []}
            else:
                sid = path[2]
            s = self.scenes[sid]
            s["sceneName"] = json.loads(files["settings.json"])["sceneName"]
            s["versions"].append({"id": f"{sid}-v{len(s['versions']) + 1}", "versionNumber": len(s["versions"]) + 1,
                                  "files": {f"scene/{k}" for k in files}})
            return self._reply(201, json.dumps(sid).encode() if len(path) == 2 else b"")
        if path[:2] == ["v0", "objects"]:
            version = int(self.path.split("version=")[1])
            v = self.scenes[path[2]]["versions"][version - 1]
            v["files"] |= {f"objects/{path[3]}/{k}" for k in files}
            return self._reply(200)
        self._reply(404)

    def do_GET(self):
        self.log.append(("GET", self.path, self.headers["Authorization"]))
        if self.path.endswith("/scenes"):
            body = [{k: v for k, v in s.items()} | {"versions": [{"id": v["id"], "versionNumber": v["versionNumber"]}
                                                                for v in s["versions"]]} for s in self.scenes.values()]
            return self._reply(200, json.dumps(body).encode())
        vid, rest = self.path.split("/versions/")[1].split("/files/")
        found = any(rest in v["files"] for s in self.scenes.values() for v in s["versions"] if v["id"] == vid)
        self._reply(200 if found else 404)


@pytest.fixture
def c3d():
    FakeC3D.scenes, FakeC3D.log = {}, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeC3D)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    yield C3D(url, url, 1, "dev-key", "org-key")
    server.shutdown()


def test_models_go_up_once_scene_first_and_edge_serves_them(c3d, tmp_path):
    with open_recording(er_file("franka_blocks")) as rec:
        models, key = build(rec, "boxes", cache=tmp_path / "cache"), scene_key(rec)
    record = Record(tmp_path / "state.sqlite3")
    first = upload(models, c3d, record, key, log=lambda m: None)
    posts = [(p, a) for m, p, a in FakeC3D.log if m == "POST"]
    assert posts[0][0] == "/v0/scenes" and all(a == "APIKEY:DEVELOPER dev-key" for _, a in posts)
    assert first["sent"][0] == models[0].name and first["version"] == 1  # the scene first, then its models in any order
    assert sorted(first["sent"][1:]) == sorted(m.name for m in models[1:])
    for m in models[1:]:
        assert c3d.served(first["version_id"], f"objects/{m.name}/{m.name}.gltf") == 200
    assert c3d.served(first["version_id"], "scene/scene.gltf") == 200
    assert upload(models, c3d, record, key, log=lambda m: None)["sent"] == []


def test_building_and_uploading_models_say_how_far_they_are(c3d, tmp_path):
    """For the panel's scene status."""
    steps, sent = [], []
    with open_recording(er_file("franka_blocks")) as rec:
        models = build(rec, "boxes", cache=tmp_path / "cache", progress=lambda *a: steps.append(a))
        key = scene_key(rec)
    n = len(models)
    assert steps == [("preparing", k, n) for k in range(1, n + 1)]
    upload(models, c3d, Record(tmp_path / "state.sqlite3"), key, log=lambda m: None, progress=lambda *a: sent.append(a))
    t = n - 1  # the scene's own files go up first, with it; then its models, several at a time
    assert sent[0] == (0, t) and sent[-1] == (t, t) and all(a[0] <= b[0] for a, b in zip(sent, sent[1:]))


def test_models_go_up_four_at_a_time(c3d, tmp_path, monkeypatch):
    """Each model waits about a second on Cognitive3D's answer, so four go at once."""
    import threading
    import time

    with open_recording(er_file("franka_blocks")) as rec:
        models, key = build(rec, "boxes", cache=tmp_path / "cache"), scene_key(rec)
    lock, now, most, real = threading.Lock(), [0], [0], c3d.upload_model

    def slow(*a):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        time.sleep(0.3)
        with lock:
            now[0] -= 1
        return real(*a)

    monkeypatch.setattr(c3d, "upload_model", slow)
    res = upload(models, c3d, Record(tmp_path / "s.sqlite3"), key, log=lambda m: None)
    assert len(models) - 1 == 4 and most[0] == 4
    assert sorted(res["sent"][1:]) == sorted(m.name for m in models[1:])


def test_an_object_with_nothing_to_draw_doesnt_go_up(c3d, tmp_path):
    """Isaac's collisionPlane is a guide prim Isaac never draws; Episode Recorder records it all the same."""
    import dataclasses

    with open_recording(er_file("franka_blocks")) as rec:
        models, key = build(rec, "boxes", cache=tmp_path / "cache"), scene_key(rec)
    models[-1] = dataclasses.replace(models[-1], drawn=False)
    sent = upload(models, c3d, Record(tmp_path / "state.sqlite3"), key, log=lambda m: None)["sent"]
    assert sent[0] == models[0].name and sorted(sent[1:]) == sorted(m.name for m in models[1:-1])  # any order


def test_a_changed_scene_gets_a_new_version_and_its_models_again(c3d, tmp_path):
    with open_recording(er_file("gen3")) as rec:
        models, key = build(rec, "boxes", cache=tmp_path / "cache"), scene_key(rec)
    record = Record(tmp_path / "state.sqlite3")
    upload(models, c3d, record, key, log=lambda m: None)
    models[0].name = "gen3_00000000"  # as if the snapshot changed
    second = upload(models, c3d, record, key, log=lambda m: None)
    assert second["version"] == 2 and sorted(second["sent"]) == sorted(m.name for m in models)


def test_without_the_local_record_the_scene_is_found_by_name(c3d, tmp_path):
    with open_recording(er_file("gen3")) as rec:
        models, key = build(rec, "boxes", cache=tmp_path / "cache"), scene_key(rec)
    first = upload(models, c3d, Record(tmp_path / "a.sqlite3"), key, log=lambda m: None)
    again = upload(models, c3d, Record(tmp_path / "b.sqlite3"), key, log=lambda m: None)
    assert again["scene_id"] == first["scene_id"] and again["version"] == 2 and len(FakeC3D.scenes) == 1


def test_the_kit_entry_point_loads_no_usd_before_isaac_sim_starts():
    """USD loaded before Isaac Sim's own makes Isaac Sim crash on start; `-m ...models.kit` imports these first."""
    import subprocess
    import sys

    code = "import sys, cognitive3d_isaac.models, cognitive3d_isaac.models.kit; assert 'pxr' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_with_models_off_only_the_empty_scene_goes_up(c3d, tmp_path):
    with open_recording(er_file("gen3")) as rec:
        models, key = build(rec, "off", cache=tmp_path / "cache"), scene_key(rec)
    res = upload(models, c3d, Record(tmp_path / "state.sqlite3"), key, log=lambda m: None)
    assert res["sent"] == [models[0].name] and not [p for m, p, _ in FakeC3D.log if "/objects/" in p]
