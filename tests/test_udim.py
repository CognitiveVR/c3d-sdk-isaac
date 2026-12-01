"""UDIM textures become atlases with their UVs scaled onto them, and a texture map the converter didn't write
costs that map, not the model (the G1 warehouse went up as 12,178 boxes)."""
import json

import numpy as np
import pytest

from cognitive3d_isaac.models import gltf as G
from cognitive3d_isaac.models import udim


def _doc(uvs):
    """Two primitives sharing one TEXCOORD_0 accessor: material 0 reads a UDIM albedo and a plain normal map, material
    1 reads the same plain normal map."""
    uv = np.asarray(uvs, np.float32)
    blob = uv.tobytes()
    doc = {"asset": {"version": "2.0"}, "buffers": [{"uri": "model.bin", "byteLength": len(blob)}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(blob)}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(uv), "type": "VEC2"}],
           "images": [{"uri": "crate_albedo.<UDIM>.png"}, {"uri": "crate_normal.png"}],
           "textures": [{"source": 0, "sampler": 0}, {"source": 1}],
           "materials": [{"name": "crate", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                          "normalTexture": {"index": 1, "scale": 1.0}},
                         {"name": "other", "normalTexture": {"index": 1}}],
           "meshes": [{"primitives": [{"attributes": {"TEXCOORD_0": 0}, "material": 0},
                                      {"attributes": {"TEXCOORD_0": 0}, "material": 1}]}]}
    return doc, blob


@pytest.fixture
def made(monkeypatch):
    """atlas() recorded instead of drawn (PIL is in Isaac Sim, not the CI venv)."""
    calls = []

    def fake(cells, cols, rows, max_px, out):
        calls.append({"cells": {k: v.name for k, v in cells.items()}, "grid": (cols, rows), "out": out.name})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"png")
        return out
    monkeypatch.setattr(udim, "atlas", fake)
    return calls


def _tiles(folder, stem, numbers):
    folder.mkdir(parents=True, exist_ok=True)
    for n in numbers:
        (folder / f"{stem}.{n}.png").write_bytes(b"x")
    return str(folder / f"{stem}.<UDIM>.png")


def test_a_udim_material_reads_atlases_and_its_uvs_are_scaled_onto_them(tmp_path, made):
    src = _tiles(tmp_path / "props", "crate_albedo", (1001, 1002, 1012))
    (tmp_path / "out" / "textures").mkdir(parents=True)
    (tmp_path / "out" / "textures" / "crate_normal.png").write_bytes(b"n")
    doc, blob = _doc([[0.5, 0.5], [1.25, 0.75], [1.5, -0.5]])
    blob, count, notes = udim.resolve_doc(doc, blob, tmp_path / "out", {"crate_albedo.<UDIM>.png": src}, 1024)
    assert count == 2 and notes == []
    assert {c["out"]: c["grid"] for c in made} == {"crate_albedo.udim2x2.png": (2, 2),
                                                   "crate_normal.tiled2x2.png": (2, 2)}
    albedo = next(c for c in made if c["out"].startswith("crate_albedo"))
    assert albedo["cells"] == {(0, 0): "crate_albedo.1001.png", (1, 0): "crate_albedo.1002.png",
                               (1, 1): "crate_albedo.1012.png"}
    crate, other = doc["materials"]
    base, normal = crate["pbrMetallicRoughness"]["baseColorTexture"], crate["normalTexture"]
    assert doc["images"][doc["textures"][base["index"]]["source"]]["uri"] == "crate_albedo.udim2x2.png"
    assert doc["textures"][base["index"]]["sampler"] == 0  # the texture's own settings kept
    assert doc["images"][doc["textures"][normal["index"]]["source"]]["uri"] == "crate_normal.tiled2x2.png"
    assert normal["scale"] == 1.0
    plain = doc["textures"][other["normalTexture"]["index"]]  # the other material reads the plain map as before
    assert doc["images"][plain["source"]]["uri"] == "crate_normal.png"
    assert "crate_albedo.<UDIM>.png" not in [im["uri"] for im in doc["images"]]
    first, second = doc["meshes"][0]["primitives"]
    assert second["attributes"]["TEXCOORD_0"] == 0
    uv = G.read_accessor(doc, blob, first["attributes"]["TEXCOORD_0"])
    # u / 2; v_gltf = 1 - v_usd, and the atlas's top row is the highest tile row: v' = 1 - (1 - v) / 2
    assert np.allclose(uv, [[0.25, 0.75], [0.625, 0.875], [0.75, 0.25]])
    assert doc["buffers"][0]["byteLength"] == len(blob)
    assert np.allclose(G.read_accessor(doc, blob, 0), [[0.5, 0.5], [1.25, 0.75], [1.5, -0.5]])


def test_one_tile_needs_no_new_uvs(tmp_path, made):
    src = _tiles(tmp_path / "props", "crate_albedo", (1001,))
    doc, blob = _doc([[0.5, 0.5]])
    doc["materials"][0].pop("normalTexture")
    before = blob
    blob, count, _ = udim.resolve_doc(doc, blob, tmp_path / "out", {"crate_albedo.<UDIM>.png": src}, 1024)
    assert count == 1 and blob == before and doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] == 0


def test_a_udim_texture_with_no_tiles_is_left_for_the_loader(tmp_path, made):
    doc, blob = _doc([[0.5, 0.5]])
    blob, count, notes = udim.resolve_doc(doc, blob, tmp_path, {}, 1024)
    assert count == 0 and made == [] and "crate_albedo.<UDIM>.png" in notes[0]


def test_tiles_are_found_by_number(tmp_path):
    src = _tiles(tmp_path, "t", (1001, 1003))
    (tmp_path / "t.1002.png.bak").write_bytes(b"x")
    (tmp_path / "t.abcd.png").write_bytes(b"x")
    assert {n: f.name for n, f in udim.tiles(src).items()} == {1001: "t.1001.png", 1003: "t.1003.png"}
    assert udim.cell(1001) == (0, 0) and udim.cell(1013) == (2, 1)


def test_resolve_writes_the_gltf_and_its_buffer(tmp_path, made):
    src = _tiles(tmp_path / "props", "crate_albedo", (1001, 1002))
    doc, blob = _doc([[1.5, 0.5]])
    doc["materials"][0].pop("normalTexture")
    (tmp_path / "textures").mkdir()
    (tmp_path / "textures" / "crate_normal.png").write_bytes(b"n")
    (tmp_path / "model.bin").write_bytes(blob)
    (tmp_path / "model.gltf").write_text(json.dumps(doc))
    assert udim.has_udim(tmp_path / "model.gltf")
    assert udim.resolve(tmp_path / "model.gltf", {"crate_albedo.<UDIM>.png": src}, 1024) == (1, [])
    doc, blob, images = G.load(tmp_path / "model.gltf")
    prim = doc["meshes"][0]["primitives"][0]
    assert np.allclose(G.read_accessor(doc, blob, prim["attributes"]["TEXCOORD_0"]), [[0.75, 0.5]])
    assert set(images) == {"crate_albedo.udim2x1.png", "crate_normal.png"}
    files = G.save(doc, blob, images, tmp_path / "out", "scene")  # the rig step's last step takes bare names only
    assert "crate_albedo.udim2x1.png" in files and (tmp_path / "out" / "crate_albedo.udim2x1.png").is_file()


def test_udim_paths_are_read_from_the_flattened_usd(tmp_path):
    from pxr import Sdf, Usd, UsdShade

    stage = Usd.Stage.CreateNew(str(tmp_path / "flat.usda"))
    sh = UsdShade.Shader.Define(stage, "/M/S")
    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("/props/tex/crate_albedo.<UDIM>.png"))
    sh.CreateInput("normal", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("/props/tex/crate_normal.png"))
    stage.Save()
    assert udim.udim_sources(tmp_path / "flat.usda") == {"crate_albedo.<UDIM>.png": "/props/tex/crate_albedo.<UDIM>.png"}


def test_a_missing_map_is_left_out_not_the_model(tmp_path):
    """The converter names textures it never writes (UDIM ones with no tiles, some distiller maps): the material keeps
    its factors and its other maps, renumbered."""
    doc, blob = _doc([[0.5, 0.5]])
    doc["images"] = [{"uri": "gone.png"}, {"uri": "here.png"}]
    doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] = [1, 0, 0, 1]
    (tmp_path / "textures").mkdir()
    (tmp_path / "textures" / "here.png").write_bytes(b"x")
    (tmp_path / "model.bin").write_bytes(blob)
    (tmp_path / "model.gltf").write_text(json.dumps(doc))
    with pytest.raises(FileNotFoundError):
        G.load(tmp_path / "model.gltf")
    missing = []
    doc, _, images = G.load(tmp_path / "model.gltf", missing)
    assert missing == ["gone.png"] and list(images) == ["here.png"]
    assert doc["images"] == [{"uri": "here.png"}] and doc["textures"] == [{"source": 0}]
    crate, other = doc["materials"]
    assert crate["pbrMetallicRoughness"] == {"baseColorFactor": [1, 0, 0, 1]}
    assert crate["normalTexture"] == {"index": 0, "scale": 1.0} and other["normalTexture"] == {"index": 0}


def test_an_atlas_lays_tiles_out_as_their_uvs_are(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    red, blue, green = tmp_path / "r.png", tmp_path / "b.png", tmp_path / "g.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(red)
    Image.new("RGB", (64, 64), (0, 0, 255)).save(blue)
    Image.new("L", (64, 64), 200).save(green)
    out = udim.atlas({(0, 0): red, (1, 0): blue, (1, 1): green}, 2, 2, 100, tmp_path / "a" / "atlas.png")
    with Image.open(out) as im:
        assert im.size == (100, 100)
        px = im.convert("RGB").load()
        assert px[25, 75] == (255, 0, 0) and px[75, 75] == (0, 0, 255)  # bottom row: tiles 1001, 1002
        assert px[75, 25] == (200, 200, 200) and px[25, 25] == (0, 0, 0)  # top row: tile 1012; 1011 empty


def test_a_udim_path_written_relative_to_its_layer_is_made_absolute(tmp_path):
    """iw_hub's AMR writes `Textures/x.<UDIM>.png`, relative to its own file: Flatten leaves it so (no file has that
    name), so export anchors it to the layer it's written in."""
    from pxr import Sdf, Usd, UsdShade

    from cognitive3d_isaac.models.stages import export

    _tiles(tmp_path / "props" / "Textures", "body_albedo", (1001, 1002))
    prop = Usd.Stage.CreateNew(str(tmp_path / "props" / "prop.usda"))
    UsdShade.Material.Define(prop, "/Prop/M")
    sh = UsdShade.Shader.Define(prop, "/Prop/M/S")
    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("Textures/body_albedo.<UDIM>.png"))
    prop.SetDefaultPrim(prop.GetPrimAtPath("/Prop"))
    prop.Save()
    scene = Usd.Stage.CreateInMemory()
    scene.DefinePrim("/World/P").GetReferences().AddReference(str(tmp_path / "props" / "prop.usda"))
    export(scene, tmp_path / "flat.usda")
    want = str(tmp_path / "props" / "Textures" / "body_albedo.<UDIM>.png")
    assert udim.udim_sources(tmp_path / "flat.usda") == {"body_albedo.<UDIM>.png": want}


def test_copies_of_a_mesh_share_their_data(tmp_path):
    """The converter writes every copy of a mesh in full: identical accessors become one, the buffer keeps what's read,
    and a vertex attribute whose elements aren't 4-byte multiples gets a stride that is."""
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    col = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    idx = np.array([0, 1, 2], np.uint16)
    parts = [pos.tobytes(), idx.tobytes() + b"\0\0", pos.tobytes(), idx.tobytes() + b"\0\0", col.tobytes()]
    blob, views, at = b"", [], 0
    for b in parts:
        views.append({"buffer": 0, "byteOffset": at, "byteLength": len(b)})
        blob += b
        at += len(b)
    views[1]["byteLength"] = views[3]["byteLength"] = 6
    doc = {"buffers": [{"byteLength": len(blob)}], "bufferViews": views,
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0],
                          "max": [1, 1, 0]},
                         {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
                         {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0],
                          "max": [1, 1, 0]},
                         {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
                         {"bufferView": 4, "componentType": 5121, "count": 3, "type": "VEC3", "normalized": True}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 4}, "indices": 1, "material": 0}]},
                      {"primitives": [{"attributes": {"POSITION": 2}, "indices": 3, "material": 1}]}]}
    doc, blob = G.share_accessors(doc, blob)
    (a, b) = (m["primitives"][0] for m in doc["meshes"])
    assert a["attributes"]["POSITION"] == b["attributes"]["POSITION"] and a["indices"] == b["indices"]
    assert (a["material"], b["material"]) == (0, 1) and len(doc["accessors"]) == 3
    assert np.allclose(G.read_accessor(doc, blob, b["attributes"]["POSITION"]), pos)
    assert np.allclose(G.read_accessor(doc, blob, a["attributes"]["COLOR_0"]), col / 255)
    colour_view = doc["bufferViews"][doc["accessors"][a["attributes"]["COLOR_0"]]["bufferView"]]
    assert colour_view["byteStride"] == 4 and colour_view["byteOffset"] % 4 == 0
    assert doc["buffers"][0]["byteLength"] == len(blob) == 36 + 8 + 12
