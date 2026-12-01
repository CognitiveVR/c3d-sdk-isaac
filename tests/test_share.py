"""Copies of a mesh's data and of an image go up once (NVIDIA's converter writes each in full)."""
import struct
import zlib

import numpy as np

from cognitive3d_isaac.models import gltf as G


def _doc(meshes, scales=None):
    """A glTF of meshes [(positions, triangles, extra attributes {name: values})], one node each at `scales[i]`."""
    blob, views, accessors, out = b"", [], [], []

    def put(values, ctype, kind):
        nonlocal blob
        data = np.ascontiguousarray(values, {5126: np.float32, 5125: np.uint32}[ctype]).tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob += data
        accessors.append({"bufferView": len(views) - 1, "componentType": ctype, "count": len(values), "type": kind})
        return len(accessors) - 1

    for P, tri, extra in meshes:
        attrs = {"POSITION": put(P, 5126, "VEC3")}
        for k, v in extra.items():
            attrs[k] = put(v, 5126, {2: "VEC2", 3: "VEC3"}[np.shape(v)[1]])
        out.append({"primitives": [{"attributes": attrs, "indices": put(np.ravel(tri), 5125, "SCALAR"),
                                    "material": 0}]})
    scales = scales or [1.0] * len(meshes)
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(blob)}], "bufferViews": views,
           "accessors": accessors, "meshes": out, "materials": [{"name": "m"}],
           "nodes": [{"mesh": i, "scale": [s, s, s]} for i, s in enumerate(scales)],
           "scenes": [{"nodes": list(range(len(meshes)))}], "scene": 0}
    return doc, blob


def _quad(size, at=(0, 0, 0)):
    P = np.array([[0, 0, 0], [size, 0, 0], [size, size, 0], [0, size, 0]], float) + at
    return P, np.array([[0, 1, 2], [0, 2, 3]])


def test_accessors_nothing_reads_are_left_out():
    doc, blob = _doc([(*_quad(1.0), {})])
    doc["accessors"].append(dict(doc["accessors"][0]))
    doc, blob = G.share_accessors(doc, blob)
    assert len(doc["accessors"]) == 2 and len(blob) == 4 * 3 * 4 + 6 * 4


def _png(path, w, h, colour=(0, 0, 0)):
    """A real RGB PNG of w x h, without PIL."""
    raw = b"".join(b"\0" + bytes(colour) * w for _ in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return path


def _textured(tmp_path, files):
    """A doc with one material per file: base colour, normal and roughness maps, and {uri: file}."""
    slots = ["baseColorTexture", "normalTexture", "metallicRoughnessTexture"]
    doc = {"images": [{"uri": f.name} for f in files], "textures": [{"source": i} for i in range(len(files))],
           "materials": []}
    for i, _ in enumerate(files):
        slot = slots[i % 3]
        doc["materials"].append({"normalTexture": {"index": i}} if slot == "normalTexture"
                                else {"pbrMetallicRoughness": {slot: {"index": i}}})
    return doc, {f.name: f for f in files}


def test_copies_of_an_image_go_up_once(tmp_path):
    a = _png(tmp_path / "a.png", 8, 8, (10, 20, 30))
    b = (tmp_path / "b.png")
    b.write_bytes(a.read_bytes())
    c = _png(tmp_path / "c.png", 8, 8, (1, 2, 3))
    doc, images = _textured(tmp_path, [a, b, c])
    images, gone = G.share_images(doc, images)
    assert [im["uri"] for im in doc["images"]] == ["a.png", "c.png"] and set(images) == {"a.png", "c.png"}
    assert [t["source"] for t in doc["textures"]] == [0, 0, 1] and gone == 1
