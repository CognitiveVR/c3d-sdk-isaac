"""glTF 2.0 helpers for the model builder: the viewer turn, rigid transforms, files with one buffer, boxes, names.

Frames: Isaac is REP-103 (X forward, Z up, metres). Session Replay's viewer frame is the pose wire's (Unity's: Y up,
left-handed, (x, y, z) -> (-y, z, x)) with X mirrored, so a point p in Isaac sits at B p in the viewer, where B is the
proper rotation (x, y, z) -> (y, z, x). Every model is written in that frame.
"""
import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np

B = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])
B4 = np.eye(4)
B4[:3, :3] = B


def q2m(q):
    """xyzw -> 3x3."""
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def m2q(m):
    """3x3 rotation -> xyzw with w >= 0."""
    m = np.asarray(m, dtype=np.float64)
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def rigid(p, q):
    """Position and xyzw quaternion -> 4x4."""
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = q2m(q), p
    return m


def trs(node):
    """A glTF node's local transform as 4x4."""
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    m[:3, :3] = q2m(np.array(node.get("rotation", [0, 0, 0, 1]), dtype=np.float64)) @ np.diag(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def node_rt(m):
    """A rigid 4x4 as a node's translation and rotation."""
    return {"translation": [float(v) for v in m[:3, 3]], "rotation": [float(v) for v in m2q(m[:3, :3])]}


def viewer(m):
    """An Isaac-frame transform between two frames, expressed in the viewer frame: B m B^-1."""
    return B4 @ m @ B4.T


def worlds(doc):
    """Each node's world matrix, with the scene roots as given."""
    out = {}

    def walk(i, parent):
        out[i] = parent @ trs(doc["nodes"][i])
        for c in doc["nodes"][i].get("children", []):
            walk(c, out[i])
    for r in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return out


# -- files


def load(gltf_path, missing=None):
    """A glTF with one external buffer, as the Asset Converter writes it -> (doc, blob, {image uri: file}). The
    converter writes textures into textures/ but names them bare, so both places are looked in. missing: a list, and
    an image that isn't there is left out (drop_images) with its uri added to it; else that raises."""
    gltf_path = Path(gltf_path)
    doc = json.loads(gltf_path.read_text())
    blob = b""
    if doc.get("buffers"):
        if len(doc["buffers"]) != 1:
            raise ValueError(f"{gltf_path.name} has {len(doc['buffers'])} buffers; one expected")
        blob = (gltf_path.parent / doc["buffers"][0]["uri"]).read_bytes()
    images = {}
    for im in doc.get("images", []):
        uri = im.get("uri")
        if not uri:
            continue
        found = next((c for c in (gltf_path.parent / uri, gltf_path.parent / "textures" / Path(uri).name) if c.is_file()),
                     None)
        if found is None:
            if missing is None:
                raise FileNotFoundError(f"{gltf_path.name} names an image {uri} that isn't there")
            missing.append(uri)
            continue
        images[uri] = found
    if missing:
        drop_images(doc, set(missing))
    return doc, blob, images


def texture_infos(material):
    """Each texture info a material reads ({"index", "texCoord"?, ...} under a key ending in "Texture"), its extensions'
    included."""
    out = []

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if isinstance(x, dict) and "index" in x and k.lower().endswith("texture"):
                    out.append(x)
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(material)
    return out


def drop_images(doc, uris):
    """Leaves out the images with these uris, the textures drawn from them and the materials' maps of those: such a
    material keeps its factors (NVIDIA's converter names some files it never writes)."""
    images, textures = doc.get("images", []), doc.get("textures", [])
    keep_im = [i for i, im in enumerate(images) if im.get("uri") not in uris]
    new_im = {old: new for new, old in enumerate(keep_im)}
    keep_tex = [t for t, tex in enumerate(textures) if tex.get("source") is None or tex["source"] in new_im]
    new_tex = {old: new for new, old in enumerate(keep_tex)}

    def strip(v):
        if isinstance(v, dict):
            for k in [k for k, x in v.items() if isinstance(x, dict) and "index" in x and k.lower().endswith("texture")
                      and x["index"] not in new_tex]:
                del v[k]
            for k, x in v.items():
                if isinstance(x, dict) and "index" in x and k.lower().endswith("texture"):
                    x["index"] = new_tex[x["index"]]
                strip(x)
        elif isinstance(v, list):
            for x in v:
                strip(x)
    for mat in doc.get("materials", []):
        strip(mat)
    for t in keep_tex:
        if textures[t].get("source") is not None:
            textures[t]["source"] = new_im[textures[t]["source"]]
    for key, kept, src in (("images", keep_im, images), ("textures", keep_tex, textures)):
        if key in doc:
            doc[key] = [src[i] for i in kept]
            if not doc[key]:
                del doc[key]


def safe(name):
    return re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or "model"


def content_name(base, doc, blob, images):
    """`<base>_<hash8>`, from the content: the same model always gets the same name, a changed one a new name."""
    h = hashlib.sha256()
    d = json.loads(json.dumps(doc))
    for b in d.get("buffers", []):
        b.pop("uri", None)
    h.update(json.dumps(d, sort_keys=True, separators=(",", ":")).encode())
    h.update(blob)
    for uri in sorted(images):
        h.update(uri.encode())
        h.update(Path(images[uri]).read_bytes())
    return f"{safe(base)}_{h.hexdigest()[:8]}"


MARK = "cognitive3d_isaac"


def marked(doc, content):
    """The glTF with its content name in asset.extras, added after the name is computed: another computer
    finds the scene version that already holds this content by it. glTF allows extras; viewers keep or ignore them."""
    doc = json.loads(json.dumps(doc))
    doc.setdefault("asset", {"version": "2.0"}).setdefault("extras", {})[MARK] = {"content": content}
    return doc


def mark_of(raw):
    """The content name a stored glTF carries (gzipped, as C3D keeps it, or not), or None."""
    try:
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        mark = json.loads(raw).get("asset", {}).get("extras", {}).get(MARK) or {}
        return mark.get("content") if isinstance(mark, dict) else None
    except (OSError, EOFError, ValueError, AttributeError, TypeError):
        return None


def save(doc, blob, images, out_dir, name):
    """<name>.gltf + <name>.bin + images, flat in out_dir -> the file names written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = json.loads(json.dumps(doc))
    files = [f"{name}.gltf"]
    if doc.get("buffers"):
        doc["buffers"][0]["uri"] = f"{name}.bin"
        doc["buffers"][0]["byteLength"] = len(blob)
        (out_dir / f"{name}.bin").write_bytes(blob)
        files.append(f"{name}.bin")
    for uri, src in images.items():
        if Path(uri).name != uri:
            raise ValueError(f"image {uri} isn't a bare file name")
        shutil.copyfile(src, out_dir / uri)
        files.append(uri)
    (out_dir / f"{name}.gltf").write_text(json.dumps(doc, separators=(",", ":")))
    return files


# -- boxes

_FACES = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
          ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]


def _unit_cube():
    pos, nrm, idx = [], [], []
    for n, u, v in _FACES:
        n, u, v = map(np.array, (n, u, v))
        base = len(pos)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pos.append(0.5 * (n + a * u + b * v))
            nrm.append(n)
        tri = [0, 1, 2, 0, 2, 3] if np.dot(np.cross(u, v), n) > 0 else [0, 2, 1, 0, 3, 2]
        idx += [base + t for t in tri]
    return np.array(pos, np.float32), np.array(nrm, np.float32), np.array(idx, np.uint16)


def boxes_doc(nodes, roots):
    """A glTF of boxes. nodes: glTF nodes; one with "box": (lo, hi), corners in the node's own frame, gets a box
    child. roots: the scene's root node indices. -> (doc, blob)"""
    pos, nrm, idx = _unit_cube()
    blob = pos.tobytes() + nrm.tobytes() + idx.tobytes()
    doc = {"asset": {"version": "2.0", "generator": "cognitive3d-isaac boxes"},
           "buffers": [{"byteLength": len(blob)}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": pos.nbytes, "target": 34962},
                           {"buffer": 0, "byteOffset": pos.nbytes, "byteLength": nrm.nbytes, "target": 34962},
                           {"buffer": 0, "byteOffset": pos.nbytes + nrm.nbytes, "byteLength": idx.nbytes,
                            "target": 34963}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
                          "min": [-0.5] * 3, "max": [0.5] * 3},
                         {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
                         {"bufferView": 2, "componentType": 5123, "count": len(idx), "type": "SCALAR"}],
           "materials": [{"name": "box", "pbrMetallicRoughness": {"baseColorFactor": [0.62, 0.64, 0.68, 1.0],
                                                                  "metallicFactor": 0.0, "roughnessFactor": 0.8}}],
           "meshes": [{"name": "box", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2,
                                                      "material": 0}]}],
           "nodes": [], "scenes": [{"nodes": list(roots)}], "scene": 0}
    for n in nodes:
        n = json.loads(json.dumps({k: v for k, v in n.items() if k != "box"}))
        doc["nodes"].append(n)
        if n.get("children") == []:
            n.pop("children")
    for i, n in enumerate(nodes):
        if n.get("box") is None:
            continue
        lo, hi = np.asarray(n["box"][0], float), np.asarray(n["box"][1], float)
        doc["nodes"][i].setdefault("children", []).append(len(doc["nodes"]))
        doc["nodes"].append({"name": f"{n.get('name', 'node')}__box", "mesh": 0,
                             "translation": [float(v) for v in (lo + hi) / 2],
                             "scale": [float(max(v, 1e-4)) for v in hi - lo]})
    if not doc["nodes"]:
        doc["nodes"].append({"name": "empty"})
        doc["scenes"][0]["nodes"] = [0]
    return doc, blob


def empty_doc(name="empty"):
    """A glTF with one node and no meshes: the scene when models are off."""
    return {"asset": {"version": "2.0", "generator": "cognitive3d-isaac"}, "nodes": [{"name": name}],
            "scenes": [{"nodes": [0]}], "scene": 0}, b""


DEFAULT_MATERIAL = {"name": "c3d_default", "pbrMetallicRoughness": {"baseColorFactor": [0.62, 0.64, 0.68, 1.0],
                                                                    "metallicFactor": 0.0, "roughnessFactor": 0.9}}


_TRANSMISSION = ("KHR_materials_transmission", "KHR_materials_diffuse_transmission")


def for_replay(doc, keep=(), blob=None):
    """What Session Replay needs of a model, in place. blob: the model's buffer, for reading vertex colours. -> doc.

    * Every node has its own name. Session Replay binds a rig's meshes to nodes by name, so meshes that share one
      (the converter names every link's mesh node `visuals`) all take the last pose written under it, and the robot
      draws as one heap of parts. Names in `keep` (the rig's links) stay; any other name used twice, or missing, gets
      the nearest kept ancestor's name in front: `shoulder_link__visuals`.
    * No mesh is drawn twice. A node whose mesh has no material, and whose child nodes' meshes hold as many
      triangles, loses its mesh: the USD holds the same faces twice (Isaac's Franka: each link's visual Mesh has a
      child Mesh with the same faces in material subsets), and the bare copy would cover the coloured one.
    * Every primitive has a material: one without is drawn in pink. One whose vertex colour (`COLOR_0`, a USD
      displayColor) is a single colour gets a material of that colour, and the vertex colour goes: Session Replay
      doesn't draw vertex colours on models, and the converter writes their alpha as 0. Any other gets a
      plain grey one.
    * A material that is black and glows (a lamp: NVIDIA's MDL distiller bakes Isaac's warehouse lamps so) has its
      glow's colour as its base colour, scaled to at most 1: Session Replay draws only the base colour. The
      glow stays, for viewers that draw it.
    * No primitive has a texture without the texture coordinates it names: glTF requires them, and with none every
      vertex reads one texel (Isaac's ground grid, which Isaac projects in its shader). It gets its material without
      textures, in the material's own colour.
    * No material carries KHR_materials_volume without a transmission extension. The Asset Converter writes it (as
      required) for every material whose opacity is set, Session Replay refuses a model that requires it, and on its
      own it changes nothing (the extension's spec: volume only acts with transmission).
    * No lights: the converter writes Isaac's lights (a DomeLight as a spot light) as a required KHR_lights_punctual,
      which Session Replay doesn't read.
    * No material extension is required, only used: a viewer that doesn't read one draws the material without it.
      The converter lists every extension it writes as required, and Session Replay refuses a model that requires
      one it doesn't read: KHR_materials_clearcoat, on materials NVIDIA's MDL distiller bakes.
    """
    from collections import Counter

    nodes = doc.get("nodes", [])
    keep = set(keep)
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    counts = Counter(n.get("name") for n in nodes)
    # the node that keeps a link's name is the rig's own: it carries <link>__frame (the converter may name a mesh
    # node after its link too); failing that, the first one
    kept = {}
    for i, n in enumerate(nodes):
        name = n.get("name")
        if name in keep and (name not in kept or any(nodes[c].get("name") == f"{name}__frame"
                                                     for c in n.get("children", []))):
            kept[name] = i
    taken = set(keep) | {n.get("name") for n in nodes if n.get("name") and counts[n.get("name")] == 1}

    def owner(i):
        while i in parent:
            i = parent[i]
            if kept.get(nodes[i].get("name")) == i:
                return nodes[i]["name"]
        return None

    for i, n in enumerate(nodes):
        name = n.get("name")
        if kept.get(name) == i or (name and name not in keep and counts[name] == 1):
            continue
        link = owner(i)
        base = f"{link}__{name or 'node'}" if link else (name or "node")
        new, k = base, 2
        while new in taken or new in keep:
            new, k = f"{base}_{k}", k + 1
        taken.add(new)
        n["name"] = new
    _drop_doubles(doc)
    _colour_bare(doc, blob)
    _glow_as_colour(doc)
    _untextured_without_uvs(doc)
    _drop_lights(doc)
    for mat in doc.get("materials", []):
        ext = mat.get("extensions", {})
        if "KHR_materials_volume" in ext and not any(t in ext for t in _TRANSMISSION):
            del ext["KHR_materials_volume"]
            if not ext:
                del mat["extensions"]
    if not any("KHR_materials_volume" in m.get("extensions", {}) for m in doc.get("materials", [])):
        for key in ("extensionsUsed", "extensionsRequired"):
            if "KHR_materials_volume" in doc.get(key, []):
                doc[key].remove("KHR_materials_volume")
                if not doc[key]:
                    del doc[key]
    if "extensionsRequired" in doc:
        doc["extensionsRequired"] = [e for e in doc["extensionsRequired"] if not e.startswith("KHR_materials_")]
        if not doc["extensionsRequired"]:
            del doc["extensionsRequired"]
    return doc


_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def read_accessor(doc, blob, index):
    """An accessor's values, (count, width) float64; normalized integers as 0..1 (signed: -1..1)."""
    a = doc["accessors"][index]
    dt, n = np.dtype(_COMPONENT[a["componentType"]]), _WIDTH[a["type"]]
    if "bufferView" not in a:
        return np.zeros((a["count"], n))
    bv = doc["bufferViews"][a["bufferView"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * n
    out = np.ndarray((a["count"], n), dtype=dt, buffer=blob, offset=start, strides=(stride, dt.itemsize)).astype(
        np.float64)
    if a.get("normalized") and dt.kind in "ui":
        out = np.maximum(out / np.iinfo(dt).max, -1.0)
    return out


def share_accessors(doc, blob):
    """(doc, blob) with accessors that hold the same data made one, those nothing reads left out, and the buffer
    rewritten with one tightly packed view per accessor left. NVIDIA's converter writes every copy of a mesh in full:
    the G1 tire demo's warehouse had 6,088 meshes in 3.6 GB, 1 GB of it distinct (36 ceiling lamps, each 9 MB of
    bolts), and C3D takes at most 3 GiB a request. A glTF with sparse accessors, images in the buffer or several
    buffers is left as it is."""
    accessors, views = doc.get("accessors", []), doc.get("bufferViews", [])
    if (not accessors or len(doc.get("buffers", [])) != 1 or any("bufferView" in im for im in doc.get("images", []))
            or any("sparse" in a or "bufferView" not in a for a in accessors)):
        return doc, blob
    vertex = {i for m in doc.get("meshes", []) for p in m.get("primitives", [])
              for i in list(p.get("attributes", {}).values()) + [v for t in p.get("targets", []) for v in t.values()]}
    read = vertex | {p["indices"] for m in doc.get("meshes", []) for p in m.get("primitives", []) if "indices" in p} \
        | {s["inverseBindMatrices"] for s in doc.get("skins", []) if "inverseBindMatrices" in s} \
        | {i for a in doc.get("animations", []) for s in a.get("samplers", []) for i in (s["input"], s["output"])}
    # an accessor nothing reads is left out, unless an extension might read it
    known = all(e.startswith(("KHR_materials_", "KHR_texture_", "KHR_lights_")) for e in doc.get("extensionsUsed", []))

    def packed(a):
        item = np.dtype(_COMPONENT[a["componentType"]]).itemsize * _WIDTH[a["type"]]
        bv = views[a["bufferView"]]
        start, stride = bv.get("byteOffset", 0) + a.get("byteOffset", 0), bv.get("byteStride") or item
        rows = np.ndarray((a["count"], item), np.uint8, buffer=blob, offset=start, strides=(stride, 1))
        return item, rows

    out, new_views, new_accessors, index, seen = bytearray(), [], [], {}, {}
    for i, a in enumerate(accessors):
        if known and i not in read:
            continue
        item, rows = packed(a)
        data = rows.tobytes()
        key = (a["componentType"], a["type"], a["count"], a.get("normalized", False), hashlib.sha1(data).digest())
        if key in seen:
            index[i] = seen[key]
            continue
        view = {"buffer": 0}
        if i in vertex and item % 4:  # a vertex attribute's elements start on 4-byte boundaries
            stride = item + (-item) % 4
            padded = np.zeros((a["count"], stride), np.uint8)
            padded[:, :item] = rows
            data, view["byteStride"] = padded.tobytes(), stride
        out += b"\0" * ((-len(out)) % 4)
        view.update({"byteOffset": len(out), "byteLength": len(data)})
        if "target" in views[a["bufferView"]]:
            view["target"] = views[a["bufferView"]]["target"]
        out += data
        new_views.append(view)
        new_accessors.append({**{k: v for k, v in a.items() if k != "byteOffset"}, "bufferView": len(new_views) - 1})
        seen[key] = index[i] = len(new_accessors) - 1
    for m in doc.get("meshes", []):
        for p in m.get("primitives", []):
            p["attributes"] = {k: index[v] for k, v in p.get("attributes", {}).items()}
            if "indices" in p:
                p["indices"] = index[p["indices"]]
            if p.get("targets"):
                p["targets"] = [{k: index[v] for k, v in t.items()} for t in p["targets"]]
    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = index[skin["inverseBindMatrices"]]
    for anim in doc.get("animations", []):
        for smp in anim.get("samplers", []):
            smp["input"], smp["output"] = index[smp["input"]], index[smp["output"]]
    doc["accessors"], doc["bufferViews"] = new_accessors, new_views
    doc["buffers"][0]["byteLength"] = len(out)
    return doc, bytes(out)


def share_images(doc, images):
    """(images, how many went): images with the same content made one, so a texture the converter wrote once per
    material goes up once. images: {uri: file}, as load gives it."""
    images = dict(images)
    imgs = doc.get("images", [])
    first, canon = {}, list(range(len(imgs)))
    for i, im in enumerate(imgs):
        if im.get("uri") in images:
            with open(images[im["uri"]], "rb") as f:
                canon[i] = first.setdefault(hashlib.sha1(f.read()).digest(), i)
    if all(c == i for i, c in enumerate(canon)):
        return images, 0
    used = sorted({canon[t["source"]] for t in doc.get("textures", []) if t.get("source") is not None})
    new = {old: i for i, old in enumerate(used)}
    for t in doc.get("textures", []):
        if t.get("source") is not None:
            t["source"] = new[canon[t["source"]]]
    gone = [imgs[i] for i in range(len(imgs)) if i not in new]
    doc["images"] = [imgs[i] for i in used]
    for im in gone:
        if im.get("uri") not in {k.get("uri") for k in doc["images"]}:
            images.pop(im.get("uri"), None)
    if not doc["images"]:
        del doc["images"]
    return images, len(gone)


def _triangles(doc, mesh):
    total, accessors = 0, doc.get("accessors", [])
    for p in doc["meshes"][mesh].get("primitives", []):
        if p.get("mode", 4) != 4:
            continue
        key = p["indices"] if "indices" in p else p["attributes"].get("POSITION")
        if key is not None and key < len(accessors):
            total += accessors[key]["count"] // 3
    return total


def _drop_doubles(doc):
    nodes, meshes = doc.get("nodes", []), doc.get("meshes", [])
    for n in nodes:
        if "mesh" not in n or any("material" in p for p in meshes[n["mesh"]].get("primitives", [])):
            continue
        kids = [nodes[c]["mesh"] for c in n.get("children", []) if "mesh" in nodes[c]]
        tris = _triangles(doc, n["mesh"])
        if kids and tris and sum(_triangles(doc, k) for k in kids) == tris:
            del n["mesh"]


def _colour_bare(doc, blob):
    materials = doc.setdefault("materials", [])
    made = {}

    def material(key, mat):
        if key not in made:
            materials.append(mat)
            made[key] = len(materials) - 1
        return made[key]

    for m in doc.get("meshes", []):
        for p in m.get("primitives", []):
            if "material" in p:
                continue
            colour = None
            if blob is not None and "COLOR_0" in p["attributes"]:
                c = read_accessor(doc, blob, p["attributes"]["COLOR_0"])[:, :3]
                if len(c) and np.ptp(c, axis=0).max() <= 1 / 255:
                    colour = tuple(round(float(v), 4) for v in c[0])
            if colour is None:
                p["material"] = material("default", json.loads(json.dumps(DEFAULT_MATERIAL)))
                continue
            del p["attributes"]["COLOR_0"]
            p["material"] = material(colour, {"name": "display_color", "pbrMetallicRoughness": {
                "baseColorFactor": [*colour, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9}})
    if not materials:
        del doc["materials"]


def _texcoords(mat):
    """{texture info's texCoord index} a material reads, anywhere in it."""
    found = set()

    def walk(v):
        if isinstance(v, dict):
            if "index" in v and ("texCoord" in v or set(v) <= {"index", "texCoord", "scale", "strength", "extensions"}):
                found.add(v.get("texCoord", 0))
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk({k: v for k, v in mat.items() if k != "name"})
    return found


def _without_textures(mat):
    def strip(v):
        if isinstance(v, dict):
            return {k: strip(x) for k, x in v.items() if not (isinstance(x, dict) and "index" in x
                                                                and k.lower().endswith("texture"))}
        return v
    out = strip(json.loads(json.dumps(mat)))
    out["name"] = f"{mat.get('name', 'material')}_untextured"
    return out


def _glow_as_colour(doc):
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        base = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        glow = mat.get("emissiveFactor", [0.0, 0.0, 0.0])
        if "baseColorTexture" in pbr or max(base[:3]) > 0.01 or max(glow) <= 0:
            continue
        top = max(1.0, max(glow))
        pbr["baseColorFactor"] = [g / top for g in glow] + [base[3] if len(base) > 3 else 1.0]
        if "emissiveTexture" in mat:
            pbr["baseColorTexture"] = dict(mat["emissiveTexture"])
        mat["pbrMetallicRoughness"] = pbr


def _untextured_without_uvs(doc):
    materials = doc.get("materials", [])
    made = {}
    for m in doc.get("meshes", []):
        for p in m.get("primitives", []):
            if "material" not in p:
                continue
            need = _texcoords(materials[p["material"]])
            if all(f"TEXCOORD_{i}" in p["attributes"] for i in need):
                continue
            if p["material"] not in made:
                materials.append(_without_textures(materials[p["material"]]))
                made[p["material"]] = len(materials) - 1
            p["material"] = made[p["material"]]


def _drop_lights(doc):
    ext = doc.get("extensions", {})
    ext.pop("KHR_lights_punctual", None)
    if "extensions" in doc and not ext:
        del doc["extensions"]
    for n in doc.get("nodes", []):
        if "KHR_lights_punctual" in n.get("extensions", {}):
            del n["extensions"]["KHR_lights_punctual"]
            if not n["extensions"]:
                del n["extensions"]
    for key in ("extensionsUsed", "extensionsRequired"):
        if "KHR_lights_punctual" in doc.get(key, []):
            doc[key].remove("KHR_lights_punctual")
            if not doc[key]:
                del doc[key]


def draws(doc):
    """Whether a model has anything to draw: a node with a mesh."""
    return any("mesh" in n for n in doc.get("nodes", []))
