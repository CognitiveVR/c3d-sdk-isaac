"""UDIM textures in a converted glTF: one atlas image each, and the UVs that read them scaled onto it.

A UDIM texture is one image per UV tile, `name.<UDIM>.png` standing for name.1001.png, name.1002.png, ...: tile 1001+k
covers u in [k % 10, k % 10 + 1) and v in [k // 10, k // 10 + 1). Isaac's warehouse props (forklifts, crates, the
iw_hub AMR) are textured this way. glTF has no UDIM, and NVIDIA's Asset Converter writes the `<UDIM>` name as is
without copying any tile, so those materials had no image and the whole scene went up as boxes.

Here, after the converter: a material that reads a UDIM image on a texCoord gets, for each texture it reads there, an
atlas of C x R cells laid out as its tiles are (a plain image repeated in every cell, as glTF's REPEAT would draw it),
and each primitive drawn with it gets that texCoord scaled onto the atlas: u / C, and v by R about the top (glTF's v
runs down: v_gltf = 1 - v_usd). Both are new entries, so a texture, an image or UVs another material reads stay as
they were. An atlas is at most max_px on its longer side.

    if has_udim(gltf_path):
        made, notes = resolve(gltf_path, udim_sources(usd_path), max_px)
"""
import json
import re
from pathlib import Path

import numpy as np

UDIM = "<UDIM>"
_TILE = re.compile(r"\d{4}")


def udim_sources(usd):
    """{file name with <UDIM>: its path pattern} of every UDIM asset path in a flattened USD file (one layer)."""
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(usd))
    out = {}
    if layer is None:
        return out

    def visit(path):
        if not path.IsPropertyPath():
            return
        spec = layer.GetAttributeAtPath(path)
        if spec is None or not spec.HasDefaultValue():
            return
        value = spec.default
        for a in (value if isinstance(value, (list, tuple, Sdf.AssetPathArray)) else [value]):
            if isinstance(a, Sdf.AssetPath) and UDIM in a.path:
                out.setdefault(Path(a.path).name, layer.ComputeAbsolutePath(a.path))

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return out


def tiles(pattern):
    """{tile number: file} of a UDIM path pattern, as it is on disk."""
    p = Path(pattern)
    head, _, tail = p.name.partition(UDIM)
    out = {}
    if p.parent.is_dir():
        for f in p.parent.iterdir():
            mid = f.name[len(head):len(f.name) - len(tail)] if f.name.startswith(head) and f.name.endswith(tail) else ""
            if _TILE.fullmatch(mid) and 1001 <= int(mid) <= 1999 and f.is_file():
                out[int(mid)] = f
    return out


def cell(tile):
    """(column, row) of a UDIM tile."""
    return (tile - 1001) % 10, (tile - 1001) // 10


def _image_file(gltf_dir, uri):
    return next((c for c in (gltf_dir / uri, gltf_dir / "textures" / Path(uri).name) if c.is_file()), None)


def _rgb(img):
    if img.mode.startswith("I"):  # 16-bit grey
        img = img.point(lambda v: v / 256).convert("L")
    return img.convert("RGBA" if "A" in img.getbands() or img.mode == "P" else "RGB")


def atlas(cells, cols, rows, max_px, out):
    """Writes an atlas of cols x rows cells, {(column, row): image file}, row 0 at the bottom, at most max_px on its
    longer side, to `out` (PNG). An empty cell stays black."""
    from PIL import Image

    imgs = {}
    for at, f in cells.items():
        with Image.open(f) as im:
            imgs[at] = _rgb(im)
    w0, h0 = next(iter(imgs.values())).size
    scale = min(1.0, max_px / (cols * w0), max_px / (rows * h0))
    w, h = max(1, int(w0 * scale)), max(1, int(h0 * scale))
    mode = "RGBA" if any(im.mode == "RGBA" for im in imgs.values()) else "RGB"
    sheet = Image.new(mode, (cols * w, rows * h))
    for (c, r), im in imgs.items():
        sheet.paste(im.convert(mode).resize((w, h), Image.LANCZOS), (c * w, (rows - 1 - r) * h))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "PNG", optimize=True)
    return out


def _append(doc, blob, values):
    """New float32 VEC2 accessor for `values` at the end of the one buffer -> (accessor index, blob)."""
    pad = (-len(blob)) % 4
    data = np.ascontiguousarray(values, dtype=np.float32).tobytes()
    blob = blob + b"\0" * pad
    doc.setdefault("bufferViews", []).append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data),
                                             "target": 34962})
    doc.setdefault("accessors", []).append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126,
                                           "count": len(values), "type": "VEC2"})
    blob += data
    doc["buffers"][0]["byteLength"] = len(blob)
    return len(doc["accessors"]) - 1, blob


def resolve_doc(doc, blob, gltf_dir, sources, max_px):
    """resolve() on a loaded glTF -> (blob, atlases made, notes on UDIM textures with no tiles); doc is changed in
    place, atlases written under gltf_dir/textures."""
    from .gltf import drop_images, read_accessor, texture_infos

    gltf_dir = Path(gltf_dir)
    images, textures = doc.get("images", []), doc.get("textures", [])
    udim, notes, missing = {}, [], []
    for i, im in enumerate(images):
        uri = im.get("uri") or ""
        if UDIM not in uri:
            continue
        pattern = sources.get(Path(uri).name)
        found = tiles(pattern) if pattern else {}
        if found:
            udim[i] = found
        else:
            missing.append(Path(uri).name)
    if missing:
        notes.append(f"no tiles found for {len(missing)} UDIM texture(s): {', '.join(sorted(missing)[:5])}")
    if not udim:
        return blob, 0, notes

    def image_of(info):
        t = info["index"]
        return textures[t].get("source") if t < len(textures) else None

    grids = {}  # material index -> ((cols, rows), {texCoord})
    for m, mat in enumerate(doc.get("materials", [])):
        infos = [x for x in texture_infos(mat) if image_of(x) in udim]
        if not infos:
            continue
        cells = [cell(t) for x in infos for t in udim[image_of(x)]]
        grids[m] = ((max(c for c, _ in cells) + 1, max(r for _, r in cells) + 1), {x.get("texCoord", 0) for x in infos})

    made_tex, made_img, made_uv, done = {}, {}, {}, 0  # textures by (texture, grid); atlases by (image, grid)
    for m, ((cols, rows), coords) in grids.items():
        for info in texture_infos(doc["materials"][m]):
            if info.get("texCoord", 0) not in coords:
                continue
            key = (info["index"], cols, rows)
            src = image_of(info)
            if (cols, rows) == (1, 1) and src not in udim:  # one tile: the UVs stay, so a plain map does too
                continue
            if key not in made_tex and (src, cols, rows) in made_img:  # another copy of a material: its atlas is made
                textures.append({**textures[info["index"]], "source": made_img[(src, cols, rows)]})
                made_tex[key] = len(textures) - 1
            if key not in made_tex:
                if src in udim:
                    cells = {cell(t): f for t, f in udim[src].items()}
                    name = Path(images[src]["uri"]).name.replace(UDIM, f"udim{cols}x{rows}")
                else:
                    f = _image_file(gltf_dir, images[src]["uri"]) if src is not None and images[src].get("uri") else None
                    if f is None:
                        made_tex[key] = info["index"]  # nothing to tile: left for the loader to drop
                        continue
                    cells = {(c, r): f for c in range(cols) for r in range(rows)}
                    name = f"{Path(f).stem}.tiled{cols}x{rows}.png"
                name = str(Path(name).with_suffix(".png"))
                atlas(cells, cols, rows, max_px, gltf_dir / "textures" / name)
                images.append({"uri": name, "name": name})  # bare, in textures/, as the converter writes them
                made_img[(src, cols, rows)] = len(images) - 1
                textures.append({**textures[info["index"]], "source": len(images) - 1})
                made_tex[key] = len(textures) - 1
                done += 1
            info["index"] = made_tex[key]
        if (cols, rows) == (1, 1):
            continue
        for mesh in doc.get("meshes", []):
            for p in mesh.get("primitives", []):
                if p.get("material") != m:
                    continue
                for tc in coords:
                    a = p.get("attributes", {}).get(f"TEXCOORD_{tc}")
                    if a is None:
                        continue
                    if (a, cols, rows) not in made_uv:
                        uv = read_accessor(doc, blob, a)
                        uv = np.stack([uv[:, 0] / cols, 1.0 - (1.0 - uv[:, 1]) / rows], axis=1)
                        made_uv[(a, cols, rows)], blob = _append(doc, blob, uv)
                    p["attributes"][f"TEXCOORD_{tc}"] = made_uv[(a, cols, rows)]
    doc["images"], doc["textures"] = images, textures
    drop_images(doc, {images[i]["uri"] for i in udim})  # every map of them now reads an atlas
    return blob, done, notes


def has_udim(gltf_path):
    return any(UDIM in (im.get("uri") or "") for im in json.loads(Path(gltf_path).read_text()).get("images", []))


def resolve(gltf_path, sources, max_px):
    """The converter's glTF (one .bin) with its UDIM textures as atlases, saved in place. -> (atlases made, notes)."""
    gltf_path = Path(gltf_path)
    doc = json.loads(gltf_path.read_text())
    bin_path = gltf_path.parent / doc["buffers"][0]["uri"]
    blob, done, notes = resolve_doc(doc, bin_path.read_bytes(), gltf_path.parent, sources, max_px)
    bin_path.write_bytes(blob)
    gltf_path.write_text(json.dumps(doc))
    return done, notes
