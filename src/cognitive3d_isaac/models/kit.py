"""The part that needs Isaac Sim: NVIDIA's MDL distiller, Asset Converter (USD -> glTF) and USD-to-URDF exporter, run
on flattened USD files the builder wrote into its cache. Nothing else happens here, so a converter that fails or
changes between Isaac Sim versions only costs that model (it goes up as boxes).

    python -m cognitive3d_isaac.models.kit JOBS.json

starts Isaac Sim once with no window, runs every job, and writes JOBS.result.json. JOBS.json is a list of
{"usd": flat.usd, "gltf": out.gltf, "urdf": out.urdf or null, "root": prim path for the URDF exporter or null}.

Materials: the Asset Converter exports only the MDL materials in CONVERTER_READS (and UsdPreviewSurface), and
writes every other one white: Unreal-made ones (Isaac's warehouses), ready-made OmniPBR files, vMaterials, OmniSurface,
hand-written MDL. Before converting, each such material that something is drawn with is baked by NVIDIA's MDL
distiller (omni.mdl.distill_and_bake, from the Kit registry) into a UsdPreviewSurface with its own texture maps, which
the converter exports.

UDIM textures: the converter names them as `name.<UDIM>.png` and copies no tile, so after it each one
becomes an atlas and the UVs that read it are scaled onto it (udim.py).
"""
import json
import sys
import time
import traceback
from pathlib import Path

EXTENSIONS = ("omni.kit.asset_converter", "isaacsim.asset.exporter.urdf")
DISTILLER = "omni.mdl.distill_and_bake"
MAX_TEXTURE_PX = 1024  # a texture's longer side, at most: the warehouse's went up to 80 MB a file
# MDL files the Asset Converter exports (tested with Isaac Sim 6.2): it writes any other MDL material white, OmniSurface
# and OmniSurfaceLite included
CONVERTER_READS = ("OmniPBR", "OmniPBR_ClearCoat", "OmniPBR_Opacity", "OmniPBR_ClearCoat_Opacity", "OmniGlass", "pbr")


def to_bake(stage):
    """{what a material draws: [(material prim, [prims bound to it])]}: the materials the Asset Converter would write
    white, that something is drawn with. Copies of one material (the same MDL and input values: Isaac's warehouses
    give every mesh its own copy) share a key, so each is baked once. A material with a UsdPreviewSurface of its own
    isn't here: the converter exports that one."""
    from pxr import UsdShade

    bound = {}
    for prim in stage.Traverse():
        rel = UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel()
        for target in rel.GetTargets() if rel else ():
            bound.setdefault(target, []).append(prim)
    out = {}
    for path, prims in bound.items():
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdShade.Material):
            continue
        mat = UsdShade.Material(prim)
        own = mat.ComputeSurfaceSource()[0]
        if own and own.GetIdAttr().Get() == "UsdPreviewSurface":
            continue
        sh = mat.ComputeSurfaceSource("mdl")[0]
        src = sh.GetSourceAsset("mdl") if sh else None
        if not src or not src.path or Path(src.path.split("?")[0]).stem in CONVERTER_READS:
            continue
        inputs = tuple(sorted((i.GetBaseName(), str(i.GetConnectedSources()[0][0].source.GetPath())
                               if i.HasConnectedSource() else str(i.Get())) for i in sh.GetInputs()))
        out.setdefault((src.resolvedPath or src.path, sh.GetSourceAssetSubIdentifier("mdl"), inputs), []).append(
            (prim, prims))
    return out


def _named(names, most=5):
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _rename_maps(material, folder, stem):
    """The extension names every map mtl-<input>.jpg, and the converter copies textures into one folder by file name,
    so every baked material would draw with one map: each gets <stem>_<input>.jpg."""
    import os

    from pxr import Sdf, Usd, UsdShade

    layer = material.GetStage().GetRootLayer()
    for prim in Usd.PrimRange(material):
        sh = UsdShade.Shader(prim)
        if not sh or sh.GetIdAttr().Get() != "UsdUVTexture":
            continue
        file = sh.GetInput("file")
        old = Path(layer.ComputeAbsolutePath(file.Get().path))
        new = folder / f"{stem}_{old.stem.split('-', 1)[-1]}{old.suffix}"
        os.replace(old, new)
        file.Set(Sdf.AssetPath(str(new)))


def bake_materials(app, usd, px=MAX_TEXTURE_PX):
    """Bakes to_bake()'s materials in this flattened copy of ours, saved in place, with each map next to it in baked/.
    Each material is baked once; its copies' prims are bound to the baked one. -> {"baked": n, "notes": [why some
    are drawn white]}. The stage is opened in Isaac Sim (the distiller works on the renderer's materials) only when
    something needs baking."""
    import asyncio

    from pxr import Usd, UsdShade

    groups = to_bake(Usd.Stage.Open(str(usd)))
    if not groups:
        return {"baked": 0, "notes": []}
    import carb.settings
    import omni.kit.app

    if not omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(DISTILLER, True):
        names = sorted({members[0][0].GetName() for members in groups.values()})
        return {"baked": 0, "notes": [f"NVIDIA's MDL distiller ({DISTILLER}) didn't load, so {len(names)} materials "
                                      f"are drawn white: {_named(names)}"]}
    import omni.mdl.distill_and_bake as distill
    import omni.usd

    settings = carb.settings.get_settings()
    for key in ("/rtx/materialDb/syncLoads", "/rtx/hydra/materialSyncLoads", "/omni.kit.plugin/syncUsdLoads"):
        settings.set(key, True)  # the renderer has every material once the stage is open
    ctx = omni.usd.get_context()
    ctx.open_stage(str(usd))
    while ctx.get_stage_loading_status()[2] > 0:
        app.update()
    app.update()
    stage = ctx.get_stage()
    folder = Path(usd).parent / "baked"
    loop = asyncio.get_event_loop()
    baked, failed = 0, []
    for n, members in enumerate(to_bake(stage).values()):
        (first, _), copies = members[0], members[1:]
        mat = UsdShade.Material(first)
        if not mat.GetOutput("mdl:surface"):  # the distiller reads the mdl output; some materials have only surface
            sh, name, _ = mat.ComputeSurfaceSource("mdl")
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), name)
        out = folder / f"{n:04d}"
        out.mkdir(parents=True)
        try:
            ok = loop.run_until_complete(distill.MdlDistillAndBake(first, ouput_folder=str(out),
                                                                   ouput_resolution=px).distill_async())
            if ok:
                _rename_maps(first, folder, f"{first.GetName()}_{n}")
        except Exception:  # noqa: BLE001 - that material stays as it was: white
            ok = False
        if not ok:
            failed.append(first.GetName())
            continue
        baked += 1
        for _, prims in copies:
            for prim in prims:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    stage.GetRootLayer().Save()
    ctx.close_stage()
    notes = [f"NVIDIA's MDL distiller couldn't bake {len(failed)} materials, so they are drawn white: "
             f"{_named(sorted(set(failed)))}"] if failed else []
    return {"baked": baked, "notes": notes}


def fit_textures(gltf, max_px=MAX_TEXTURE_PX):
    """The glTF's textures at most max_px on their longer side, and PNG or JPEG only: browsers can't read the TGA files
    the converter copies over. -> how many changed."""
    from PIL import Image

    gltf = Path(gltf)
    doc = json.loads(gltf.read_text())
    changed = 0
    for image in doc.get("images", []):
        uri = image.get("uri")
        if not uri or uri.startswith("data:"):
            continue
        f = next((c for c in (gltf.parent / uri, gltf.parent / "textures" / Path(uri).name) if c.is_file()), None)
        if f is None:
            continue
        with Image.open(f) as img:
            fmt = img.format
            if fmt in ("PNG", "JPEG") and max(img.size) <= max_px:
                continue
            img.load()
            if img.mode.startswith("I"):  # 16-bit grey
                img = img.point(lambda v: v / 256).convert("L")
            elif img.mode not in ("RGB", "RGBA", "L", "LA"):
                img = img.convert("RGBA" if "A" in img.getbands() or img.mode == "P" else "RGB")
            if max(img.size) > max_px:
                img.thumbnail((max_px, max_px), Image.LANCZOS)
            out = f if fmt in ("PNG", "JPEG") else f.with_suffix(".png")
            if fmt == "JPEG":
                img.save(out, "JPEG", quality=90)
            else:
                img.save(out, "PNG", optimize=True)
        if out != f:
            f.unlink()
            image["uri"] = str(Path(uri).with_suffix(".png"))
            image.pop("mimeType", None)
        changed += 1
    if changed:
        gltf.write_text(json.dumps(doc))
    return changed


def enable():
    import omni.kit.app

    mgr = omni.kit.app.get_app().get_extension_manager()
    for ext in EXTENSIONS:
        mgr.set_extension_enabled_immediate(ext, True)


async def to_gltf(usd, gltf):
    import omni.kit.asset_converter as ac

    ctx = ac.AssetConverterContext()
    ctx.export_separate_gltf = True  # a .gltf with a .bin, images as files
    ctx.embed_textures = False
    Path(gltf).parent.mkdir(parents=True, exist_ok=True)
    task = ac.get_instance().create_converter_task(str(usd), str(gltf), None, ctx)
    if not await task.wait_until_finished():
        raise RuntimeError(f"Asset Converter: {task.get_error_message() or task.get_status()}")
    if not Path(gltf).is_file():
        raise RuntimeError("Asset Converter reported success but wrote no glTF")


def to_urdf(usd, urdf, root):
    from isaacsim.asset.exporter.urdf import UsdToUrdfConverter

    Path(urdf).parent.mkdir(parents=True, exist_ok=True)
    # root: the asset prim, not its articulation root (ANYmal's links are siblings of base)
    UsdToUrdfConverter(str(usd), root_prim_path=root, mesh_dir_name="meshes", mesh_path_prefix="./").convert(str(urdf))


def run_job(app, job, progress=None):
    """One job: materials baked, then converted, textures fitted, the URDF exported. progress: a file that gets a line
    as the job ends, so the builder can say how far it is."""
    import asyncio

    t0, res = time.time(), {"ok": True}
    try:
        try:
            res.update(bake_materials(app, job["usd"]))
        except Exception as e:  # noqa: BLE001 - the model still converts, with those materials white
            res["notes"] = [f"materials weren't baked ({type(e).__name__}: {e}), so some may be drawn white"]
        asyncio.get_event_loop().run_until_complete(to_gltf(job["usd"], job["gltf"]))
        from cognitive3d_isaac.models import udim

        if udim.has_udim(job["gltf"]):  # the converter copies no tile of a UDIM texture
            res["udim_atlases"], more = udim.resolve(job["gltf"], udim.udim_sources(job["usd"]), MAX_TEXTURE_PX)
            res["notes"] = res.get("notes", []) + more
        res["textures"] = fit_textures(job["gltf"])
        if job.get("urdf"):
            to_urdf(job["usd"], job["urdf"], job["root"])
    except Exception as e:  # noqa: BLE001 - reported per job; the builder falls back to boxes
        res = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    res["seconds"] = round(time.time() - t0, 2)
    if progress is not None:
        with open(progress, "a") as f:
            f.write("1\n")
    return res


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    jobs_path = Path(argv[0])
    jobs = json.loads(jobs_path.read_text())
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        enable()
        results = [run_job(app, job, jobs_path.with_suffix(".progress")) for job in jobs]
        jobs_path.with_suffix(".result.json").write_text(json.dumps(results, indent=1))
    finally:
        app.close()  # exits the process


if __name__ == "__main__":
    main()
