"""Scene, robot and object models for C3D, built from USD.

    from cognitive3d_isaac.models.build import build
    from cognitive3d_isaac.models.upload import scene_key, upload
    models = build(recording, mode="full")   # the scene, then one model per robot and object
    upload(models, account.load(record).c3d(), record, scene_key(recording))

  stages.py  the USD each model is built from (no Isaac Sim needed; Isaac Lab's spawners for Isaac Lab tasks)
  kit.py     NVIDIA's Asset Converter and URDF exporter, in Isaac Sim (a child process started once per batch)
  udim.py    UDIM textures as atlases, after the converter (it copies no tile of one)
  rig.py     the rig step: the converter's glTF arranged into Session Replay's node tree
  boxes.py   boxes from USD alone: the `boxes` setting, and the fallback when a converter fails
  build.py   what to build, the cache, and the steps in order
  upload.py  the scene version first, then each model into it, once

This file imports nothing: `python -m cognitive3d_isaac.models.kit` runs it before Isaac Sim starts, and USD loaded
before Isaac Sim's own makes Isaac Sim crash on start (undefined pxr symbols).
"""
