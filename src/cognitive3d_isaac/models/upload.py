"""Models to C3D, each once: the scene version first, then each robot and object model into it.

C3D keeps models under a scene version (`POST /v0/objects/<scene>/<mesh>?version=`), so a new scene version gets
its models again. One C3D scene per task (Isaac Lab) or snapshot folder (Episode Recorder); a scene whose content
changes gets a new version. A small SQLite record keeps scene ids, which content each version holds and what was
sent; when it has no scene id, the scene is found by name in the project.

Content this record hasn't sent may be in C3D already, from another computer or a lost record: each scene's
glTF carries its content name (gltf.marked), so the scene's newest versions (at most LOOK) are read for it and the
first that holds it is used, with no new version. Its robot and object models are checked there before any is sent.
A version made before the marker never matches.
"""
import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from ..c3d import C3D, UploadError  # noqa: F401  (models' callers import them from here)
from ..state import Record, default_record  # noqa: F401


def scene_key(recording):
    if recording.recorder == "isaaclab":
        return f"isaaclab:{recording.models['task']}"
    return f"episode_recorder:{Path(recording.models['stage']).resolve().parent}"


def scene_of(recording):
    """(the C3D scene's name, the stage snapshot or None): the scene the panel lists the file under."""
    if recording.recorder == "isaaclab":
        return recording.models["task"], None
    stage = Path(recording.models["stage"])
    return stage.parent.name or stage.stem, str(stage)


LOOK = 20  # newest versions read for a content name
SENDS_AT_ONCE = 4  # models sent at a time: each waits about a second on Cognitive3D's answer


def held_version(c3d, scene_id, content):
    """(version number, version id) of the scene's newest version whose glTF carries this content name, or None."""
    from .gltf import mark_of

    if not getattr(c3d, "can_read", False):
        return None  # reading versions' files needs the read key (uploads have it; models-only callers may not)
    s = c3d.scene(scene_id)
    for v in sorted((s or {}).get("versions") or [], key=lambda v: -int(v["versionNumber"]))[:LOOK]:
        raw = c3d.version_file(v["id"], "scene/scene.gltf")
        if raw is not None and mark_of(raw) == content:
            return int(v["versionNumber"]), v["id"]
    return None


def upload(models, c3d, record, key, log=print, into=None, progress=None):
    """models: build()'s list (the scene first). -> {"scene_id", "version", "version_id", "sent": [names]}.
    into: the scene version ({"scene_id", "version", "version_id"}) the file's sessions in C3D are in (known.py). Those
    sessions went after its models, so nothing is sent: the record notes the version holds them."""
    scene, others = models[0], models[1:]
    assert scene.kind == "scene"
    name = json.loads((scene.dir / "settings.json").read_text())["sceneName"]
    sent = []
    if into:
        sid, version, vid = into["scene_id"], int(into["version"]), into["version_id"]
        record.put_scene(key, sid, name)
        record.put_version(sid, scene.name, version, vid)
        for m in others:
            record.put_sent(sid, version, m.name)
        log(f"models: already in Cognitive3D (scene {name} version {version})")
        return {"scene_id": sid, "version": version, "version_id": vid, "sent": sent}
    sid = record.scene_id(key) or c3d.find_scene(name)
    found = None
    if sid is None:
        sid = c3d.create_scene(scene.paths, name)
        version, vid = c3d.latest_version(sid)
        sent.append(scene.name)
        log(f"models: scene {name} created ({scene.name})")
    else:
        known = record.version(sid, scene.name)
        found = None if known else held_version(c3d, sid, scene.name)
        if known or found:
            version, vid = known or found
            if found:
                log(f"models: scene {name} version {version} holds this content already ({scene.name})")
        else:
            c3d.new_version(sid, scene.paths)
            version, vid = c3d.latest_version(sid)
            sent.append(scene.name)
            log(f"models: scene {name} version {version} ({scene.name})")
    record.put_scene(key, sid, name)
    record.put_version(sid, scene.name, version, vid)
    todo = [m for m in others if m.files and m.mode != "off" and m.drawn and not record.sent(sid, version, m.name)]

    def send(m):  # in a thread of its own: Cognitive3D's answer, not the bandwidth, takes most of a model's second
        if found and c3d.version_file(vid, f"objects/{m.name}/{m.name}.gltf") is not None:
            return m, False  # sent by whoever made the version
        c3d.upload_model(sid, version, m.name, m.paths)
        return m, True

    if progress is not None and todo:  # how many models are going, for the panel
        progress(0, len(todo))
    def landed(f):  # the record and the log on this thread, one model at a time
        m, uploaded = f.result()
        record.put_sent(sid, version, m.name)
        if uploaded:
            sent.append(m.name)
            log(f"models: {m.name} sent to {name} version {version}")

    done, waiting, queue = 0, set(), iter(todo)
    with ThreadPoolExecutor(SENDS_AT_ONCE) as pool:
        try:
            while True:
                while len(waiting) < SENDS_AT_ONCE and (m := next(queue, None)) is not None:
                    waiting.add(pool.submit(send, m))
                if not waiting:
                    break
                finished, waiting = wait(waiting, return_when=FIRST_COMPLETED)
                for f in finished:
                    landed(f)
                    done += 1
                if progress is not None:
                    progress(done, len(todo))  # may raise: the upload was stopped
        except BaseException:
            for f in waiting:  # not started: dropped; started: they finish, and are recorded so none goes twice
                if not f.cancel():
                    try:
                        landed(f)
                    except Exception:  # noqa: BLE001 - the first error is the one raised
                        pass
            raise
    return {"scene_id": sid, "version": version, "version_id": vid, "sent": sent}
