"""The replay recipe: what the importer needs, beyond the pose stream, to rebuild an episode as the file it came from,
sent as the session's freeform JSON (`POST /v0/freeformJson/{sceneId}?version=`, data key).

Cognitive3D merges a session's freeform parts by part number: top-level arrays are concatenated, any other key keeps the
last part's value. So every part carries `sessionid`, `part`, `isaac_recipe_version` and one array, `isaac_recipe`, of
entries:
  {"path": "env_args", "value": <JSON>}
  {"path": "actions", "dtype": "<f4", "shape": [rows, ...], "offset": first row, "b64": <little-endian bytes>}
Arrays go as bytes, so they come back bit-exact, and are cut by rows so a part stays under 1 MiB (Cognitive3D's message
limit). Every array is a dataset of the episode's group, at its path in it. The keys Session Replay reads from
FREEFORM_JSON as rigging, `manifest` and `data`, are never used.

C3D keeps a session's parts per scene version and part number: a re-send into the same version overwrites them, and one
into another version adds a copy. `read` keeps one copy of each entry.

Version 2 adds what a rebuild needs beyond the pose stream:
  * `t0_us`: the time of the episode's sample 0 in the pose stream, so each sample finds its step;
  * `kinematics`: the scene version the pose went to, every object with its manifest id, and each robot's rig as its
    pose was encoded (each link's joint, type, axis, `pre` and `post`) with its joints in the file's column order and
    their limits; for Episode Recorder robots also the snapshot's joint frames (readers/episode_recorder.py
    kinematics());
  * Episode Recorder: the episode's time track, bit-exact, and every dataset's dtype, shape and attributes (`layout`).

Version 3 keeps every dataset of an Isaac Lab episode but its poses (in the pose stream) and its camera images (sent as
video when they're a camera's colour images), so `obs`, `processed_actions` and states the pose stream has no place for
come back exact; `left_out` names each dataset it doesn't keep, and why. Recipe `basic` still drops the velocities.
"""
import base64
import json
import math

import numpy as np

VERSION = 3
PART_CAP = 900_000  # bytes of JSON per part: under 1 MiB with room for the envelope
MODES = ("basic", "full")


def _json(v):
    """A value JSON (and Cognitive3D's JSON parser) takes as is: numpy to Python, non-finite floats as text."""
    if isinstance(v, dict):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json(v.tolist())
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else repr(f)
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return v


def kinematics(episode, rigs, manifest_ids, scene_version_id=None):
    """rigs: {object id: rig}; manifest_ids: {object id: its manifest id in the pose stream}; scene_version_id: the
    scene version the pose went to, in the same entry as the rigs it was encoded with: a session id sent again into
    another scene version keeps the other version's blocks, encoded with that send's rigs."""
    out = {"objects": [{"id": o.id, "name": o.name, "kind": o.kind, "manifest_id": manifest_ids.get(o.id)}
                       for o in episode.objects], "robots": {},
           "scene_version_id": None if scene_version_id is None else int(scene_version_id)}
    for o in episode.objects:
        if o.kind == "robot" and rigs.get(o.id) is not None:
            rig = rigs[o.id]
            out["robots"][o.id] = {"rig": {"root": rig["root"], "links": rig["links"]},
                                   "joints": [{"name": j.name, "kind": j.kind, "lower": j.lower, "upper": j.upper}
                                              for j in o.joints]}
    return out


def contents(recording, episode, mode="basic", *, rigs=None, manifest_ids=None, t0_us=None, scene_version_id=None):
    """{path: JSON value or ndarray}: what the recipe holds for one episode. rigs, manifest_ids, t0_us and
    scene_version_id: how its pose was sent (session.build)."""
    if mode not in MODES:
        raise ValueError(f"recipe must be one of {MODES}, not {mode}")
    f, r = recording.facts, episode.replay
    out = {"recorder": recording.recorder, "episode": {"key": episode.key, "index": episode.index},
           "t0_us": None if t0_us is None else int(t0_us),
           "kinematics": kinematics(episode, rigs or {}, manifest_ids or {}, scene_version_id)}
    if recording.recorder == "isaaclab":
        out["env_args"] = r["env_args"]
        out["episode"]["attrs"] = r["attrs"]
        out["facts"] = {k: f.get(k) for k in ("format_version", "task", "step_s", "sim_dt", "decimation", "num_envs",
                                              "physics")}
        out["joint_names"] = {o.id: [j.name for j in o.joints] for o in episode.objects if o.kind == "robot"}
        out.update({k: np.asarray(v) for k, v in r["datasets"].items() if mode == "full" or k not in r["velocities"]})
        out["left_out"] = r["left_out"]
    else:
        out["recorder_manifest"] = r.get("manifest")
        out["episode"]["attrs"] = r.get("episode_attrs")
        out["facts"] = {k: v for k, v in f.items() if k != "episode_times"}
        out["layout"] = r.get("layout")
        snap = r.get("kinematics") or {}
        out["kinematics"]["local_parents"] = snap.get("local_parents", {})
        out["kinematics"]["held"] = snap.get("held", {})
        for k, robot in out["kinematics"]["robots"].items():
            robot["tree"] = snap.get("robots", {}).get(k)
        out.update({k: np.asarray(v) for k, v in (r.get("time") or {}).items()})
    return out


def _entries(items, cap):
    for path, v in items.items():
        if not isinstance(v, np.ndarray):
            yield {"path": path, "value": _json(v)}
            continue
        a = np.ascontiguousarray(v, dtype=v.dtype.newbyteorder("<"))
        if a.ndim == 0:
            a = a.reshape(1)
        row = max(a[0:1].nbytes, 1)
        rows = max(1, int(cap * 3 // 4 // row) - 1)  # base64 grows by 4/3
        for lo in range(0, max(len(a), 1), rows):
            chunk = a[lo:lo + rows]
            yield {"path": path, "dtype": a.dtype.str, "shape": list(chunk.shape), "offset": lo,
                   "b64": base64.b64encode(chunk.tobytes()).decode()}


def parts(items, session_id, cap=PART_CAP):
    """{path: value} -> freeform JSON parts (dicts), each under `cap` bytes once serialized."""
    out, current, size = [], [], 0
    for e in _entries(items, cap - 1000):
        n = len(json.dumps(e)) + 2
        if current and size + n > cap - 200:
            out.append(current)
            current, size = [], 0
        current.append(e)
        size += n
    if current:
        out.append(current)
    return [{"sessionid": session_id, "part": k, "isaac_recipe_version": VERSION, "isaac_recipe": es}
            for k, es in enumerate(out, start=1)]


def merge(parts_):
    """What Cognitive3D returns for these parts, for tests and the importer."""
    out = {}
    for p in sorted(parts_, key=lambda p: p.get("part", 1)):
        for k, v in p.items():
            if isinstance(v, list):
                if not isinstance(out.get(k), list):
                    out[k] = []
                out[k].extend(v)
            else:
                out[k] = v
    return out


def read(merged):
    """A merged recipe -> {path: JSON value or ndarray}. A part C3D holds twice (a re-send) counts once."""
    values, chunks = {}, {}
    for e in merged.get("isaac_recipe", []):
        if "b64" in e:
            chunks.setdefault(e["path"], {})[e["offset"]] = e
        else:
            values[e["path"]] = e["value"]
    for path, cs in chunks.items():
        values[path] = np.concatenate([
            np.frombuffer(base64.b64decode(e["b64"]), dtype=np.dtype(e["dtype"])).reshape(e["shape"])
            for _, e in sorted(cs.items())])
    return values
