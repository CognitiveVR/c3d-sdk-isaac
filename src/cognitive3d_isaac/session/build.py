"""One episode -> its C3D session: id, name, times, properties, the events part, the pose parts and the recipe parts.

    starts, shift = layout(recording, anchor_us=..., now_us=...)     # once per file; the record keeps both by content
    for ep in recording.episodes():
        s = session(recording, ep, models, scene, file_hash, starts[ep.key], shift_us=shift, name=...)

One episode is one session however long, as in C3D's ROS SDK: Session Replay reads the stored pose blocks, which have
no sample cap (only C3D's POSE json stops at 1,000,000 samples). A session is named as the ROS SDK names one
(`ApplySessionIdentity`): the name given, otherwise the session id.

Times: an Episode Recorder episode starts at its `started_at`; Isaac Lab episodes sit back to back, the last one's last
sample at the anchor (the file's last change). A file whose episodes started more than 62 days ago is shifted
to end now, since Cognitive3D drops older sessions, and each session keeps its real start in `isaac.recorded_at`. The
anchor and the shift are inputs, not read from the clock here, so the same file always gets the same session ids; each
session carries both as text properties, which is how another computer finds them (known.py).

Events: `c3d.sessionStart` first, as the ROS 2 SDK's sessions open; then, as it records a goal (c3d-ros2
`objective_tracker.cpp`, `docs/WIRE.md`), `isaac.episode.started` and `isaac.episode.succeeded`, `.aborted` or
`.outcome_unknown`, each with `status`, `duration_s` and (the end) `previous_status`; `c3d.sessionEnd` last, its Reason
`completed`, `aborted` or `outcome_unknown`. Session Replay pairs the episode's two into one interval with that outcome
(its `generic` rule; `outcome_unknown` closes at start + duration_s). An episode with no pose puts its events at the
origin with `c3d.position_unknown`. When the reader left a terrain out, `isaac.terrain_unavailable` follows
`c3d.sessionStart`, with `terrain` (the scene entity) and `reason`, as the ROS 2 SDK says at the first pose that the
frame it wanted isn't there (`robot.reference_frame_unavailable`, pose_sampler.cpp), so a viewer knows why the robot
walks on nothing.

Cameras: an Isaac Lab episode with camera images also gets its cameras' chunks (session/camera.py), read from their
encoding (video.py) as they're sent, and properties saying which cameras and how each is encoded.

Identity, where the platform reads it the same for every SDK: `c3d.version` and `c3d.app.version` the plugin's version,
`c3d.app.name` `cognitive3d_isaac`, `c3d.app.sdktype` `isaac`, `c3d.app.engine` IsaacLab or IsaacSim with its release in
`c3d.app.engine.version`. Where the uses differ it stays the plugin's own: the session id (repeatable from the
recording, recording_key()), no participant or device OS, and `c3d.sessiontag.robotics` and `c3d.session_tag.junk`
false, since Session Replay knows a robot only by the ROS engine or that tag, and Cognitive3D marks a session with no
gaze junk.
"""
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from .. import __version__, video
from ..models.rig import local_poses
from ..pose import parts as pose_parts
from ..pose.blocks import ObjectTrack, encode_object
from ..state import file_sha256  # noqa: F401  (callers take it from here too)
from . import camera as CAM, events as E, recipe as RC, wire as W

# Identity as the ROS 2 SDK records it (c3d-ros2 docs/data-format.md "Session properties", identity.cpp): c3d.version
# and c3d.app.version are the SDK's version, plain; the engine's release goes in c3d.app.engine.version
SDK_VERSION = __version__
APP_NAME = "cognitive3d_isaac"
SDK_TYPE = "isaac"
NAME_MAX_BYTES = 128  # Cognitive3D stores a session name cut to 128 bytes
STALE_US = 62 * 86_400 * 1_000_000
ENGINE = {"isaaclab": "IsaacLab", "episode_recorder": "IsaacSim"}
# c3d.sessionEnd's Reason, a plain word as the ROS 2 SDK records one (c3d-ros2 docs/sessions.md "Ending a session":
# completed, aborted, ...); an episode whose outcome isn't known isn't claimed as completed
END_REASON = {"succeeded": "completed", "aborted": "aborted", "outcome_unknown": "outcome_unknown"}


class SessionError(ValueError):
    pass


@dataclass
class Session:
    id: str
    device: str
    name: str
    episode: str  # the episode's key in the file
    start_ms: int
    end_ms: int
    properties: dict
    events_part: bytes
    pose_parts: list
    recipe_parts: list  # freeform JSON parts (dicts)
    samples: int  # pose samples (objects x samples) sent
    notes: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)  # pose samples sent per object (manifest id), for the readback
    cameras: object = None  # () -> the camera chunks, packed, one at a time; None when it has no cameras

    def camera_chunks(self):
        """A generator of the camera chunks: none for a session with no cameras."""
        return self.cameras() if self.cameras is not None else (body for body in ())


def session_name(text):
    """A session name as given: trimmed, None when empty. Raises ValueError over NAME_MAX_BYTES."""
    text = (text or "").strip()
    if len(text.encode()) > NAME_MAX_BYTES:
        raise ValueError(f"a session name is at most {NAME_MAX_BYTES} bytes (this one is {len(text.encode())})")
    return text or None


def device_id(key):
    return f"isaac-{key[:12]}"


def recording_key(recording, file_hash):
    """What the file's session ids, and its sessions' c3d.isaac.recording (known.py), are built from. An Episode
    Recorder file's own identity, set at Open Session and never changed (its session_id and created_at): an episode
    keeps its session id however the file changes after, so it isn't sent twice. Otherwise the file's content
    hash: an Isaac Lab file's episode times hang on its last change."""
    f = recording.facts
    if recording.recorder == "episode_recorder" and f.get("session_id") and f.get("created_at"):
        return hashlib.sha256(f"{f['session_id']}\n{f['created_at']}".encode()).hexdigest()
    return file_hash


def app_version(recorder):
    """The Isaac Sim or Isaac Lab release this Python has (Isaac Lab's, not its isaaclab package's own number): the
    session's c3d.app.engine.version."""
    from .. import versions

    if recorder == "isaaclab":
        release, package = versions.isaac_lab()
        return release or (f"isaaclab {package}" if package else "unknown")
    return versions.isaac_sim() or "unknown"


def layout(recording, anchor_us=None, now_us=None):
    """-> ({episode key: start, epoch µs}, shift µs). Isaac Lab files need `anchor_us`."""
    f = recording.facts
    if recording.recorder == "episode_recorder":
        times = f["episode_times"]
        starts = {k: times[k][0] for k in recording.keys}
        ends = [e if e is not None else s for s, e in times.values()]
    else:
        if anchor_us is None:
            raise SessionError("an Isaac Lab file has no clock time: its episodes need an anchor (the file's last change)")
        step = round(f["step_s"] * 1e6)
        starts, end = {}, int(anchor_us)
        for k in reversed(recording.keys):
            n = f["episode_samples"][k]
            starts[k] = end - (n - 1) * step
            end = starts[k] - step
        ends = [int(anchor_us)]
    shift = 0
    if now_us is not None and min(starts.values()) < now_us - STALE_US:
        shift = int(now_us) - max(ends)
    return starts, shift


def _iso(us):
    return datetime.fromtimestamp(us / 1e6, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _manifest_id(name):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or "object"


def _groups(obj, rig):
    """{(j, "p" | "r"): (N, 3 | 4) wire frame}, and the rows where every value is finite."""
    groups = {(0, "p"): W.pos(obj.root[:, :3]), (0, "r"): W.quat(obj.root[:, 3:])}
    if len(rig["links"]) > 1:
        names = [j.name for j in obj.joints]
        values = {n: obj.q[:, i] for i, n in enumerate(names)}
        missing = [lk["joint"] for lk in rig["links"][1:] if lk["joint"] not in values]
        if missing:
            raise SessionError(f"{obj.name}: the model's joint {missing[0]} has no values in the file")
        local = local_poses(rig, values)
        for lk in rig["links"][1:]:
            m = local[lk["link"]]
            rot = m[:, :3, :3]
            bad = ~np.isfinite(rot).all(axis=(1, 2))
            q = W.quat(W.mats_to_quats(np.where(bad[:, None, None], np.eye(3), rot)))
            q[bad] = np.nan
            groups[(lk["j"], "p")] = W.pos(m[:, :3, 3])
            groups[(lk["j"], "r")] = q
    ok = np.ones(len(obj.root), dtype=bool)
    for v in groups.values():
        ok &= np.isfinite(v).all(axis=1) & (np.abs(v) < 3.4e38).all(axis=1)
    return groups, ok


def _title(recording):
    if recording.recorder == "episode_recorder":
        from pathlib import Path
        return Path(recording.models["stage"]).parent.name or recording.title
    return recording.title


def session(recording, episode, models, scene, file_hash, start_us, *, shift_us=0, anchor_us=None, recipe="basic",
            name=None, encoded=None):
    """One episode -> its Session. models: models.build.build()'s list, the scene first; scene: models.upload.upload()'s
    result (its "scene_id" and "version"); name: the session name given (session_name()), else the session id;
    encoded: video.encode()'s results for the file's cameras.
    anchor_us and shift_us go on the session as text (c3d.isaac.anchor_us, c3d.isaac.shift_us), so another computer
    gives the file's other episodes the same times (known.py)."""
    by_id = {m.id: m for m in models if m.kind != "scene"}
    mode = next((m.mode for m in models if m.kind != "scene"), models[0].mode)
    key = recording_key(recording, file_hash)
    device = device_id(key)
    t = int(start_us) + int(shift_us) + np.asarray(episode.t_us, dtype=np.int64)
    f = recording.facts
    start_ms, end_ms = int(t[0] // 1000), int(-(-t[-1] // 1000))
    sid = f"{start_ms // 1000}_{device}-{episode.index}"
    name = session_name(name) or sid
    manifests, blocks, notes, dropped, sent, points, counts, mids = [], [], [], False, 0, [], {}, {}
    for o in episode.objects:
        if o.id not in by_id or by_id[o.id].rig is None:
            raise SessionError(f"no model for {o.name}")
        model = by_id[o.id]
        if not model.drawn:  # a guide or empty prim: nothing in the replay would show it
            notes.append(f"{o.name}: nothing to draw, so no pose is sent for it")
            continue
        rig = model.rig
        groups, ok = _groups(o, rig)
        dropped |= not ok.all()
        if not ok.any():
            notes.append(f"{o.name}: no finite samples in this session")
            continue
        mid = mids[o.id] = _manifest_id(o.name)
        g = {key: v[ok].astype(np.float32) for key, v in groups.items()}
        track = ObjectTrack(mid, len(rig["links"]), t[ok], g, events=[(0, 1)])
        blocks += encode_object(track)
        manifests.append({"manifestId": mid, "name": o.name, "mesh": model.name, "fileType": "gltf",
                          "riggingMappingType": "meshName",
                          "joints": [{"j": lk["j"], "meshName": lk["link"]} for lk in rig["links"]]})
        sent += int(ok.sum())
        counts[mid] = int(ok.sum())
        points.append((g[(0, "p")][0], g[(0, "p")][-1]))
    first = points[0][0] if points else (0.0, 0.0, 0.0)
    last = points[0][1] if points else (0.0, 0.0, 0.0)
    # no pose at all: the events sit at the origin and say so, as the ROS 2 SDK's do, so Session Replay doesn't draw them
    where = {} if points else {"c3d.position_unknown": True}
    props = {"c3d.version": SDK_VERSION, "c3d.app.version": SDK_VERSION, "c3d.app.name": APP_NAME,
             "c3d.app.sdktype": SDK_TYPE, "c3d.app.engine": ENGINE[recording.recorder],
             "c3d.app.engine.version": app_version(recording.recorder), "c3d.deviceid": device,
             "c3d.sessiontag.robotics": True, "c3d.session_tag.junk": False, "c3d.sessionname": name,
             "c3d.isaac.recorder": recording.recorder, "c3d.isaac.file": recording.path.name, "c3d.isaac.file_hash": file_hash,
             "c3d.isaac.recording": key, "c3d.isaac.episode": episode.key, "c3d.isaac.episode_index": episode.index, "c3d.isaac.outcome": episode.outcome,
             "c3d.isaac.models": mode, "c3d.isaac.recipe": recipe, "c3d.isaac.shift_us": str(int(shift_us))}
    if anchor_us is not None:
        props["c3d.isaac.anchor_us"] = str(int(anchor_us))
    if recording.recorder == "isaaclab":
        props.update({"c3d.isaac.task": f.get("task"), "c3d.isaac.physics": f.get("physics"), "c3d.isaac.step_s": f.get("step_s"),
                      "c3d.isaac.seed": episode.properties.get("seed")})
    else:
        props["c3d.isaac.recorder_version"] = f.get("tool_version")
    if shift_us:
        props["c3d.isaac.recorded_at"] = _iso(int(start_us) + int(episode.t_us[0]))
    if dropped:
        props["c3d.isaac.nonfinite"] = True
    if recording.notes:
        props["c3d.isaac.notes"] = " | ".join(recording.notes)
    fps = 1.0 / float(f["step_s"]) if episode.cameras else None
    props.update(CAM.properties(episode.cameras, fps, {c.name: video.scale((encoded or {}).get((episode.key, c.name)))
                                                       for c in episode.cameras}))
    length_s = round((end_ms - start_ms) / 1000, 3)
    evs = [{"name": "c3d.sessionStart", "timeMs": start_ms, "point": first, "properties": {**where}},
           {"name": "isaac.episode.started", "timeMs": start_ms, "point": first,
            "properties": {"status": "started", "duration_s": 0.0, **where}},
           {"name": f"isaac.episode.{episode.outcome}", "timeMs": end_ms, "point": last,
            "properties": {"status": episode.outcome, "previous_status": "started", "duration_s": length_s, **where}},
           {"name": "c3d.sessionEnd", "timeMs": end_ms, "point": last,
            "properties": {"Reason": END_REASON[episode.outcome], "sessionlength": length_s, **where}}]
    evs[1:1] = [{"name": "isaac.terrain_unavailable", "timeMs": start_ms, "point": first,
                 "properties": {"terrain": k, "reason": why, **where}}
                for k, why in (recording.models.get("terrain_left_out") or {}).items()]
    events_part = E.part({"sessionId": sid, "userId": device, "sessionStartMs": start_ms}, props, evs)
    header = dict(userId=device, sessionId=sid, sceneId=scene["scene_id"], sceneVersion=int(scene["version"]),
                  sessionStartMs=start_ms, sdkVersion=SDK_VERSION)
    pose = pose_parts.build(header, manifests, blocks) if manifests else []
    cameras = None
    if episode.cameras:
        t0 = int(start_us) + int(shift_us)

        def cameras():  # each camera's chunks, read from its encoding as they're sent (session/camera.bodies)
            for cam in episode.cameras:
                try:
                    yield from CAM.bodies(header, cam, t0, fps, notes, (encoded or {}).get((episode.key, cam.name)))
                except video.EncoderError as e:  # that camera is left out from there; the next one still goes
                    notes.append(f"camera {cam.name}: images not sent: {e}")
    rparts = RC.parts(RC.contents(recording, episode, recipe, rigs={k: m.rig for k, m in by_id.items()},
                                  manifest_ids=mids, t0_us=t[0], scene_version_id=scene.get("version_id")), sid)
    return Session(sid, device, name, episode.key, start_ms, end_ms, props, events_part, pose, rparts, sent, notes,
                   counts, cameras)
