"""Camera chunks for `POST /v0/camera`: one packed Cap'n Proto CameraPayload, camera format 2.0, per chunk
(schemas/camera_payload.capnp).

Each chunk is one camera's closed group of pictures in H.264 (video.py), with each frame's time, counter and pose, in
decode order. The header names the session as the pose parts do. `seq` counts a camera's chunks from 0, and a frame's
`seq` its frames from 0; a chunk sent again keeps both, so C3D keeps one copy of it.

`check(body)` applies the gateway's rules for a chunk and its header, and raises Rejected with the gateway's own words,
so a chunk that would get a 400 is never sent. Not copied: the FOV and out-of-order warnings, which the gateway only
logs.
"""
from pathlib import Path

import capnp

from .events import Rejected

SCHEMAS = Path(__file__).resolve().parent.parent / "schemas"
FORMAT_VERSION = "2.0"
CODEC = "h264"
EARLIEST_MS = 1_500_000_000_000  # 2017-07-14 UTC
LATEST_MS = 4_102_444_800_000  # 2100-01-01 UTC
MAX_OBJECT_BYTES = 10 * 1024 * 1024
MAX_ID_BYTES = 256
AVCC_MIN_BYTES = 6
_schema = None


def schema():
    """camera_payload.capnp, in a parser of its own (the other schemas import a java.capnp with the same id)."""
    global _schema
    if _schema is None:
        _schema = capnp.SchemaParser().load(str(SCHEMAS / "camera_payload.capnp"),
                                            imports=[str(SCHEMAS), str(Path(capnp.__file__).parent.parent)])
    return _schema


def payload(header, camera, seq, frames, data, codec_params):
    """One packed CameraPayload. header: userId, sessionId, sceneId, sceneVersion, sessionStartMs, sdkVersion (as the
    pose parts'). camera: id, frame_id, width, height, fps, hfov, vfov, settings. frames: [(time ms, frame seq, pose
    (px, py, pz, qx, qy, qz, qw) in the wire's axes, access unit length)], in decode order, the first a keyframe."""
    times = [int(f[0]) for f in frames]
    msg = schema().CameraPayload.new_message(
        userId=header["userId"], sessionId=header["sessionId"], sceneId=header["sceneId"],
        sceneVersion=int(header["sceneVersion"]), formatVersion=FORMAT_VERSION,
        sessionStartMs=int(header["sessionStartMs"]), sdkVersion=header["sdkVersion"], cameraId=camera["id"],
        seq=int(seq), startMs=min(times), endMs=max(times), codec=CODEC, codecParams=bytes(codec_params),
        width=int(camera["width"]), height=int(camera["height"]), nominalFps=float(camera["fps"]),
        frameId=camera["frame_id"], hfovDegrees=float(camera["hfov"]), vfovDegrees=float(camera["vfov"]),
        encoderSettings=camera["settings"])
    offset = 0
    for k, (slot, (t, fseq, pose, length)) in enumerate(zip(msg.init("frames", len(frames)), frames)):
        slot.time, slot.seq = int(t), int(fseq)
        p = slot.init("pose")
        # all seven written, as the SDK writes them (capnp_payloads.cpp:25-38): qw defaults to 1 in the schema
        p.px, p.py, p.pz, p.qx, p.qy, p.qz, p.qw = (float(v) for v in pose)
        slot.byteOffset, slot.byteLength, slot.keyframe = offset, int(length), k == 0
        offset += int(length)
    msg.data = bytes(data)
    return msg.to_bytes_packed()


def _describe(value):
    return f"'{value}'" if len(value) <= 32 else f"a {len(value)}-character value"


def _floor(field, value):
    return f"{field}: {value} is before 2017-07-14 UTC, so the sender is on simulation or ROS time rather than on a wall clock"


def _id_length(field, value):
    n = len(value.encode())
    return None if n <= MAX_ID_BYTES else f"{field}: {n} bytes, over the {MAX_ID_BYTES}-byte limit"


def problem(body):
    """The gateway's 400 body for this chunk, or None when it would take it."""
    if len(body) > MAX_OBJECT_BYTES:
        return f"request body: {len(body)} bytes is over the {MAX_OBJECT_BYTES}-byte limit for one camera chunk"
    try:
        m = schema().CameraPayload.from_bytes_packed(body, traversal_limit_in_words=2 * MAX_OBJECT_BYTES // 8)
    except Exception:  # noqa: BLE001 - whatever pycapnp raises on a broken body
        return "malformed payload: the request body is not a readable packed Cap'n Proto CameraPayload"
    if m.formatVersion != FORMAT_VERSION:
        return f"format_version: unsupported value {_describe(m.formatVersion)}, this gateway accepts '{FORMAT_VERSION}'"
    if not m.sessionId:
        return "session_id: must not be empty"
    if _id_length("session_id", m.sessionId):
        return _id_length("session_id", m.sessionId)
    if not m.userId:
        return "user_id: must not be empty"
    if not m.sceneId:
        return "scene_id: must not be empty"
    if m.sceneVersion < 1:
        return "scene_version: must be a version number of 1 or more"
    if m.sessionStartMs < EARLIEST_MS:
        return _floor("session_start_ms", m.sessionStartMs)
    if not m.cameraId:
        return "camera_id: must not be empty"
    if _id_length("camera_id", m.cameraId):
        return _id_length("camera_id", m.cameraId)
    if m.seq > 2 ** 31 - 1:
        return f"seq: {m.seq} is over {2 ** 31 - 1}, the largest the gateway accepts"
    if m.startMs < EARLIEST_MS:
        return _floor("start_ms", m.startMs)
    if m.endMs < m.startMs:
        return f"end_ms: {m.endMs} is before start_ms {m.startMs}"
    if m.endMs > LATEST_MS:
        return f"end_ms: {m.endMs} is after 2100-01-01 UTC, so it is not a wall-clock time"
    if m.codec != CODEC:
        return f"codec: unsupported value {_describe(m.codec)}, this gateway accepts '{CODEC}'"
    params = bytes(m.codecParams)
    if len(params) < AVCC_MIN_BYTES or params[0] != 1:
        return (f"codec_params: not an avcC record (configurationVersion 1, at least {AVCC_MIN_BYTES} bytes), got "
                f"{len(params)} bytes")
    if m.width == 0 or m.height == 0:
        return f"width / height: must both be above 0, got {m.width} x {m.height}"
    frames = list(m.frames)
    if not frames:
        return "frames: must not be empty"
    if not frames[0].keyframe:
        return "frames[0].keyframe: must be true, a chunk starts on a keyframe and decodes on its own"
    for i, f in enumerate(frames):
        if f.time < m.startMs or f.time > m.endMs:
            return f"frames[{i}].time: {f.time} is outside start_ms {m.startMs} to end_ms {m.endMs}"
    nxt = 0
    for i, f in enumerate(frames):
        if f.byteOffset != nxt:
            return f"frames[{i}].byte_offset: {f.byteOffset}, expected {nxt} (entries lie back to back in data)"
        if f.byteLength < 1:
            return f"frames[{i}].byte_length: must be at least 1"
        nxt += f.byteLength
    if nxt != len(m.data):
        return f"data: {len(m.data)} bytes, but the entries of frames cover {nxt}"
    return None


def check(body):
    """Raises Rejected with the gateway's words when it would refuse this chunk."""
    why = problem(body)
    if why:
        raise Rejected(why)


def properties(cameras, fps, scales=None):
    """The session's camera properties, named as the ROS 2 SDK names its own (c3d.ros.camera.<name>.*,
    c3d-sdk-ros2 docs/camera-and-lidar.md "What the session records"): which cameras, and how each is encoded. scales:
    {camera name: how much its encoding scaled it up} (video.scale); the width and height are the video's, and a
    camera scaled up says by how much."""
    from .. import video

    if not cameras:
        return {}
    out = {"c3d.isaac.cameras": ",".join(c.name for c in cameras)}
    for c in cameras:
        w, h = video.even(c.width, c.height)
        n = int((scales or {}).get(c.name) or 1)
        k = f"c3d.isaac.camera.{c.name}"
        out.update({f"{k}.codec": CODEC, f"{k}.encoder": video.EXTENSION, f"{k}.bitrate": video.bitrate(w, h, fps),
                    f"{k}.chunk_seconds": round(video.gop(fps) / float(fps), 3), f"{k}.width": w * n,
                    f"{k}.height": h * n, f"{k}.hfov_degrees": round(float(c.hfov), 3),
                    f"{k}.vfov_degrees": round(float(c.vfov), 3)})
        if n > 1:
            out[f"{k}.scale"] = n
    return out


def bodies(header, cam, t0_us, fps, notes, encoded):
    """Yields one camera's chunks, each a checked, packed CameraPayload, one at a time, read from its encoding (a result
    of video.encode; None when it wasn't encoded). t0_us: the session's clock at the episode's first sample (its start
    plus any shift), which cam.t_us counts from. Frames left out go in `notes`."""
    import numpy as np

    from .. import video
    from . import wire as W

    times = (int(t0_us) + np.asarray(cam.t_us, dtype=np.int64)) // 1000
    pose = np.asarray(cam.pose, dtype=np.float64)
    bad = ~np.isfinite(pose).all(axis=1)
    if bad.any():
        notes.append(f"camera {cam.name}: {int(bad.sum())} frames have no pose; they're sent at the scene origin")
        pose = pose.copy()
        pose[bad] = [0, 0, 0, 0, 0, 0, 1]
    wire = np.concatenate([W.pos(pose[:, :3]), W.quat(pose[:, 3:])], axis=1)
    w, h = video.even(cam.width, cam.height)
    n = video.scale(encoded)  # the video's size: the camera's, scaled up when the encoder needed it larger
    info = {"id": cam.name, "frame_id": f"{cam.name}_optical_frame", "width": w * n, "height": h * n, "fps": fps,
            "hfov": cam.hfov, "vfov": cam.vfov,
            "settings": video.settings_text(w, h, fps) + (f" scale={n}" if n > 1 else "")}
    seq = 0
    for chunk in video.chunks(encoded):
        if chunk.dropped:
            notes.append(f"camera {cam.name}: frames {', '.join(map(str, chunk.dropped))} left out: each is over "
                         f"{video.FRAME_CAP // 1024 // 1024} MiB as video, more than a chunk holds")
        if not chunk.units:
            continue
        frames = [(times[i], i, wire[i], len(u)) for i, u in zip(chunk.frames, chunk.units)]
        body = payload(header, info, seq, frames, chunk.data, chunk.codec_params)
        check(body)
        yield body
        seq += 1
