"""Camera images as C3D's camera format 2.0, without Isaac: how chunks are planned, taken out of the encoder's MP4s and
cut again when too large, the payload against the gateway's rules, the session's camera properties and chunks, camera
placement maths, and the stand-in for C3D's camera route. NVIDIA's encoder itself runs only in Isaac Sim:
test_cameras_local.py encodes a real Isaac Lab file with it."""
import json
import re
import sys
import types

from pathlib import Path

import h5py
import numpy as np
import pytest

from cognitive3d_isaac import cameras as C, geometry as g, video as V, video_kit as VK
from cognitive3d_isaac.recording import EpisodeCamera
from cognitive3d_isaac.session import camera as CAM
from cognitive3d_isaac.session.events import Rejected

HEADER = {"userId": "isaac-abc", "sessionId": "1794500000_isaac-abc-0", "sceneId": "scene-1", "sceneVersion": 3,
          "sessionStartMs": 1_794_500_000_000, "sdkVersion": "0.0.1"}
SPS, PPS = bytes([0x67, 0x64, 0x00, 0x1F, 0xAC]), bytes([0x68, 0xEE, 0x3C, 0x80])
AVCC = bytes([1, 0x64, 0x00, 0x1F, 0xFF, 0xE1]) + len(SPS).to_bytes(2, "big") + SPS + bytes([1]) + \
    len(PPS).to_bytes(2, "big") + PPS


# -- MP4s as an encoder writes them, built by hand


def box(kind, *parts):
    body = b"".join(parts)
    return (8 + len(body)).to_bytes(4, "big") + kind.encode() + body


def full(kind, *parts):
    return box(kind, b"\x00\x00\x00\x00", *parts)


def u32(*values):
    return b"".join(int(v).to_bytes(4, "big") for v in values)


def sample(*units):
    """A sample as MP4 holds one: each NAL unit after its 4-byte length."""
    return b"".join(len(u).to_bytes(4, "big") + u for u in units)


def frame(k, key):
    """Frame k's slice: an IDR (type 5) or not (type 1), carrying k so it can be told apart."""
    return bytes([0x65 if key else 0x41]) + k.to_bytes(2, "big")


def mp4(samples, keys, ctts=None, per_chunk=2, co64=False):
    """An MP4 with one H.264 track: samples in decode order, keys the sync ones, ctts the composition offsets."""
    n = len(samples)
    entry = box("avc1", bytes(78), box("avcC", AVCC))
    tables = [full("stsd", u32(1), entry), full("stts", u32(1, n, 100))]
    if ctts is not None:
        tables.append(full("ctts", u32(len(ctts)), *(u32(1, o) for o in ctts)))
    tables.append(full("stss", u32(len(keys)), *(u32(k + 1) for k in keys)))
    tables.append(full("stsz", u32(0, n), *(u32(len(x)) for x in samples)))
    tables.append(full("stsc", u32(1, 1, per_chunk, 1)))
    chunks = [samples[i:i + per_chunk] for i in range(0, n, per_chunk)]

    def layout(offsets):
        table = (full("co64", u32(len(offsets)), *(o.to_bytes(8, "big") for o in offsets)) if co64 else
                 full("stco", u32(len(offsets)), *(u32(o) for o in offsets)))
        stbl = box("stbl", *tables, table)
        trak = box("trak", box("mdia", full("hdlr", u32(0), b"vide", bytes(12)), box("minf", stbl)))
        return box("ftyp", b"isom" + u32(0)) + box("moov", trak)

    head = layout([0] * len(chunks))
    offsets, at = [], len(head) + 8
    for c in chunks:
        offsets.append(at)
        at += sum(map(len, c))
    return layout(offsets) + box("mdat", *(x for c in chunks for x in c))


def fragmented(samples):
    """An MP4 as Isaac Sim's encoder writes one: an empty sample table and a trex, then per frame a moof (its tfhd sets
    the defaults and counts offsets from the moof, a tfdt, a trun of one sample flagged sync whatever its kind) and an
    mdat holding the frame."""
    entry = box("avc1", bytes(78), box("avcC", AVCC))
    stbl = box("stbl", full("stsd", u32(1), entry), full("stsz", u32(0, 0)), full("stsc", u32(0)), full("stts", u32(0)),
               full("stco", u32(0)))
    trak = box("trak", full("tkhd", u32(0, 0, 1), bytes(68)),
               box("mdia", full("hdlr", u32(0), b"vide", bytes(12)), box("minf", stbl)))
    out = box("ftyp", b"isom" + u32(0)) + box("moov", trak, box("mvex", full("trex", u32(1, 1, 1, 0, 0x01010000))))
    for k, s in enumerate(samples):
        def moof(offset):
            tfhd = box("tfhd", b"\x00\x02\x00\x38", u32(1, 1, len(s), 0x01010000))  # defaults; base is the moof
            trun = box("trun", b"\x00\x00\x03\x05", u32(1, offset, 0x02000000, 1, len(s)))  # offset, flags, size
            return box("moof", full("mfhd", u32(k)), box("traf", tfhd, full("tfdt", u32(k)), trun))
        out += moof(len(moof(0)) + 8) + box("mdat", s)
    return out


def chunk_file(path, first, end, b_frames=False):
    """A chunk's MP4 of frames first..end-1: an IDR, then the rest, in display order unless b_frames, which stores
    each pair after the first frame swapped, as an encoder using B-frames does."""
    order = list(range(end - first))
    offsets = None
    if b_frames:
        for i in range(1, len(order) - 1, 2):
            order[i], order[i + 1] = order[i + 1], order[i]
        offsets = [(d - k) * 100 + 100 for k, d in enumerate(order)]  # presentation - decode, made non-negative
    data = mp4([sample(frame(first + k, k == 0)) for k in order], [0], ctts=offsets)
    path.write_bytes(data)
    return path


def encoded(tmp_path, n, fps, dropped=(), b_frames=False):
    """What video.encode returns for one camera of n frames, its chunk files written as an encoder writes them."""
    out = tmp_path / "enc"
    out.mkdir(exist_ok=True)
    kept = []
    for a, b in V.plan(n, fps):
        frames = [k for k in range(a, b) if k not in dropped]
        if frames:
            name = f"chunk_{frames[0]:06d}_{frames[-1] + 1:06d}.mp4"
            chunk_file(out / name, frames[0], frames[-1] + 1, b_frames)
            kept.append([frames[0], frames[-1] + 1, name])
    return {"out": str(out), "frames": n, "chunks": kept, "dropped": list(dropped), "error": None}


# -- chunks


def test_chunks_are_planned_every_3_s_of_frames():
    assert V.plan(200, 20.0) == [(0, 60), (60, 120), (120, 180), (180, 200)]
    assert V.plan(5, 0.1) == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)] and V.plan(0, 20.0) == []


def test_an_mp4s_samples_come_out_in_decode_order_with_their_presentation_times():
    data = mp4([sample(frame(k, k == 0)) for k in (0, 2, 1, 3)], [0], ctts=[100, 200, 0, 100], per_chunk=3)
    avcc, got = V.samples(data)
    assert avcc == AVCC
    assert [s for s, _, _ in got] == [sample(frame(k, k == 0)) for k in (0, 2, 1, 3)]
    assert [key for _, key, _ in got] == [True, False, False, False] and [t for _, _, t in got] == [100, 300, 200, 400]
    _, again = V.samples(mp4([sample(frame(k, False)) for k in range(3)], [0], per_chunk=1, co64=True))
    assert [t for _, _, t in again] == [0, 100, 200]


def test_a_fragmented_mp4s_frames_come_from_its_fragments_and_its_keyframes_from_the_frames_own_units(tmp_path):
    data = fragmented([sample(frame(k, k == 0)) for k in range(5)])
    avcc, got = V.samples(data)
    assert avcc == AVCC and [s for s, _, _ in got] == [sample(frame(k, k == 0)) for k in range(5)]
    assert [key for _, key, _ in got] == [True, False, False, False, False]  # every trun flags its frame sync
    assert [t for _, _, t in got] == [0, 1, 2, 3, 4]
    (tmp_path / "f.mp4").write_bytes(data)
    c = V.read_chunk(tmp_path / "f.mp4", 30, 35)
    assert c.frames == [30, 31, 32, 33, 34] and len(c.units) == 5 and V.is_keyframe(c.units[0])
    assert not any(V.is_keyframe(u) for u in c.units[1:])


def test_each_access_unit_is_annex_b_with_a_delimiter_and_the_parameter_sets_before_an_idr():
    size, sps, pps = V.parameter_sets(AVCC)
    assert (size, sps, pps) == (4, [SPS], [PPS])
    key = V.annex_b(sample(bytes([0x09, 0x10]), SPS, PPS, frame(0, True)), True, size, sps, pps)  # in-band ones dropped
    assert key == V.AUD + V.START + SPS + V.START + PPS + V.START + frame(0, True)
    assert V.is_keyframe(key) and [k for _, k, _ in V.nal_units(key)] == [9, 7, 8, 5]
    plain = V.annex_b(sample(frame(1, False)), False, size, sps, pps)
    assert plain == V.AUD + V.START + frame(1, False) and not V.is_keyframe(plain)


def test_a_chunk_with_b_frames_lists_its_units_in_decode_order_each_with_its_frame(tmp_path):
    c = V.read_chunk(chunk_file(tmp_path / "c.mp4", 60, 66, b_frames=True), 60, 66)
    assert c.first == 60 and c.codec_params == AVCC and c.frames == [60, 62, 61, 64, 63, 65]
    assert [u.endswith(frame(f, f == 60)) for u, f in zip(c.units, c.frames)] == [True] * 6
    assert c.units[0].startswith(V.AUD) and V.is_keyframe(c.units[0])


def test_a_chunk_that_isnt_what_was_asked_is_refused(tmp_path):
    path = chunk_file(tmp_path / "c.mp4", 0, 4)
    with pytest.raises(V.EncoderError, match="returned 4 frames for 5"):
        V.read_chunk(path, 0, 5)
    (tmp_path / "k.mp4").write_bytes(mp4([sample(frame(0, False))], []))
    with pytest.raises(V.EncoderError, match="didn't start on a keyframe"):
        V.read_chunk(tmp_path / "k.mp4", 0, 1)
    (tmp_path / "b.mp4").write_bytes(b"not an mp4 at all")
    with pytest.raises(V.EncoderError, match="MP4"):
        V.read_chunk(tmp_path / "b.mp4", 0, 1)


def test_frames_left_out_ride_on_the_next_chunk_and_after_the_last(tmp_path):
    res = encoded(tmp_path, 70, 20.0, dropped=(0, 69))
    got = list(V.chunks(res))
    assert [(c.first, len(c.units), c.dropped) for c in got] == [(1, 59, [0]), (60, 9, []), (70, 0, [69])]


def test_an_encoding_that_failed_or_never_ran_says_why():
    with pytest.raises(V.EncoderError, match="weren't encoded"):
        list(V.chunks(None))
    with pytest.raises(V.EncoderError, match="the encoder wouldn't start"):
        list(V.chunks({"error": "RuntimeError: the encoder wouldn't start a video"}))


# -- the encoding run


class FakeEncoder:
    """omni.videoencoding's interface as video_kit uses it: one encoding at a time, finished once, its file `size`
    bytes a frame."""

    def __init__(self, size=10):
        self.size, self.open, self.started, self.finished = size, None, [], 0

    def start_encoding(self, path, fps, n, overwrite):
        assert self.open is None, "a second encoding while one is open ends the first"
        self.open, self.frames = path, 0
        self.started.append((path, n))
        return True

    def encode_next_frame_from_buffer(self, buf, w, h):
        assert len(buf) == w * h * 4
        self.frames += 1
        return True

    def finalize_encoding(self):
        assert self.open is not None, "finishing twice brings Isaac Sim down"
        with open(self.open, "wb") as f:
            f.write(b"\x00" * (self.frames * self.size))
        self.open, self.finished = None, self.finished + 1


@pytest.fixture
def carb(monkeypatch):
    settings = {}
    fake = types.SimpleNamespace(settings=types.SimpleNamespace(get_settings=lambda: types.SimpleNamespace(
        set=settings.__setitem__)))
    monkeypatch.setitem(sys.modules, "carb", fake)
    return settings


def job(tmp_path, n=10, fps=2.0, w=8, h=6):
    path = tmp_path / "frames.hdf5"
    with h5py.File(path, "w") as f:
        f["data/demo_0/obs/cam"] = np.zeros((n, h, w, 3), np.uint8)
    return {"hdf5": str(path), "dataset": "/data/demo_0/obs/cam", "channel_first": False, "width": w, "height": h,
            "fps": fps, "frames": n, "bitrate": 1_000_000, "out": str(tmp_path / "out")}


def test_each_chunk_is_an_encoding_of_its_own_finished_once(tmp_path, carb):
    enc = FakeEncoder()
    res = VK.run_job(enc, job(tmp_path))
    assert res["error"] is None
    assert res["chunks"] == [[0, 6, "chunk_000000_000006.mp4"], [6, 10, "chunk_000006_000010.mp4"]]
    assert [n for _, n in enc.started] == [6, 4] and enc.finished == 2
    assert carb["/exts/omni.videoencoding/bitrate"] == 1_000_000
    assert json.loads((tmp_path / "out" / "result.json").read_text())["chunks"] == res["chunks"]


def test_a_chunk_too_large_is_encoded_again_as_halves_and_a_frame_too_large_left_out(tmp_path, carb, monkeypatch):
    monkeypatch.setattr(V, "DATA_CAP", 25)
    monkeypatch.setattr(V, "FRAME_CAP", 30)
    res = VK.run_job(FakeEncoder(size=10), job(tmp_path, n=6, fps=2.0))  # one 6-frame chunk: 60 bytes, then halves
    assert [c[:2] for c in res["chunks"]] == [[0, 1], [1, 3], [3, 4], [4, 6]] and res["dropped"] == []
    res = VK.run_job(FakeEncoder(size=40), job(tmp_path, n=6, fps=2.0))  # every frame alone is over 30
    assert res["chunks"] == [] and res["dropped"] == [0, 1, 2, 3, 4, 5]
    names = sorted(p.name for p in (tmp_path / "out").glob("*.mp4"))
    assert names == sorted(c[2] for c in res["chunks"])  # the files of chunks encoded again are gone


def test_an_encoding_that_fails_is_finished_and_reported(tmp_path, carb):
    class Refuses(FakeEncoder):
        def encode_next_frame_from_buffer(self, buf, w, h):
            return False

    enc = Refuses()
    res = VK.run_job(enc, job(tmp_path))
    assert "refused frame 0" in res["error"] and enc.finished == 1 and not (tmp_path / "out" / "result.json").exists()


def test_encode_runs_only_what_isnt_done_in_one_isaac_sim(tmp_path, monkeypatch):
    import cognitive3d_isaac.models.build as MB

    calls = []

    def convert(jobs, cache, kit_python, log, converted=None, module=None, what=None):
        calls.append((module, [j["camera"] for j in jobs]))
        return [{"chunks": [], "dropped": [], "error": None} for _ in jobs]

    monkeypatch.setattr(MB, "_convert", convert)
    jobs = [{"episode": "demo_0", "camera": c, "frames": 3} for c in ("a", "b")]
    first = V.encode(jobs, tmp_path)
    assert calls == [("cognitive3d_isaac.video_kit", ["a", "b"])] and set(first) == {("demo_0", "a"), ("demo_0", "b")}
    assert first["demo_0", "a"]["out"].startswith(str(tmp_path / "cameras"))
    done = Path(first["demo_0", "a"]["out"]) / "result.json"  # video_kit writes it once a job succeeds
    done.parent.mkdir(parents=True)
    done.write_text(json.dumps({**first["demo_0", "a"], "chunks": [[0, 3, "c.mp4"]]}))
    calls.clear()
    again = V.encode(jobs, tmp_path)
    assert calls == [("cognitive3d_isaac.video_kit", ["b"])] and again["demo_0", "a"]["chunks"] == [[0, 3, "c.mp4"]]


def test_jobs_come_from_the_file_with_even_sizes_and_its_step_time():
    class Rec:
        facts = {"step_s": 0.05}

        def camera_sources(self, keys):
            return [{"episode": k, "camera": "cam", "width": 65, "height": 49, "frames": 3} for k in keys]

    (j,) = V.jobs_for(Rec(), ["demo_1"])
    assert (j["width"], j["height"], j["fps"], j["bitrate"]) == (64, 48, 20.0, 1_000_000)


# -- the payload


class Smallest(FakeEncoder):
    """An encoder with a smallest frame, refused at the first frame as NVIDIA's is; it keeps each frame it took."""

    def __init__(self, w, h, **kw):
        super().__init__(**kw)
        self.min, self.took = (w, h), []

    def encode_next_frame_from_buffer(self, buf, w, h):
        if w < self.min[0] or h < self.min[1]:
            raise RuntimeError("Failed to initialize encoder (Error 8: NV_ENC_ERR_INVALID_PARAM)")
        self.took.append(np.frombuffer(buf, np.uint8).reshape(h, w, 4))
        return super().encode_next_frame_from_buffer(buf, w, h)


def test_a_camera_smaller_than_the_encoder_takes_is_scaled_up_by_the_smallest_whole_number_it_takes(tmp_path, carb):
    j = job(tmp_path)  # 10 frames of 8 x 6 at 2 fps: two chunks
    pixels = np.random.default_rng(0).integers(0, 256, (10, 6, 8, 3), dtype=np.uint8)
    with h5py.File(j["hdf5"], "a") as f:
        f[j["dataset"]][...] = pixels
    enc = Smallest(20, 15)  # 2x is 16 x 12, too small; 3x is 24 x 18
    res = VK.run_job(enc, j)
    assert res["error"] is None and res["scale"] == 3
    assert [n for _, n in enc.started] == [6, 6, 6, 4] and enc.finished == 4  # 1x and 2x refused once; each finished
    assert len(enc.took) == 10
    for k, got in enumerate(enc.took):  # each pixel a 3 x 3 block of itself, opaque
        assert (got[..., :3] == pixels[k].repeat(3, axis=0).repeat(3, axis=1)).all() and (got[..., 3] == 255).all()
    assert json.loads((tmp_path / "out" / "result.json").read_text())["scale"] == 3
    assert V.scale(res) == 3 and V.scale({"chunks": []}) == 1 and V.scale(None) == 1  # results from before say none

    res = VK.run_job(Smallest(100, 100), j)  # 8x is still too small: the camera is left out, saying why
    assert "won't take its 8 x 6 images, even scaled up 8 times" in res["error"]
    assert "NV_ENC_ERR_INVALID_PARAM" in res["error"]


def test_a_scaled_camera_goes_at_its_videos_size_and_says_by_how_much(tmp_path):
    res = encoded(tmp_path, 70, 20.0)
    bodies = list(CAM.bodies(HEADER, camera(), 1_794_500_000_000_000, 20.0, [], {**res, "scale": 2}))
    m = CAM.schema().CameraPayload.from_bytes_packed(bodies[0])
    assert (m.width, m.height) == (128, 96) and m.encoderSettings.endswith(" scale=2")
    assert round(m.hfovDegrees, 3) == 47.169  # the same field of view
    props = CAM.properties([camera()], 20.0, {"table_cam": 2})
    assert (props["c3d.isaac.camera.table_cam.width"], props["c3d.isaac.camera.table_cam.height"]) == (128, 96)
    assert props["c3d.isaac.camera.table_cam.scale"] == 2
    assert props["c3d.isaac.camera.table_cam.bitrate"] == CAM.properties([camera()], 20.0)[
        "c3d.isaac.camera.table_cam.bitrate"]  # encoded at the camera's own bitrate
    assert "c3d.isaac.camera.table_cam.scale" not in CAM.properties([camera()], 20.0, {"table_cam": 1})


def camera(n=70, h=48, w=64, fps=20.0, pose=None):
    t_us = (np.arange(n) - 1) * int(1e6 / fps)
    if pose is None:
        pose = np.tile([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], (n, 1))
    return EpisodeCamera("table_cam", w, h, 47.169, 36.9, t_us, pose, lambda a, b: np.zeros((b - a, h, w, 3), np.uint8))


def chunk_bodies(cam=None, fps=20.0, notes=None, **kw):
    import tempfile

    cam = cam or camera()
    res = encoded(Path(tempfile.mkdtemp()), cam.n, fps, **kw)
    return list(CAM.bodies(HEADER, cam, 1_794_500_000_000_000, fps, notes if notes is not None else [], res))


def test_each_chunk_is_a_payload_the_gateway_takes_numbered_and_timed():
    bodies = chunk_bodies()
    msgs = [CAM.schema().CameraPayload.from_bytes_packed(b) for b in bodies]
    assert [m.seq for m in msgs] == [0, 1] and [len(m.frames) for m in msgs] == [60, 10]
    m = msgs[0]
    assert (m.formatVersion, m.codec, m.cameraId, m.frameId) == ("2.0", "h264", "table_cam", "table_cam_optical_frame")
    assert (m.sessionId, m.userId, m.sceneId, m.sceneVersion, m.sessionStartMs) == (
        HEADER["sessionId"], HEADER["userId"], "scene-1", 3, HEADER["sessionStartMs"])
    assert (m.width, m.height, m.nominalFps, round(m.hfovDegrees, 3)) == (64, 48, 20.0, 47.169)
    assert m.encoderSettings == "omni.videoencoding h264 bitrate=1000000 gop=3s"
    seqs = [f.seq for x in msgs for f in x.frames]
    times = [f.time for x in msgs for f in x.frames]
    assert seqs == list(range(70)) and times[0] == 1_794_500_000_000 - 50 and times[1] == 1_794_500_000_000
    assert [f.keyframe for f in m.frames] == [True] + [False] * 59 and m.startMs == times[0] and m.endMs == times[59]
    assert all(CAM.problem(b) is None for b in bodies)


def test_with_b_frames_each_frame_keeps_its_own_time_and_seq_in_decode_order():
    (body,) = chunk_bodies(camera(n=5), b_frames=True)
    m = CAM.schema().CameraPayload.from_bytes_packed(body)
    assert [f.seq for f in m.frames] == [0, 2, 1, 4, 3] and CAM.problem(body) is None
    assert [f.time for f in m.frames] == [1_794_500_000_000 + (s - 1) * 50 for s in (0, 2, 1, 4, 3)]


def test_poses_go_in_the_scenes_axes_with_every_value_written():
    (m,) = [CAM.schema().CameraPayload.from_bytes_packed(b) for b in chunk_bodies(camera(n=3))]
    p = m.frames[0].pose
    assert (p.px, p.py, p.pz, p.qx, p.qy, p.qz, p.qw) == (-2.0, 3.0, 1.0, -0.0, 0.0, 0.0, -1.0)  # session/wire's map


def test_a_frame_with_no_pose_goes_at_the_origin_with_a_note():
    pose = np.tile([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], (3, 1))
    pose[1] = np.nan
    notes = []
    (m,) = [CAM.schema().CameraPayload.from_bytes_packed(b) for b in chunk_bodies(camera(n=3, pose=pose), notes=notes)]
    assert m.frames[1].pose.px == 0 and abs(m.frames[1].pose.qw) == 1 and "1 frames have no pose" in notes[0]


def _edit(body, change):
    m = CAM.schema().CameraPayload.from_bytes_packed(body).as_builder()
    change(m)
    return m.to_bytes_packed()


@pytest.mark.parametrize("change, words", [
    (lambda m: setattr(m, "formatVersion", "1.0"), "format_version: unsupported value '1.0', this gateway accepts '2.0'"),
    (lambda m: setattr(m, "sessionId", ""), "session_id: must not be empty"),
    (lambda m: setattr(m, "sessionId", "s" * 257), "session_id: 257 bytes, over the 256-byte limit"),
    (lambda m: setattr(m, "userId", ""), "user_id: must not be empty"),
    (lambda m: setattr(m, "sceneId", ""), "scene_id: must not be empty"),
    (lambda m: setattr(m, "sceneVersion", 0), "scene_version: must be a version number of 1 or more"),
    (lambda m: setattr(m, "sessionStartMs", 5), "session_start_ms: 5 is before 2017-07-14 UTC"),
    (lambda m: setattr(m, "cameraId", ""), "camera_id: must not be empty"),
    (lambda m: setattr(m, "seq", 2 ** 31), "seq: 2147483648 is over 2147483647"),
    (lambda m: setattr(m, "startMs", 5), "start_ms: 5 is before 2017-07-14 UTC"),
    (lambda m: setattr(m, "endMs", m.startMs - 1), "end_ms:"),
    (lambda m: setattr(m, "endMs", 4_102_444_800_001), "is after 2100-01-01 UTC"),
    (lambda m: setattr(m, "codec", "h265"), "codec: unsupported value 'h265', this gateway accepts 'h264'"),
    (lambda m: setattr(m, "codecParams", b"\x00\x01\x02\x03\x04\x05"), "codec_params: not an avcC record"),
    (lambda m: setattr(m, "width", 0), "width / height: must both be above 0, got 0 x 48"),
    (lambda m: setattr(m.frames[0], "keyframe", False), "frames[0].keyframe: must be true"),
    (lambda m: setattr(m.frames[3], "time", m.endMs + 1), "frames[3].time:"),
    (lambda m: setattr(m.frames[1], "byteOffset", m.frames[1].byteOffset + 1), "frames[1].byte_offset:"),
    (lambda m: setattr(m, "data", bytes(m.data)[:-1]), "data:"),
])
def test_check_refuses_what_the_gateway_refuses_in_its_words(change, words):
    body = _edit(chunk_bodies()[0], change)
    with pytest.raises(Rejected, match=re.escape(words)):
        CAM.check(body)


def test_check_refuses_a_body_over_10_mib_and_one_that_isnt_a_camera_payload():
    assert "over the 10485760-byte limit for one camera chunk" in CAM.problem(b"\x00" * (10 * 1024 * 1024 + 1))
    assert CAM.problem(b"\x01\x02\x03") == "malformed payload: the request body is not a readable packed Cap'n Proto CameraPayload"


def test_the_session_says_which_cameras_and_how_each_is_encoded():
    props = CAM.properties([camera()], 20.0)
    assert props == {"c3d.isaac.cameras": "table_cam", "c3d.isaac.camera.table_cam.codec": "h264",
                     "c3d.isaac.camera.table_cam.encoder": "omni.videoencoding",
                     "c3d.isaac.camera.table_cam.bitrate": 1_000_000,
                     "c3d.isaac.camera.table_cam.chunk_seconds": 3.0, "c3d.isaac.camera.table_cam.width": 64,
                     "c3d.isaac.camera.table_cam.height": 48, "c3d.isaac.camera.table_cam.hfov_degrees": 47.169,
                     "c3d.isaac.camera.table_cam.vfov_degrees": 36.9}
    assert CAM.properties([], 20.0) == {}


# -- where a camera is


def test_an_offset_in_ros_axes_is_the_optical_frame_itself():
    rot = np.array([-0.61237, -0.61237, 0.35355, 0.35355])
    p, q = C.optical_offset([1.0, 0.0, 0.4], rot, "ros")
    assert np.allclose(p, [1, 0, 0.4]) and abs(abs(q @ (rot / np.linalg.norm(rot))) - 1) < 1e-9


def test_an_opengl_offset_turns_half_a_turn_about_x_to_the_optical_frame():
    _, q = C.optical_offset([0, 0, 0], [0, 0, 0, 1], "opengl")
    assert np.allclose(C.quat_to_mat(q), np.diag([1, -1, -1]))


def test_a_world_offset_looks_along_x_with_z_up():
    _, q = C.optical_offset([0, 0, 0], [0, 0, 0, 1], "world")
    m = C.quat_to_mat(q)
    assert np.allclose(m @ [0, 0, 1], [1, 0, 0]) and np.allclose(m @ [0, -1, 0], [0, 0, 1])  # optical: +Z ahead, -Y up


def test_field_of_view_from_a_pinhole_spawn():
    spawn = {"projection": "pinhole", "focal_length": 24.0, "horizontal_aperture": 20.955, "vertical_aperture": None}
    h, v = C.fov(spawn, 200, 200)
    assert round(h, 3) == round(v, 3) == 47.169
    assert round(C.fov(spawn, 640, 480)[1], 3) == round(np.degrees(2 * np.arctan(20.955 * 0.75 / 48)), 3)
    assert C.fov({**spawn, "projection": "fisheye"}, 200, 200) == (0.0, 0.0) and C.fov(None, 1, 1) == (0.0, 0.0)


def _robot_stage():
    """A base body, an arm on a revolute joint about Z 0.5 m up, and a hand on a fixed joint 0.3 m along the arm."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    s = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    for path, local in (("/r", None), ("/r/base", None), ("/r/base/arm", (0, 0, 0.5)), ("/r/base/arm/hand", (0.3, 0, 0))):
        x = UsdGeom.Xform.Define(s, path)
        if local:
            UsdGeom.XformCommonAPI(x).SetTranslate(Gf.Vec3d(*local))
    UsdPhysics.ArticulationRootAPI.Apply(s.GetPrimAtPath("/r"))
    for b in ("/r/base", "/r/base/arm", "/r/base/arm/hand"):
        UsdPhysics.RigidBodyAPI.Apply(s.GetPrimAtPath(b))
    j = UsdPhysics.RevoluteJoint.Define(s, "/r/j1")
    j.CreateBody0Rel().SetTargets(["/r/base"])
    j.CreateBody1Rel().SetTargets(["/r/base/arm"])
    j.CreateAxisAttr("Z")
    j.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.5))
    f = UsdPhysics.FixedJoint.Define(s, "/r/j2")
    f.CreateBody0Rel().SetTargets(["/r/base/arm"])
    f.CreateBody1Rel().SetTargets(["/r/base/arm/hand"])
    f.CreateLocalPos0Attr(Gf.Vec3f(0.3, 0, 0))
    return s


def test_forward_kinematics_through_moving_and_fixed_joints():
    from cognitive3d_isaac.usd_joints import StageJoints

    sj = StageJoints(_robot_stage())
    (art,) = sj.articulations
    root_p, root_q = np.array([[1.0, 0, 0]]), np.array([[0.0, 0, 0, 1]])
    p, q = C.body_pose(art, "/r/base/arm/hand", root_p, root_q, {"j1": np.array([np.pi / 2])})
    assert np.allclose(p, [[1.0, 0.3, 0.5]]) and np.allclose(C.quat_to_mat(q[0]) @ [1, 0, 0], [0, 1, 0])
    p0, _ = C.body_pose(art, "/r/base/arm/hand", root_p, root_q, {"j1": np.array([0.0])})
    assert np.allclose(p0, [[1.3, 0, 0.5]])
    assert C.body_of(sj, "/r/base/arm/hand") == "/r/base/arm/hand" and C.match_prim(sj.stage, "/r", "(base/)?arm") == "/r/base/arm"
    rp, rq = C.relative(sj, "/r/base/arm", "/r/base/arm/hand")
    assert np.allclose(rp, [0.3, 0, 0]) and np.allclose(rq, [0, 0, 0, 1])


def test_chained_poses_compose_as_geometry_does():
    p, q = g.compose(np.zeros(3), np.array([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]), np.array([1.0, 0, 0]),
                     np.array([0, 0, 0, 1.0]))
    assert np.allclose(p, [0, 1, 0])


# -- the stand-in for C3D


def test_the_stand_in_keeps_one_chunk_per_seq_and_refuses_as_the_gateway():
    from cognitive3d_isaac.c3d import C3D, C3DRefused
    from fake_c3d import FakeC3D

    fake = FakeC3D()
    try:
        c3d = C3D(fake.url, fake.url, fake.dev_keys["d"][0], "d", "o", "k")
        bodies = chunk_bodies()
        for b in bodies + bodies[:1]:
            c3d.send_camera(b)
        assert sorted(fake.cameras) == [(HEADER["sessionId"], "table_cam", 0), (HEADER["sessionId"], "table_cam", 1)]
        assert fake.routes() == ["camera"] * 3
        with pytest.raises(C3DRefused, match="format_version"):
            c3d.send_camera(_edit(bodies[0], lambda m: setattr(m, "formatVersion", "1.0")))
    finally:
        fake.close()
