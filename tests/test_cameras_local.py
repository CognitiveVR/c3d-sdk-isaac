"""Camera images from a real Isaac Lab file (local only: `tools/test_isaac.sh`). The fixture
stack_visuomotor.hdf5 was recorded by Isaac Lab's own recorder with two cameras, one fixed (table_cam) and one on the
Franka's hand (wrist_cam); its answer key (truth/stack_visuomotor.cameras.npz) holds what Isaac Lab itself reported
after each reset and step: the table camera's pose, the physics pose of the hand and the wrist camera's transform in it
as spawned, and the first images. Checked here: which frames show which state, every frame's pose, Isaac Lab's own
camera conventions, and an upload whose chunks, encoded by Isaac Sim's own encoder, decode back to the file's frames
(with an ffmpeg on the PATH to decode them; without one, the chunks are checked but not decoded)."""
import dataclasses
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.isaac
pytest.importorskip("isaaclab")
from cognitive3d_isaac import cameras as C, geometry as g  # noqa: E402
from cognitive3d_isaac.readers import open_recording  # noqa: E402
from cognitive3d_isaac.readers.isaac_lab_task import IsaacLab  # noqa: E402
from cognitive3d_isaac.session import camera as CAM  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
DECODER = shutil.which("ffmpeg")
FILE = FIX / "isaac_lab" / "stack_visuomotor.hdf5"
KEY = np.load(FIX / "truth" / "stack_visuomotor.cameras.npz")


def expected(name, idx):
    """Isaac Lab's pose for the camera's ROS optical frame at answer-key entries idx."""
    if f"{name}_body_pos" in KEY:  # on a link: the body's physics pose, then the camera as spawned in it (OpenGL)
        p, q = g.compose(KEY[f"{name}_body_pos"][idx], KEY[f"{name}_body_quat"][idx], KEY[f"{name}_local"][:3],
                         KEY[f"{name}_local"][3:])
        return p, C.mat_to_quat(C.quat_to_mat(q) @ C.FLIP)
    return KEY[f"{name}_pos"][idx], KEY[f"{name}_quat"][idx]


def test_both_cameras_are_read_with_their_field_of_view():
    with open_recording(FILE) as rec:
        assert rec.facts["cameras"] == ["table_cam", "wrist_cam"] and not rec.notes
        ep = rec.episode("demo_0")
        for cam in ep.cameras:
            assert (cam.n, cam.width, cam.height) == (60, 200, 200)
            assert round(cam.hfov, 3) == round(cam.vfov, 3) == 47.169  # focal length 24, aperture 20.955, square image


def test_frame_k_is_the_image_of_the_state_after_step_k_minus_1_one_step_before_sample_k():
    with open_recording(FILE) as rec:
        ep = rec.episode("demo_0")
        step_us = round(rec.facts["step_s"] * 1e6)
        for cam in ep.cameras:
            assert (cam.t_us == ep.t_us - step_us).all()
            # the key's images were taken after the first reset and after each step: entry t is obs[t]
            frames = cam.read(0, len(KEY[f"{cam.name}_rgb"]))
            assert (frames == KEY[f"{cam.name}_rgb"]).all()


def test_every_frames_pose_is_where_isaac_lab_had_the_camera():
    with open_recording(FILE) as rec:
        base = 0
        for ep in rec.episodes():
            for cam in ep.cameras:
                p, q = expected(cam.name, np.arange(base, base + cam.n))
                err_mm = np.linalg.norm(cam.pose[:, :3] - p, axis=1).max() * 1000
                err_deg = np.degrees(2 * np.arccos(np.abs(np.sum(cam.pose[:, 3:] * q, axis=1)).clip(0, 1))).max()
                assert err_mm < 1 and err_deg < 0.1, (ep.key, cam.name, err_mm, err_deg)
            base += ep.properties["num_samples"]


@pytest.mark.parametrize("convention", ["ros", "opengl", "world"])
def test_offsets_turn_into_opengl_as_isaac_lab_turns_them(convention):
    import torch
    from isaaclab.utils.math import convert_camera_frame_orientation_convention

    rng = np.random.default_rng(3)
    q = rng.normal(size=(20, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    theirs = convert_camera_frame_orientation_convention(torch.tensor(q, dtype=torch.float32), origin=convention,
                                                         target="opengl").numpy()  # float32, as Isaac Lab runs it
    for a, b in zip(q, theirs):
        ours = C.to_opengl(a, convention)
        assert abs(abs(ours @ b) - 1) < 1e-6


class Edited(IsaacLab):
    """Isaac Lab's task, with its camera terms changed by `edit` (each term's dict -> the dict to use)."""

    def __init__(self, edit):
        self.edit = edit

    def task(self, name, packages=()):
        t = super().task(name, packages)
        return dataclasses.replace(t, cameras=[self.edit(dict(c)) for c in t.cameras])


@pytest.mark.parametrize("edit, words", [
    (lambda c: {**c, "normalize": True} if c["name"] == "table_cam" else c,
     "camera table_cam left out: its images are normalized for the policy"),
    (lambda c: {**c, "kind": "depth"} if c["name"] == "table_cam" else c,
     "camera table_cam left out: its depth images aren't sent"),
    (lambda c: {**c, "prim_path": "{ENV_REGEX_NS}/Lamp/table_cam"} if c["name"] == "table_cam" else c,
     "camera table_cam left out: it hangs under {ENV_REGEX_NS}/Lamp, which isn't the env or anything the file records"),
    (lambda c: {**c, "spawn": None} if c["name"] == "wrist_cam" else c,
     "camera wrist_cam left out: it's a camera the task's assets already hold"),
    (lambda c: {**c, "term": "nothing"} if c["name"] == "wrist_cam" else c,
     "camera wrist_cam: its images (nothing) aren't in the file"),
])
def test_a_camera_that_cant_be_used_is_left_out_with_why_and_the_rest_goes(edit, words):
    with open_recording(FILE, lab=Edited(edit)) as rec:
        assert any(n.startswith(words) for n in rec.notes), rec.notes
        assert len(rec.facts["cameras"]) == 1 and len(rec.episode("demo_0").cameras) == 1


def test_an_upload_sends_each_camera_as_chunks_that_decode_back_to_the_files_frames(tmp_path):
    import h5py

    from cognitive3d_isaac.c3d import C3D
    from cognitive3d_isaac.state import Record
    from cognitive3d_isaac.uploader import Uploader
    from fake_c3d import Clock, FakeC3D

    fake, clock = FakeC3D(), Clock()
    record = Record(tmp_path / "state.sqlite3")
    try:
        c3d = C3D(fake.url, fake.url, fake.dev_keys["d"][0], "d", "o", "k", sleep=clock.sleep, clock=clock)
        up = Uploader(c3d, record, models="boxes", cache=tmp_path / "cache", log=print, sleep=clock.sleep, clock=clock)
        path = tmp_path / FILE.name
        shutil.copy(FILE, path)
        os.utime(path, ns=(1_794_500_000_000_000_000,) * 2)
        res = up.upload(path)
        assert res.status == "uploaded", res
        routes = [r for r in fake.routes() if r in ("pose", "camera", "recipe", "events")]
        for k in range(2):  # per session: pose parts, its two cameras' chunks, the recipe, then events last
            one = routes[routes.index("pose"):routes.index("events") + 1]
            assert one.count("camera") == 2 and one.index("camera") > max(i for i, r in enumerate(one) if r == "pose")
            assert one.index("recipe") > max(i for i, r in enumerate(one) if r == "camera") and one[-1] == "events"
            routes = routes[routes.index("events") + 1:]
        assert len(fake.cameras) == 4
        with h5py.File(FILE) as f:
            for (sid, cam, seq), body in fake.cameras.items():
                assert CAM.problem(body) is None and seq == 0
                m = CAM.schema().CameraPayload.from_bytes_packed(body)
                demo = f["data"][f"demo_{sid.rsplit('-', 1)[1]}"]
                orig = demo["obs"][cam][()]
                assert len(orig) == len(m.frames) == 60 and sorted(f.seq for f in m.frames) == list(range(60))
                if DECODER:  # a decoder for the check only: the plugin carries none
                    r = subprocess.run([DECODER, "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "pipe:0",
                                        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], input=bytes(m.data),
                                       capture_output=True, check=True)
                    back = np.frombuffer(r.stdout, np.uint8).reshape(-1, 200, 200, 3)
                    mse = np.mean((back.astype(np.float64) - orig) ** 2)
                    assert len(back) == len(orig) and 10 * np.log10(255 ** 2 / mse) >= 30
                props = fake.sessions[sid]["properties"]
                assert props["c3d.isaac.cameras"] == "table_cam,wrist_cam"
                assert props[f"c3d.isaac.camera.{cam}.codec"] == "h264"
    finally:
        record.close()
        fake.close()
