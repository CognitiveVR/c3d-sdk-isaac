"""The importer without Isaac Sim (CI), against the stand-in for C3D (fake_c3d.py): fixtures uploaded, then imported
back both ways. Copies are bit-identical; rebuilds hold what the recipe carries bit-exact and poses within the pose
stream's steps, and read back as the reader read the original. Also: finding sessions by tag, links and properties,
re-sends, a version-1 recipe, and outputs never overwritten."""
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

import cognitive3d_isaac.importer as I
from cognitive3d_isaac.importer import find as F, rebuild as RB, write as W
from cognitive3d_isaac.models.build import Model
from cognitive3d_isaac.readers import open_recording
from cognitive3d_isaac.session import recipe as RC
from cognitive3d_isaac.state import Record
from cognitive3d_isaac.uploader import Uploader
from conftest import er_folder
from fake_c3d import Clock, FakeC3D
from test_isaac_lab import StandIn, joints_from_refs
from test_upload import client

FIX = Path(__file__).parent / "fixtures"
ER = ["franka_blocks", "gen3", "go2", "h1", "ur10"]
POS_STEP = 0.5e-4  # half the pose stream's position step, m
ROT_BOUND = 2 * np.arctan(1e-4)  # the pose stream's rotation bound, rad


@pytest.fixture
def fake():
    f = FakeC3D()
    yield f
    f.close()


@pytest.fixture
def record(tmp_path):
    r = Record(tmp_path / "state.sqlite3")
    yield r
    r.close()


def uploader(fake, record, tmp_path, **kw):
    clock = Clock()
    kw = {"models": "boxes", "cache": tmp_path / "cache", "log": lambda m: None, "sleep": clock.sleep, "clock": clock,
          **kw}
    return Uploader(client(fake.url, clock), record, **kw)


def reader(fake):
    clock = Clock()
    return client(fake.url, clock)


def er_copy(tmp_path, folder):
    """The fixture's folder, copied: the importer's tests never read the repo's files in place."""
    dst = tmp_path / "src" / folder
    shutil.copytree(er_folder(folder), dst)
    return next(dst.glob("*.hdf5"))


def angle(a, b):
    """Rotation angle between xyzw or wxyz quaternions (..., 4), sign-free."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    b = b * np.sign((a * b).sum(axis=-1, keepdims=True))
    return 2 * 2 * np.arctan2(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))


def same_group(a, b):
    """Two HDF5 groups hold the same datasets, byte for byte, and the same attributes."""
    assert dict(a.attrs) == dict(b.attrs) or all(np.array_equal(a.attrs[k], b.attrs[k]) for k in a.attrs)
    names = []
    a.visit(names.append)
    for n in names:
        if isinstance(a[n], h5py.Dataset):
            x, y = a[n][()], b[n][()]
            assert (x == y) if isinstance(x, bytes) else x.tobytes() == y.tobytes(), n
            assert dict(a[n].attrs) == dict(b[n].attrs), n


# -- Episode Recorder


@pytest.mark.parametrize("folder", ER)
def test_episode_recorder_files_come_back_copied_and_rebuilt(folder, fake, record, tmp_path):
    path = er_copy(tmp_path, folder)
    res = uploader(fake, record, tmp_path).upload(path)
    assert res.status == "uploaded", res.reason
    c3d = reader(fake)

    copied = I.run(c3d, record, tmp_path / "copied", links=res.sessions, log=lambda m: None)
    assert [e.how for e in copied.episodes] == ["copied"] * len(res.sessions) and not copied.failed
    with h5py.File(path) as src, h5py.File(copied.outputs[0]) as dst:
        for e in copied.episodes:
            same_group(src["episodes"][e.key], dst["episodes"][e.written_as])
        same_group(src["manifest"], dst["manifest"])
    assert (tmp_path / "copied" / "stage_snapshot.usd").is_file()

    rebuilt = I.run(c3d, record, tmp_path / "rebuilt", links=res.sessions, rebuild=True, log=lambda m: None)
    assert [e.how for e in rebuilt.episodes] == ["rebuilt"] * len(res.sessions), rebuilt.failed
    out = Path(rebuilt.outputs[0])
    with h5py.File(path) as src, h5py.File(out) as dst:
        assert dst.attrs["num_episodes"] == len(res.sessions)
        for e in rebuilt.episodes:
            a, b = src["episodes"][e.key], dst["episodes"][e.key]
            assert {k: a.attrs[k] for k in a.attrs} == {k: b.attrs[k] for k in b.attrs}
            names = []
            a.visit(lambda n: names.append(n) if isinstance(a[n], h5py.Dataset) else None)
            for n in names:
                assert b[n].dtype == a[n].dtype and b[n].shape == a[n].shape and dict(b[n].attrs) == dict(a[n].attrs)
                if n.startswith("meta/time/"):
                    assert b[n][()].tobytes() == a[n][()].tobytes(), n
                elif n.endswith(("position", "positions")):  # errors add up along a robot's chain of joints
                    assert np.isfinite(b[n][()]).all() and np.abs(b[n][()] - a[n][()]).max() < 3e-4, n
                elif n.endswith(("orientation", "orientations")):
                    assert np.isfinite(b[n][()]).all() and np.degrees(angle(a[n][()], b[n][()])).max() < 0.04, n
    # read back as the reader read the original: the same objects, roots within the steps, joints to match
    shutil.copy(path.parent / "stage_snapshot.usd", out.parent / "stage_snapshot.usd")
    with open_recording(path) as orig, open_recording(out) as back:
        assert back.keys == orig.keys
        for k in orig.keys:
            a, b = orig.episode(k), back.episode(k)
            assert np.array_equal(a.t_us, b.t_us)
            for oa, ob in zip(a.objects, b.objects):
                assert (oa.id, oa.kind) == (ob.id, ob.kind)
                assert np.abs(oa.root[:, :3] - ob.root[:, :3]).max() < 1e-4, oa.id
                assert angle(oa.root[:, 3:], ob.root[:, 3:]).max() < 2 * ROT_BOUND, oa.id
                if oa.q is not None and oa.q.size:
                    err = np.abs(np.angle(np.exp(1j * (oa.q - ob.q))))
                    assert err.max() < 1e-3, (oa.id, err.max())


# -- Isaac Lab (Isaac Lab's part stood in; the robot rigged with random frames and axes)

TASK = "Isaac-Velocity-Rough-AnymalD"


def lab():
    return StandIn(TASK, {"robot": joints_from_refs(TASK, "robot")}, terrain_seed=None)


def _rigid(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = rng.normal(scale=0.3, size=3)
    return m


def lab_models(tmp_path):
    def build_all(recordings, mode, cache=None, *a, **k):
        out = []
        for rec in recordings:
            ep = rec.episode(rec.keys[0])
            [robot] = ep.objects
            rng = np.random.default_rng(7)
            rig = {"mesh": "anymal_x", "root": "base", "links": [{"j": 0, "link": "base", "type": "root"}] + [
                {"j": i, "link": f"link_{j.name}", "parent": "base", "joint": j.name, "type": j.kind,
                 "axis": list(rng.normal(size=3)), "pre": _rigid(rng).tolist(),
                 "post": _rigid(rng).tolist() if i % 2 else None} for i, j in enumerate(robot.joints, start=1)]}
            d = tmp_path / "scene_model"
            d.mkdir(exist_ok=True)
            (d / "settings.json").write_text(json.dumps({"sceneName": TASK}))
            out.append([Model("scene", "scene", "scene_x", "full", d, ["settings.json"]),
                        Model("robot", robot.id, "anymal_x", "full", d, [], rig)])
        return out
    return build_all


def lab_file(tmp_path, name="anymal_newton.hdf5"):
    dst = tmp_path / "src" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIX / "isaac_lab" / "anymal_newton.hdf5", dst)
    return dst


@pytest.mark.parametrize("recipe", ["basic", "full"])
def test_isaac_lab_datasets_come_back_copied_and_rebuilt(recipe, fake, record, tmp_path, monkeypatch):
    import cognitive3d_isaac.models.build as MB

    monkeypatch.setattr(MB, "build_all", lab_models(tmp_path))
    path = lab_file(tmp_path)
    res = uploader(fake, record, tmp_path, lab=lab(), recipe=recipe).upload(path)
    assert res.status == "uploaded", res.reason
    c3d = reader(fake)

    copied = I.run(c3d, record, tmp_path / "copied.hdf5", where=["recorder=isaaclab"], log=lambda m: None)
    assert [e.how for e in copied.episodes] == ["copied"] * 3
    with h5py.File(path) as src, h5py.File(copied.outputs[0]) as dst:
        for e in copied.episodes:
            same_group(src["data"][e.key], dst["data"][e.written_as])
        assert dst["data"].attrs["env_args"] == src["data"].attrs["env_args"]
        assert dst["data"].attrs["total"] == src["data"].attrs["total"]
        assert dst.attrs["format_version"] == src.attrs["format_version"]

    rebuilt = I.run(c3d, record, tmp_path / "rebuilt.hdf5", where=["recorder=isaaclab"], rebuild=True,
                    log=lambda m: None)
    assert [e.how for e in rebuilt.episodes] == ["rebuilt"] * 3, rebuilt.failed
    assert any("--validate_states" in n for n in rebuilt.episodes[0].notes) == (recipe == "basic")
    assert not any("isn't rebuilt" in n or "version 3" in n for n in rebuilt.episodes[0].notes)
    with h5py.File(path) as src, h5py.File(rebuilt.outputs[0]) as dst:
        assert dst["data"].attrs["total"] == src["data"].attrs["total"]
        assert json.loads(dst["data"].attrs["env_args"]) == json.loads(src["data"].attrs["env_args"])
        for e in rebuilt.episodes:
            a, b = src["data"][e.key], dst["data"][e.written_as]
            assert dict(a.attrs) == dict(b.attrs)
            names = []
            a.visit(lambda n: names.append(n) if isinstance(a[n], h5py.Dataset) else None)
            assert {"obs", "processed_actions"} <= set(names)
            for n in names:  # every dataset but the poses comes back exact; basic leaves out the velocities
                if n in ("states/articulation/robot/root_pose", "states/articulation/robot/joint_position"):
                    continue
                if recipe == "basic" and n.startswith("states/") and n.endswith("_velocity"):
                    assert n not in b
                    continue
                assert b[n].dtype == a[n].dtype and b[n][()].tobytes() == a[n][()].tobytes(), n
            ra, rb = a["states/articulation/robot/root_pose"][()], b["states/articulation/robot/root_pose"][()]
            assert np.abs(ra[:, :3] - rb[:, :3]).max() <= POS_STEP + 1e-6
            assert angle(ra[:, 3:], rb[:, 3:]).max() <= ROT_BOUND + 1e-6
            assert np.array_equal(np.sign(ra[:, 3:]) * (np.abs(ra[:, 3:]) > 1e-3),
                                  np.sign(rb[:, 3:]) * (np.abs(ra[:, 3:]) > 1e-3))  # the same sign as recorded
            qa, qb = a["states/articulation/robot/joint_position"][()], b["states/articulation/robot/joint_position"][()]
            assert np.abs(qa - qb).max() < 1e-3, np.abs(qa - qb).max()
    with open_recording(rebuilt.outputs[0], lab=lab()) as back:
        assert back.facts["physics"] == "newton" and len(back.keys) == 3


# -- finding sessions


def test_sessions_are_found_by_tag_links_and_properties(fake, record, tmp_path):
    res = uploader(fake, record, tmp_path).upload(er_copy(tmp_path, "go2"))
    c3d = reader(fake)
    a, b, c = res.sessions
    fake.sessions[b]["properties"]["c3d.session_tag.good"] = True
    fake.sessions["1794000000_other-0"] = {"properties": {"c3d.sessionname": "not ours"}, "events": [],
                                           "scene": "scene-1", "version": 1}
    found, skipped = F.find(c3d, tag="good")
    assert [f.id for f in found] == [b] and not skipped
    link = f"https://replay.example.com/project/719?sessionIds=%5B%22{a}%22%2C%22{c}%22%5D"
    found, skipped = F.find(c3d, links=[link, b, "1794000000_other-0"])
    assert [f.id for f in found] == [a, c, b] and [s for s, _ in skipped] == ["1794000000_other-0"]
    found, _ = F.find(c3d, links=[link, b], tag="good")
    assert [f.id for f in found] == [b]
    found, _ = F.find(c3d, where=["episode=episode_00002", "recorder=episode_recorder"])
    assert [f.id for f in found] == [c]
    found, skipped = F.find(c3d, links=["1794000001_nobody-0"])
    assert not found and "no such session" in skipped[0][1]
    with pytest.raises(F.FindError, match="neither"):
        F.session_ids(["hello"])
    with pytest.raises(F.FindError, match="say which sessions"):
        F.find(c3d)


def test_filters_are_the_dashboards():
    assert F.filters("good", ["outcome=aborted", "episode_index=2", "c3d.isaac.nonfinite=true"]) == [
        {"field": {"fieldParent": "session", "nestedFieldName": "booleanSessionProp", "path": "c3d.session_tag.good"},
         "op": "eq", "value": True},
        {"field": {"fieldParent": "session", "nestedFieldName": "textualSessionProp", "path": "c3d.isaac.outcome"},
         "op": "eq", "value": "aborted"},
        {"field": {"fieldParent": "session", "nestedFieldName": "numericalSessionProp",
                   "path": "c3d.isaac.episode_index"}, "op": "eq", "value": 2},
        {"field": {"fieldParent": "session", "nestedFieldName": "booleanSessionProp", "path": "c3d.isaac.nonfinite"},
         "op": "eq", "value": True}]


# -- re-sends, old recipes, outputs


def test_a_resent_session_imports_once(fake, record, tmp_path):
    """A re-send into the same scene version overwrites; one into another version is a second copy of the recipe,
    which import reads once."""
    path = er_copy(tmp_path, "gen3")
    up = uploader(fake, record, tmp_path)
    res = up.upload(path)
    sid = res.sessions[0]
    ours = [dict(d) for d in fake.freeform if d["sessionid"] == sid]
    up.upload(path, resend=True)
    assert [d for d in fake.freeform if d["sessionid"] == sid] == ours
    fake.freeform += ours  # as if sent again into a new version
    rebuilt = I.run(reader(fake), record, tmp_path / "out", links=[sid], rebuild=True, log=lambda m: None)
    assert [e.how for e in rebuilt.episodes] == ["rebuilt"]
    with h5py.File(path) as src, h5py.File(rebuilt.outputs[0]) as dst:
        key = rebuilt.episodes[0].key
        assert dst["episodes"][key]["meta/time/sim_time"].shape == src["episodes"][key]["meta/time/sim_time"].shape


def test_a_version_one_recipe_is_refused_and_the_rest_go_on(fake, record, tmp_path):
    res = uploader(fake, record, tmp_path).upload(er_copy(tmp_path, "go2"))
    old = res.sessions[0]
    for d in fake.freeform:
        if d["sessionid"] == old:
            d["isaac_recipe"] = [e for e in d["isaac_recipe"] if e["path"] not in ("kinematics", "t0_us")]
            d["isaac_recipe_version"] = 1
    report = I.run(reader(fake), record, tmp_path / "out", links=res.sessions, rebuild=True, log=lambda m: None)
    assert [s for s, _ in report.failed] == [old] and "upload the file again" in report.failed[0][1]
    assert len(report.episodes) == 2
    doc = json.loads(Path(report.manifest).read_text())
    assert doc["failed"][0]["session"] == old and len(doc["episodes"]) == 2
    assert {e["how"] for e in doc["episodes"]} == {"rebuilt"} and all(e["why"] for e in doc["episodes"])


def test_a_version_two_recipe_rebuilds_without_obs_and_says_so(fake, record, tmp_path, monkeypatch):
    import cognitive3d_isaac.models.build as MB

    monkeypatch.setattr(MB, "build_all", lab_models(tmp_path))
    res = uploader(fake, record, tmp_path, lab=lab()).upload(lab_file(tmp_path))
    v2 = ("actions", "initial_state/", "states/")  # what a version 2 recipe kept of an Isaac Lab episode's datasets
    for d in fake.freeform:
        d["isaac_recipe"] = [e for e in d["isaac_recipe"] if e["path"] != "left_out"
                             and ("b64" not in e or e["path"].startswith(v2))]
        d["isaac_recipe_version"] = 2
    rebuilt = I.run(reader(fake), record, tmp_path / "rebuilt.hdf5", links=res.sessions[:1], rebuild=True,
                    log=lambda m: None)
    assert [e.how for e in rebuilt.episodes] == ["rebuilt"], rebuilt.failed
    assert any("before recipe version 3" in n for n in rebuilt.episodes[0].notes)
    with h5py.File(rebuilt.outputs[0]) as dst:
        demo = dst["data"][rebuilt.episodes[0].written_as]
        assert "obs" not in demo and "processed_actions" not in demo and "actions" in demo


def test_an_existing_output_is_never_overwritten(fake, record, tmp_path):
    res = uploader(fake, record, tmp_path).upload(er_copy(tmp_path, "go2"))
    out = tmp_path / "out"
    out.mkdir()
    (out / "import.json").write_text("mine")
    with pytest.raises(W.OutputExists, match="won't overwrite"):
        I.run(reader(fake), record, out, links=res.sessions, log=lambda m: None)
    assert sorted(p.name for p in out.iterdir()) == ["import.json"] and (out / "import.json").read_text() == "mine"


def test_a_file_found_in_a_named_folder_is_copied(fake, tmp_path):
    first = Record(tmp_path / "a.sqlite3")
    res = uploader(fake, first, tmp_path).upload(er_copy(tmp_path, "h1"))
    first.close()
    elsewhere = Record(tmp_path / "b.sqlite3")  # another machine's record: it has never seen the file
    try:
        report = I.run(reader(fake), elsewhere, tmp_path / "out", links=res.sessions[:1],
                       folders=[tmp_path / "src"], log=lambda m: None)
        assert [e.how for e in report.episodes] == ["copied"]
        again = I.run(reader(fake), elsewhere, tmp_path / "out2", links=res.sessions[:1], log=lambda m: None)
        assert [e.how for e in again.episodes] == ["copied"]  # the record has seen it there now
    finally:
        elsewhere.close()
    third = Record(tmp_path / "c.sqlite3")
    try:
        nowhere = I.run(reader(fake), third, tmp_path / "out3", links=res.sessions[:1], log=lambda m: None)
        assert [e.how for e in nowhere.episodes] == ["rebuilt"] and "wasn't found here" in nowhere.episodes[0].why
    finally:
        third.close()


def test_recipe_read_keeps_one_copy_of_a_resent_part():
    items = {"actions": np.arange(12, dtype=np.float32).reshape(6, 2), "env_args": {"a": 1}}
    parts = RC.parts(items, "sid", cap=2_000)
    back = RC.read(RC.merge(parts + parts))
    assert back["actions"].tobytes() == items["actions"].tobytes() and back["env_args"] == {"a": 1}


def test_wire_frames_turn_back():
    rng = np.random.default_rng(1)
    p, q = rng.normal(size=(5, 3)), rng.normal(size=(5, 4))
    from cognitive3d_isaac.session import wire as Wi
    assert np.allclose(RB.from_wire_pos(Wi.pos(p)), p) and np.allclose(RB.from_wire_quat(Wi.quat(q)), q)


def test_a_session_sent_into_two_scene_versions_is_rebuilt_from_the_recipes_version(fake, record, tmp_path):
    """On dev, a Gen3 session held blocks in four scene versions (box models once, full models later), and the
    stream's manifest named an older send's version: the recipe names the version its rigs encoded."""
    path = er_copy(tmp_path, "gen3")
    res = uploader(fake, record, tmp_path).upload(path)
    s0, s1 = res.sessions[:2]
    [(vid, mid)] = list(fake.pose[s0])
    fake.pose[s0][(99999, mid)] = dict(fake.pose[s1][(vid, mid)])  # another send's blocks, named last
    from cognitive3d_isaac.pose import stream as S
    [held] = S.read(fake.pose_stream(s0))
    assert held.manifest[mid]["versionId"] == 99999  # the manifest names the other send's version
    rebuilt = I.run(reader(fake), record, tmp_path / "out", links=[s0], rebuild=True, log=lambda m: None)
    assert [e.how for e in rebuilt.episodes] == ["rebuilt"], rebuilt.failed
    out = Path(rebuilt.outputs[0])
    shutil.copy(path.parent / "stage_snapshot.usd", out.parent / "stage_snapshot.usd")
    with open_recording(path) as orig, open_recording(out) as back:
        a, b = orig.episode(back.keys[0]), back.episode(back.keys[0])
        assert np.abs(a.objects[0].root[:, :3] - b.objects[0].root[:, :3]).max() < 1e-4
        assert np.abs(np.angle(np.exp(1j * (a.objects[0].q - b.objects[0].q)))).max() < 1e-3
