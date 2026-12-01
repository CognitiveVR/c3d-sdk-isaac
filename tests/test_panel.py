"""The extension panel's logic (CI), without Kit: the rows of the Uploads tab and their buttons, the two keys,
folders and their one confirmation, the models setting, Check, and the background worker uploading against the
stand-in for C3D. test_extension (in Isaac Sim, tools/test_ext.sh) drives the real window."""
import os
import shutil
import time
from pathlib import Path

import pytest

from cognitive3d_isaac import account as A
from cognitive3d_isaac.panel import Panel, Worker
from cognitive3d_isaac.state import Record
from cognitive3d_isaac.watcher import Watcher
from conftest import er_folder
from fake_c3d import FakeC3D
from test_account import APP_KEY, DEV_KEY, ORG_KEY, PROJECT_KEY, Keyring  # noqa: F401

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def fake():
    f = FakeC3D()
    f.read_keys = {ORG_KEY: ("org", 5), PROJECT_KEY: ("project", 719)}
    f.orgs = {5: [{"id": 718, "name": "Arms"}, {"id": 719, "name": "Robots"}]}
    f.data_keys = {719: [{"id": 2, "apiKey": APP_KEY, "valid": True, "createdAt": 2}]}
    f.dev_keys = {DEV_KEY: (719, None)}
    yield f
    f.close()


@pytest.fixture
def panel(tmp_path):
    p = Panel(tmp_path / "state.sqlite3", env={}, kr=Keyring())
    yield p
    p.close()


def sign_in(panel, fake):
    """Settings > API keys: the two project keys, then the organization key."""
    panel.env = {"C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url}  # a developer's hosts; users have the built-in pair
    panel.save_keys(DEV_KEY, APP_KEY)
    return panel.save_org_key(ORG_KEY)


def er(name, where):
    shutil.copytree(er_folder(name), where / name)
    path = next((where / name).glob("*.hdf5"))
    os.utime(path, (0, 0))
    return path


def test_three_keys_and_save(panel, fake):
    acct, said = panel.account()
    assert said == ("Uploads need the Developer Key, the Application Key and the organization key: enter them "
                    "below") and not panel.ready()
    panel.env = {"C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url}
    with pytest.raises(A.SignInError, match="Enter both keys"):
        panel.save_keys(DEV_KEY, "")
    with pytest.raises(A.SignInError, match="refused the Developer Key"):
        panel.save_keys("wrong-0123456789abcdefgh", APP_KEY)
    with pytest.raises(A.SignInError, match="isn't the one Cognitive3D has for Robots"):
        panel.save_keys(DEV_KEY, "other-0123456789abcdOTHR")
    panel.save_keys(DEV_KEY, APP_KEY)
    acct, said = panel.account()
    assert said == "Uploads need the organization key: enter it below" and not panel.ready()
    assert panel.keys_note() == "Uploads need the organization key: enter it in Settings > API keys below."
    panel.save_org_key(ORG_KEY)
    acct, said = panel.account()
    assert said == "Uploading to Robots (project 719); keys saved" and panel.ready()
    assert "C3D_" not in said and DEV_KEY not in said and ORG_KEY not in said


def test_rows_say_where_each_file_stands_and_offer_one_action(panel, fake, tmp_path):
    sign_in(panel, fake)
    r = panel.record
    files = {}
    for status in ("new", "queued", "uploading", "uploaded", "failed", "skipped"):
        p = tmp_path / f"{status}.hdf5"
        p.write_bytes(status.encode())
        files[status] = r.see(p, str(tmp_path))
    r.put_file(files["new"], status="new", hold="confirm", reason="waiting for confirmation")
    r.queue(files["queued"])
    r.put_file(files["uploading"], status="uploading", stage="sending", progress="2/3", recorder="isaaclab")
    r.put_file(files["uploaded"], status="uploaded", recorder="episode_recorder", episodes=1)
    r.put_sessions(files["uploaded"], {"scene_id": "s", "version": 1}, [{"id": "17_isaac-ab-0", "name": "a · episode 0"}])
    r.put_file(files["failed"], status="failed", reason="HTTP 400: nope")
    r.put_file(files["skipped"], status="skipped", reason="not an HDF5 file")
    growing = tmp_path / "growing.hdf5"
    growing.write_bytes(b"x")
    r.pending(growing, str(tmp_path))
    rows = {row.name: row for row in panel.rows()}
    assert (rows["new.hdf5"].label, rows["new.hdf5"].action) == ("Not uploaded", "Upload")
    assert (rows["queued.hdf5"].label, rows["queued.hdf5"].action) == ("Queued", None)
    assert (rows["uploading.hdf5"].label, rows["uploading.hdf5"].recorder) == ("Uploading 2/3", "Isaac Lab")
    up = rows["uploaded.hdf5"]
    assert (up.label, up.action, up.color, up.reason) == ("Uploaded", "Open in C3D", "good", None)
    assert up.sessions[0].link == A.replay_link(fake.url, 719, "17_isaac-ab-0")
    assert (rows["failed.hdf5"].action, rows["failed.hdf5"].reason, rows["failed.hdf5"].color) == \
        ("Retry", "HTTP 400: nope", "bad")
    assert (rows["skipped.hdf5"].label, rows["skipped.hdf5"].action) == ("Not uploaded", None)
    assert (rows["growing.hdf5"].action, rows["growing.hdf5"].reason) == (None, "still writing")
    empty = tmp_path / "empty.hdf5"  # a recording with no episodes: nothing to upload, no Upload
    empty.write_bytes(b"empty")
    r.put_file(r.see(empty, str(tmp_path)), status="new", hold="empty", reason="no episodes: none was recorded")
    row = {row.name: row for row in panel.rows()}["empty.hdf5"]
    assert (row.label, row.action, row.state, row.why) == ("Not uploaded", None, "held",
                                                           "Not uploaded: no episodes: none was recorded")
    assert panel.act(up) == up.sessions[0].link
    panel.act(rows["failed.hdf5"])
    panel.act(rows["new.hdf5"])
    assert r.file(files["failed"])["status"] == "queued" and r.file(files["new"])["hold"] is None


def test_folders_their_modes_and_the_one_confirmation(panel, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    er("gen3", runs)
    assert panel.watching() == "No folders watched yet: add one in Settings"
    waiting = panel.add_folder(runs)
    assert len(waiting) == 1 and panel.watching() == "Watching 1 folder: runs (auto)"
    panel.set_mode(runs, "manual")
    assert panel.folders()[0]["mode"] == "manual"
    panel.confirm(waiting)
    assert [row.label for row in panel.rows()] == ["Queued"]
    panel.remove_folder(runs)
    assert panel.folders() == []
    with pytest.raises(ValueError):
        panel.add_folder(runs, mode="sometimes")
    with pytest.raises(ValueError, match="Enter a folder"):
        panel.add_folder("  ")
    assert panel.folders() == []


def test_the_models_setting_and_check(panel, fake):
    assert panel.models() == "full"
    panel.set_models("boxes")
    assert panel.models() == "boxes"
    with pytest.raises(ValueError):
        panel.set_models("fancy")
    sign_in(panel, fake)
    checks = {c.name: c for c in panel.check()}
    assert checks["Developer Key"].level == "ok" and checks["Application Key belongs to the project"].level == "ok"
    assert checks["Organization key"].level == "ok" and checks["Organization key"].detail.endswith(
        "reads Robots (719), for uploads and import")


def test_the_session_name_setting(panel):
    assert panel.session_name() == ""
    panel.set_session_name("  run 4 ")
    assert panel.session_name() == "run 4"
    with pytest.raises(ValueError, match="at most 128 bytes"):
        panel.set_session_name("x" * 129)
    assert panel.session_name() == "run 4"
    panel.set_session_name("")
    assert panel.session_name() == ""


def test_the_server_setting(panel, fake):
    """Cognitive3D's own until changed; a refused host keeps the setting; a new one asks for its keys and the worker
    takes it up; the environment sets it for a run."""
    assert panel.server() == ("api.cognitive3d.com", "data.cognitive3d.com", "default")
    with pytest.raises(A.SignInError, match="starts with api."):
        panel.set_server("example.com")
    assert panel.server()[2] == "default"
    assert panel.set_server("api.example.com") == ("api.example.com", "data.example.com")
    assert panel.server() == ("api.example.com", "data.example.com", "settings")
    acct, said = panel.account()
    assert (acct.api_host, acct.data_host) == ("api.example.com", "data.example.com") and said.startswith(
        "Uploads need the Developer Key, the Application Key and the organization key")
    worker = Worker(panel.record.path, env={}, kr=panel.kr)
    _, signature = worker._signature(panel.record)
    assert signature[0][:2] == ("api.example.com", "data.example.com")  # the worker's next look rebuilds on it
    panel.default_server()
    assert panel.server() == ("api.cognitive3d.com", "data.cognitive3d.com", "default")
    panel.env = {"C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url}
    assert panel.server() == (fake.url, fake.url, "environment")
    with pytest.raises(A.SignInError, match="set the server for this run"):
        panel.set_server("api.example.com")


def test_a_file_removed_from_the_list_stays_off_it_and_isnt_uploaded(panel, tmp_path):
    """Remove from list hides the file. One that isn't uploaded is held: neither the queue, a scan of its auto
    folder, adding the folder again nor a switch of project sends it. The file and its sessions stay; new content
    written there is a new recording, listed again. A file being uploaded is refused."""
    from cognitive3d_isaac.state import REMOVED

    r = panel.record
    runs = tmp_path / "runs"
    runs.mkdir()
    gen3 = er("gen3", runs)
    panel.confirm(panel.add_folder(runs))
    done, busy = tmp_path / "done.hdf5", tmp_path / "busy.hdf5"
    done.write_bytes(b"done")
    busy.write_bytes(b"busy")
    hd, hb = r.see(done, str(tmp_path)), r.see(busy, str(tmp_path))
    r.put_file(hd, status="uploaded")
    r.put_sessions(hd, None, [{"id": "isaac-x-0", "episode": "0"}])
    r.put_file(hb, status="uploading")
    rows = {row.name: row for row in panel.rows()}
    assert panel.remove_question(rows["done.hdf5"]) == ("Remove done.hdf5 from the list? The file stays in its folder, "
                                                        "and its sessions stay in Cognitive3D.")
    assert panel.remove_question(rows[gen3.name]).endswith("Cognitive3D. It won't be uploaded.")
    panel.remove(rows["done.hdf5"])
    panel.remove(rows[gen3.name])
    with pytest.raises(ValueError, match="busy.hdf5 is being uploaded"):
        panel.remove(rows["busy.hdf5"])
    assert [row.name for row in panel.rows()] == ["busy.hdf5"]
    hg = r.see(gen3)
    assert r.file(hd)["status"] == "uploaded" and [s["id"] for s in r.file(hd)["sessions"]] == ["isaac-x-0"]
    assert (r.file(hg)["status"], r.file(hg)["hold"], r.file(hg)["reason"]) == ("new", "removed", REMOVED)
    assert r.due() == [] and Watcher(r, None).scan() == [] and r.due() == []
    assert panel.add_folder(runs) == [] and [row.name for row in panel.rows()] == ["busy.hdf5"]
    r.put_setting("target", {"api": "https://api.example", "project": 1})
    r.put_file(hb, status="failed")
    r.switch_to("https://api.example", 2)
    assert r.switched() == [hb] and r.file(hd)["hold"] == "removed"
    done.write_bytes(b"done, and recorded again")
    r.see(done, str(tmp_path))
    assert sorted(row.name for row in panel.rows()) == ["busy.hdf5", "done.hdf5"]


def test_after_a_switch_the_panel_asks_once_and_links_only_this_projects_sessions(panel, fake, tmp_path):
    from cognitive3d_isaac.state import SWITCHED

    sign_in(panel, fake)
    path = er("go2", tmp_path)
    h = panel.record.see(path, str(tmp_path))
    panel.record.put_file(h, status="uploaded")
    panel.record.put_sessions(h, None, [{"id": "isaac-x-0", "episode": "0"}])
    panel.record.switch_to(fake.url, 719)
    [row] = panel.rows()
    assert row.sessions[0].link and row.action == "Open in C3D" and panel.switched() is None
    panel.record.put_setting("target", {"api": fake.url, "project": 718})  # until the worker switches
    [row] = panel.rows()
    assert row.sessions[0].link is None and row.action is None
    assert panel.record.switch_to(fake.url, 719) == [h]
    [row] = panel.rows()
    assert (row.status, row.sessions, row.reason, row.action) == ("new", (), SWITCHED, "Upload")
    assert panel.switched() == "1 file went to another server or project before. Upload it to Robots (project 719) too?"
    panel.leave_switched()
    assert panel.switched() is None and panel.record.file(h)["hold"] == "confirm" and panel.record.due() == []
    panel.record.put_file(h, reason=SWITCHED)
    panel.confirm_switched()
    assert panel.switched() is None and panel.record.due() == [h]


def test_the_uploads_tab_lists_scenes_then_their_files(panel, fake, tmp_path):
    """Files read once when found, grouped by their C3D scene's name (an Isaac Lab task, an Episode Recorder
    stage folder: two folders of one name are one scene, as in C3D); skipped files not listed; files not read yet
    last."""
    from cognitive3d_isaac.panel import model_label
    from cognitive3d_isaac.readers import NotRecorderFile, identify

    sign_in(panel, fake)
    runs, more = tmp_path / "runs", tmp_path / "more"
    gen3 = er("gen3", runs)
    shutil.copytree(er_folder("ur10"), more / "gen3")  # another stage, in a folder named alike
    other = next((more / "gen3").glob("*.hdf5"))
    lab = runs / "lab" / "reach.hdf5"
    lab.parent.mkdir()
    shutil.copy(FIX / "isaac_lab" / "reach_ur10.hdf5", lab)
    (runs / "notes.hdf5").write_bytes(b"not a recorder's")
    for f in (other, lab, runs / "notes.hdf5"):
        os.utime(f, (0, 0))
    assert identify(gen3) == ("episode_recorder", "gen3", str(gen3.parent / "stage_snapshot.usd"),
                              ["episode_00000", "episode_00001", "episode_00002"])  # its episodes, before a read
    assert identify(lab)[:3] == ("isaaclab", "Isaac-Reach-UR10", None)
    from cognitive3d_isaac.readers import open_recording

    with open_recording(gen3) as rec:
        assert identify(gen3)[3] == list(rec.keys)  # the same episodes the full read uploads
    assert identify(lab)[3] == ["demo_0", "demo_1", "demo_2", "demo_3", "demo_4"]
    with pytest.raises(NotRecorderFile):
        identify(runs / "notes.hdf5")

    panel.add_folder(runs, "manual")
    panel.add_folder(more, "manual")
    writing = runs / "writing.hdf5"
    writing.write_bytes(b"...")
    panel.record.pending(writing, str(runs))  # found, not finished: not read yet
    scenes = {s.name: s for s in panel.scenes()}
    assert set(scenes) == {"gen3", "Isaac-Reach-UR10", ""}
    assert panel.scenes()[-1].name == ""  # not read yet goes last
    g = scenes["gen3"]
    assert (g.recorder, g.version, g.link, g.models) == ("Episode Recorder", None, None, ())
    assert sorted(f.shown for f in g.files) == sorted([f"gen3/{gen3.name}", f"gen3/{other.name}"])
    assert g.snapshot.endswith("gen3/stage_snapshot.usd")
    assert scenes["Isaac-Reach-UR10"].recorder == "Isaac Lab task" and scenes["Isaac-Reach-UR10"].snapshot is None
    assert [f.shown for f in scenes["Isaac-Reach-UR10"].files] == ["lab/reach.hdf5"]
    assert [f.shown for f in scenes[""].files] == ["writing.hdf5"]
    assert not [f for s in scenes.values() for f in s.files if f.name == "notes.hdf5"]  # skipped: not listed

    h = panel.record.path_row(gen3)["hash"]
    scene = {"scene_id": "S-1", "version": 3, "version_id": 33}
    panel.record.put_file(h, status="uploaded", scene=scene)
    panel.record.put_sessions(h, scene, [{"id": "s-0", "episode": "episode_0"}])
    panel.record.put_sent("S-1", 3, "gen3_boxes_0bfde9d4")
    panel.record.switch_to(fake.url, 719)
    g = {s.name: s for s in panel.scenes()}["gen3"]
    assert (g.version, g.models, g.sessions) == (3, ("gen3 (boxes)",), 1)
    assert g.link == f"{fake.url}/v3/scenes/S-1/v/3/viewer" and g.last_upload
    assert [e.episode for f in g.files for e in f.sessions] == ["episode_0"]
    assert model_label("franka_3b0c9a1e") == "franka (full)" and model_label("odd") == "odd"
    assert A.dashboard_scene_link("api.example.com", "S-1", 3) == "https://app.example.com/v3/scenes/S-1/v/3/viewer"
    assert panel.status_line() == f"Robots (project 719) · {fake.url} · watching 2 folders"
    assert panel.set_up()


def test_files_from_before_scenes_take_theirs_from_the_record_or_their_header(panel, tmp_path):
    """A file uploaded before files knew their scene takes the name of the C3D scene it went into; a file
    outside any watched folder gets its header read; each once."""
    from cognitive3d_isaac.watcher import read_unread

    r = panel.record
    r.put_scene("isaaclab:Isaac-Reach-UR10", "S-old", "Isaac-Reach-UR10")
    r.put_file("old", path="/gone/reach.hdf5", status="uploaded", scene={"scene_id": "S-old", "version": 2,
                                                                         "version_id": 2})
    r.db.execute("insert into paths (path, hash, first_seen, last_seen) values ('/gone/reach.hdf5', 'old', 1, 1)")
    gen3 = er("gen3", tmp_path)
    h = r.see(gen3)
    r.put_file(h, status="uploaded")
    assert {s.name for s in panel.scenes()} == {""}  # neither known yet: under Not read yet
    tried = set()
    assert read_unread(r, tried) == 2
    scenes = {s.name: s for s in panel.scenes()}
    assert set(scenes) == {"Isaac-Reach-UR10", "gen3"}
    assert scenes["gen3"].snapshot == str(gen3.parent / "stage_snapshot.usd")
    assert read_unread(r, tried) == 0 and r.unread() == []
    notes = tmp_path / "notes.hdf5"
    notes.write_bytes(b"not a recorder's")
    n = r.see(notes)
    r.put_file(n, status="new")
    read_unread(r, set())
    assert r.file(n)["status"] == "skipped" and not [s for s in panel.scenes() if s.name == ""]


def test_each_key_says_whether_it_is_missing_valid_invalid_or_unchecked(panel, fake):
    """Settings > API keys' status icons, from the same questions Check asks."""
    assert panel.key_states() == {k: ("missing", "not saved, and no environment variable sets it")
                                  for k in ("developer", "application", "org")}
    sign_in(panel, fake)
    states = panel.key_states()
    assert {k: v[0] for k, v in states.items()} == {"developer": "valid", "application": "valid", "org": "valid"}
    assert "project 719" in states["developer"][1]
    panel.env = {**panel.env, "C3D_DEVELOPER_API_KEY": "expired-0123456789abcEXPD"}
    fake.dev_keys["expired-0123456789abcEXPD"] = (719, "Key expired.")
    assert panel.key_states()["developer"][0] == "invalid"
    panel.env = {k: v for k, v in panel.env.items() if k != "C3D_DEVELOPER_API_KEY"}
    fake.close()  # Cognitive3D doesn't answer: unknown, never invalid
    states = panel.key_states()
    assert {states["application"][0], states["org"][0]} == {"unknown"} and states["developer"][0] != "invalid"
    assert A.dashboard_home("api.example.com") == "https://app.example.com"


def test_the_task_packages_setting(panel):
    """Module names, in order and each once; a folder or a file is refused and the setting stays."""
    assert panel.task_packages() == []
    panel.set_task_packages(" my_tasks, lab.more  my_tasks ")
    assert panel.task_packages() == ["my_tasks", "lab.more"]
    for bad, why in (("~/code/my_tasks", "not a folder or a file"), ("my_tasks.py", "not a folder or a file"),
                     ("my-tasks", "isn't a module name")):
        with pytest.raises(ValueError, match=why):
            panel.set_task_packages(bad)
    assert panel.task_packages() == ["my_tasks", "lab.more"]
    panel.set_task_packages("")
    assert panel.task_packages() == []


def test_the_worker_hands_the_task_packages_to_its_uploads(panel, fake, monkeypatch, tmp_path):
    """Saving Task packages rebuilds the worker, as the other settings do, and its uploads import them."""
    import cognitive3d_isaac.uploader as U

    given = []

    class Seen(U.Uploader):
        def __init__(self, *a, **kw):
            given.append(tuple(kw.get("task_packages", ())))
            super().__init__(*a, **kw)

    monkeypatch.setattr(U, "Uploader", Seen)
    sign_in(panel, fake)
    worker = Worker(panel.record.path, env={}, kr=panel.kr, scan_s=1, quiet_s=0.2, cache=tmp_path / "cache",
                    notices=False)
    worker.start()
    try:
        assert wait_for(lambda: given == [()], 10), given
        panel.set_task_packages("my_tasks")
        worker.poke()
        assert wait_for(lambda: given == [(), ("my_tasks",)], 10), given
    finally:
        worker.stop()


def test_a_reload_mid_upload_leaves_one_upload_going(panel, fake, tmp_path, monkeypatch):
    """Isaac Sim reloads a changed extension: the old worker is told to stop, but Kit doesn't wait for it,
    and the new one starts at once. The old one stops at its next step and puts the file back; the new one leaves
    the file alone until then, and sends only what's left: no model or session goes twice."""
    import threading

    from cognitive3d_isaac import c3d as C
    from cognitive3d_isaac.state import file_sha256

    runs = tmp_path / "runs"
    runs.mkdir()
    panel.set_models("boxes")
    sign_in(panel, fake)
    panel.add_folder(runs, mode="auto")
    gate, sends, real = threading.Event(), [], C.C3D.upload_model

    def held(self, scene_id, version, mesh, paths):
        sends.append(mesh)
        gate.wait(30)
        return real(self, scene_id, version, mesh, paths)

    monkeypatch.setattr(C.C3D, "upload_model", held)
    path = er("franka_blocks", runs)
    kw = dict(env={}, kr=panel.kr, scan_s=1, quiet_s=0.2, cache=tmp_path / "cache", notices=False)
    old = Worker(panel.record.path, **kw)
    old.start()
    new = None
    try:
        assert wait_for(lambda: len(sends) >= 1, 60), list(old.lines)[-5:]
        old.stop(timeout=0.1)  # Kit's reload: told to stop, not waited for
        new = Worker(panel.record.path, **kw)
        new.start()
        time.sleep(3)  # the new worker looks, and leaves the file to the old one
        assert len(sends) <= 4 and panel.record.file(file_sha256(path))["status"] == "uploading"
        gate.set()
        assert wait_for(lambda: panel.record.file(file_sha256(path))["status"] == "uploaded", 120), \
            list(new.lines)[-5:]
        assert len(sends) == len(set(sends)) and len(fake.sessions) == 3
        assert [r for r in fake.routes() if r == "events"] == ["events"] * 3
    finally:
        gate.set()
        old.stop()
        if new is not None:
            new.stop()


def wait_for(cond, seconds=60):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.2)
    return False


def test_the_worker_uploads_in_the_background_and_follows_the_panel(panel, fake, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    panel.set_models("boxes")
    worker = Worker(panel.record.path, env={}, kr=panel.kr, scan_s=1, quiet_s=0.2, cache=tmp_path / "cache",
                    notices=False)
    worker.start()
    try:
        assert wait_for(lambda: worker.state == "waiting for API keys", 10)
        sign_in(panel, fake)
        panel.add_folder(runs, mode="manual")
        worker.poke()
        assert wait_for(lambda: worker.state == "watching", 10)
        er("go2", runs)
        assert wait_for(lambda: [r.action for r in panel.rows()] == ["Upload"], 30)
        assert not fake.sessions  # manual: nothing goes up until Upload
        panel.act(panel.rows()[0])
        worker.poke()
        assert wait_for(lambda: panel.rows()[0].label == "Uploaded", 60), worker.lines
        row = panel.rows()[0]
        assert len(row.sessions) == 3 and set(fake.sessions) == {s.session_id for s in row.sessions}
        # the record says uploaded a moment before the worker logs it
        assert wait_for(lambda: any("uploaded (3 sessions)" in line for line in worker.lines), 10), worker.lines
        assert {s["properties"]["c3d.sessionname"] for s in fake.sessions.values()} == set(fake.sessions)  # their ids
        panel.set_session_name("run 2")  # the worker follows the setting
        er("h1", runs)
        assert wait_for(lambda: [r.action for r in panel.rows()].count("Upload") == 1, 30)
        panel.act(next(r for r in panel.rows() if r.action == "Upload"))
        worker.poke()
        assert wait_for(lambda: [r.label for r in panel.rows()] == ["Uploaded", "Uploaded"], 60), worker.lines
        named = {i for i, s in fake.sessions.items() if s["properties"]["c3d.sessionname"] == "run 2"}
        assert named and named.isdisjoint(row.sessions[k].session_id for k in range(3))
    finally:
        worker.stop()
    assert worker.state == "stopped"


def test_a_worker_error_is_logged_and_the_worker_carries_on(panel, monkeypatch, tmp_path):
    worker = Worker(panel.record.path, env={}, kr=panel.kr, notices=False)
    calls = []

    def broken(record):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("the network went away")
        return Worker._signature(worker, record)

    monkeypatch.setattr(worker, "_signature", broken)
    monkeypatch.setattr(worker._stop, "wait", lambda t: time.sleep(0.05))
    worker.start()
    try:
        assert wait_for(lambda: len(calls) >= 2 and worker.state == "waiting for API keys", 10)
        assert any("the network went away" in line for line in worker.lines)
    finally:
        worker.stop()


def test_the_record_carries_the_progress(tmp_path):
    r = Record(tmp_path / "s.sqlite3")
    r.put_file("ab", status="uploading", progress="1/3")
    assert r.file("ab")["progress"] == "1/3"


def test_the_worker_finishes_an_upload_a_restart_cut_off(panel, fake, tmp_path):
    """Autoload: the extension's worker starts with Isaac Sim and picks up what the last run left half sent."""
    runs = tmp_path / "runs"
    runs.mkdir()
    path = er("h1", runs)
    panel.set_models("boxes")
    sign_in(panel, fake)
    h = panel.record.see(path, str(runs))
    panel.record.put_file(h, status="uploading", stage="sending", claimed_by="gone-host:1",
                          claimed_at=time.time() - 7200)  # Isaac Sim closed mid-send an hour ago
    worker = Worker(panel.record.path, env={}, kr=panel.kr, scan_s=1, quiet_s=0.2, cache=tmp_path / "cache",
                    notices=False)
    worker.start()
    try:
        assert wait_for(lambda: panel.rows()[0].label == "Uploaded", 60), worker.lines
        assert any("interrupted before: back in the queue" in line for line in worker.lines)
        assert len(fake.sessions) == 3
    finally:
        worker.stop()


def test_each_episode_has_its_own_status_as_dropbox_shows_a_files(panel, fake, tmp_path):
    """A file lists its episodes before they're sent, each with its own status, and the file's icon sums them
    up; each session is marked uploaded as soon as C3D lists it with all its samples."""
    from cognitive3d_isaac.c3d import C3D
    from cognitive3d_isaac.uploader import Uploader

    sign_in(panel, fake)
    runs = tmp_path / "runs"
    runs.mkdir()
    panel.add_folder(runs, mode="manual")
    gen3 = er("gen3", runs)  # recorded after the folder was added: it waits for Upload
    Watcher(panel.record, None, wall=lambda: time.time() + 3600).scan()  # found: its header read, not sent
    [row] = panel.rows()
    assert row.sessions == () and [e.episode for e in row.waiting] == ["episode_00000", "episode_00001",
                                                                      "episode_00002"]
    assert {e.state for e in row.waiting} == {"held"} and row.state == "held"
    assert row.waiting[0].why == "Not uploading: waiting for Upload" and "c3d-isaac" not in row.why

    h, r = row.hash, panel.record
    # while its scene's models are built, then sent, nothing of the file is uploading: it waits for them
    r.put_file(h, status="uploading", stage="building", progress="preparing 3/10")
    [row], [scene] = panel.rows(), panel.scenes()
    wait = "Queued: waiting for its scene's models"
    assert (row.state, row.why) == ("queued", wait) and {(e.state, e.why) for e in row.waiting} == {("queued", wait)}
    assert (scene.state, scene.why) == ("building", "Building models: preparing 3 of 10")
    r.put_file(h, stage="models", progress="1/2")
    [row], [scene] = panel.rows(), panel.scenes()
    assert row.state == "queued" and (scene.state, scene.why) == ("uploading", "Uploading models: 1 of 2")
    r.put_file(h, stage="encoding", progress="1/2")  # its cameras, in an Isaac Sim of their own
    [row] = panel.rows()
    assert row.label == "Encoding camera images: 1 of 2"
    r.put_file(h, stage="sending", progress="0/3")  # mid-send: one listed, one sent, one going, none waiting
    scene = {"scene_id": "s", "version": 1, "version_id": "v"}
    for k, key in enumerate(("episode_00000", "episode_00001")):
        r.add_session(h, scene, {"id": f"id{k}", "name": f"n{k}", "episode": key, "samples": {}})
    r.mark_listed(h, "id0")
    r.begin_session(h, scene, {"id": "id2", "name": "n2", "episode": "episode_00002"})
    [row] = panel.rows()
    assert [(e.episode, e.state) for e in row.sessions + row.waiting] == [
        ("episode_00000", "uploaded"), ("episode_00001", "processing"), ("episode_00002", "uploading")]
    assert row.state == "uploading" and row.sessions[1].why.startswith("Processing in Cognitive3D")
    assert panel.scenes()[0].state == ""  # its models are up
    r.put_sessions(h, scene, [{"id": "id0", "episode": "episode_00000", "samples": {}}])
    [row] = panel.rows()
    assert [e.state for e in row.waiting] == ["queued", "queued"]  # not begun: their turn comes
    assert row.waiting[0].why == "Queued: goes up after the episodes before it"
    r.put_sessions(h, scene, [{"id": f"id{k}", "episode": f"episode_0000{k}", "samples": {}} for k in range(3)])
    r.put_file(h, stage="sent", progress=None)  # all sent: Cognitive3D lists them a minute or two later
    [row] = panel.rows()
    assert row.state == "processing" and row.label == "Processing in Cognitive3D"
    assert {e.state for e in row.sessions} == {"processing"}
    r.put_sessions(h, scene, [{"id": "id0", "episode": "episode_00000", "samples": {}}])  # back to one sent
    r.put_file(h, stage="sending")
    r.put_file(h, status="failed", reason="HTTP 500: busy")
    [row] = panel.rows()
    assert [e.state for e in row.waiting] == ["failed", "failed"] and row.state == "failed"
    assert row.waiting[0].why == "Failed: HTTP 500: busy" and row.action == "Retry"

    r.put_file(h, status="new", reason=None)
    r.put_sessions(h, scene, [])
    up = Uploader(C3D(fake.url, fake.url, 719, DEV_KEY, ORG_KEY, APP_KEY), r, models="boxes", cache=tmp_path / "c",
                  log=lambda m: None, settle_s=0, poll_s=0.1)
    res = up.upload(gen3)
    assert res.status == "uploaded" and r.listed_ids(h) == set(res.sessions)  # each one checked on its own
    [row] = panel.rows()
    assert {e.state for e in row.sessions} == {"uploaded"} and row.waiting == () and row.state == "uploaded"


def test_search_narrows_the_list_to_scenes_then_files_then_episodes():
    """A scene whose name matches keeps all its files; else a file whose path matches keeps all its episodes;
    else a file keeps the episodes whose name (the recorder's key, the session's name or id) matches. Case aside."""
    from cognitive3d_isaac.panel import Episode, Row, Scene, search

    def ep(key, sid=None, name=None):
        return Episode(name or sid or key, sid, None, key)

    def row(shown, *sent, waiting=()):
        return Row(f"/runs/{shown}", shown, shown, "Isaac Lab", len(sent), "uploaded", "", "good", None, None,
                   sessions=sent, shown=shown, waiting=waiting)

    def scene(name, *files):
        return Scene(name, "Isaac Lab task", 1, (), files, 0, None, None, None)

    stack = scene("Isaac-Stack-Cube-Franka-IK-Rel-v0",
                  row("stack/dataset.hdf5", ep("demo_0", "1795_isaac-a-0"), ep("demo_1", "1795_isaac-a-1")))
    rmp = scene("RMPflow", row("RMPflow/episode_20261119T065503Z.hdf5",
                               ep("episode_00000", "1796_isaac-b-0", "Palletizing run")),
                row("RMPflow/episode_20261119T081243Z.hdf5", waiting=(ep("episode_00000"), ep("episode_00001"))))
    unread = Scene("", "", None, (), (row("new/demo_take.hdf5"),), 0, None, None, None)
    scenes = [stack, rmp, unread]

    assert search(scenes, "") == scenes and search(scenes, "  ") == scenes
    assert search(scenes, "stack-cube") == [stack]  # a scene by its name: as it is, every file
    assert search(scenes, " rmpFLOW ") == [rmp]  # case and the spaces around aside
    got = search(scenes, "081243")  # a file by its path in its folder, with all its episodes
    assert [s.name for s in got] == ["RMPflow"] and got[0].files == (rmp.files[1],)
    got = search(scenes, "DEMO_1")  # an episode by its key: under its file, the file's others left out
    assert [s.name for s in got] == [stack.name]
    assert got[0].files[0].path == stack.files[0].path and [e.episode for e in got[0].files[0].sessions] == ["demo_1"]
    got = search(scenes, "episode_00001")  # one not sent yet
    assert [(s.name, [e.episode for e in f.sessions + f.waiting]) for s in got for f in s.files] == [
        ("RMPflow", ["episode_00001"])]
    assert search(scenes, "palletizing")[0].files[0].sessions[0].session_id == "1796_isaac-b-0"  # its session's name
    assert search(scenes, "isaac-a-1")[0].files[0].sessions[0].episode == "demo_1"  # its session's id
    assert search(scenes, "demo_take") == [unread]  # files not read yet: by their path ("Not read yet" isn't a name)
    assert search(scenes, "not read") == [] and search(scenes, "nothing like it") == []
    assert stack.files[0].sessions[0].episode == "demo_0"  # the list itself is left as it was
