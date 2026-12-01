"""`c3d-isaac upload` without Isaac Sim (CI), against a local stand-in for C3D (fake_c3d.py): the retry rule, keys,
the order of the uploads, the readback, the times kept per file content, and files that aren't finished.
test_upload_local.py sends an Isaac Lab file the same way."""
import json
import os
import shutil
import socket
from pathlib import Path

import pytest

from cognitive3d_isaac import cli
from cognitive3d_isaac.c3d import C3D, C3DRefused, KeyRejected, NotSignedIn, TryLater
from cognitive3d_isaac.readers import open_recording
from cognitive3d_isaac.session.build import file_sha256
from cognitive3d_isaac.state import Record
from cognitive3d_isaac.uploader import Uploader, times_for
from conftest import er_folder
from fake_c3d import Clock, FakeC3D
from test_isaac_lab import StandIn, joints_from_refs

FIX = Path(__file__).parent / "fixtures"
SIGN_IN_ENV = ("C3D_DATA_HOST", "C3D_API_HOST", "C3D_PROJECT_ID", "C3D_ORG_API_KEY", "C3D_PROJECT_API_KEY",
               "C3D_APPLICATION_API_KEY", "C3D_DEVELOPER_API_KEY")


def er_file(folder):
    return next(er_folder(folder).glob("*.hdf5"))


@pytest.fixture
def fake():
    f = FakeC3D()
    yield f
    f.close()


def client(url, clock, **kw):
    return C3D(url, url, 719, "dev-key", "org-key", "data-key", sleep=clock.sleep, clock=clock, rand=lambda: 1.0, **kw)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def uploader(fake, clock, tmp_path):
    record = Record(tmp_path / "state.sqlite3")

    def make(**kw):
        kw = {"models": "boxes", "cache": tmp_path / "cache", "log": lambda m: None, "sleep": clock.sleep,
              "clock": clock, "poll_s": 15, "wait_s": 600, **kw}
        return Uploader(client(fake.url, clock), record, **kw)

    yield make
    record.close()


# -- the retry rule

def test_network_trouble_429_and_5xx_retry_with_the_same_body(fake, clock):
    fake.script["POST /v0/pose"] = [(503, b"", {}), (500, b"oops", {}), (429, b"", {"Retry-After": "7"}),
                                    (200, b"", {})]
    client(fake.url, clock).send_pose(b"same body")
    assert clock.slept == [2, 4, 7]
    assert [b for _, _, b in fake.posts("/v0/pose")] == [b"same body"] * 4


def test_retry_after_is_capped_at_five_minutes_and_may_be_a_date(fake, clock):
    from email.utils import formatdate
    import time

    fake.script["POST /v0/pose"] = [(429, b"", {"Retry-After": "100000"}),
                                    (429, b"", {"Retry-After": formatdate(time.time() + 30, usegmt=True)}),
                                    (200, b"", {})]
    client(fake.url, clock).send_pose(b"x")
    assert clock.slept[0] == 300 and 25 <= clock.slept[1] <= 31


def test_a_400_fails_with_c3ds_reason_and_is_not_retried(fake, clock):
    fake.script["POST /v0/capnp/events"] = [(400, b"events[0].name: must not be empty", {})]
    with pytest.raises(C3DRefused, match="HTTP 400: events\\[0\\].name: must not be empty"):
        client(fake.url, clock).send_events("scene-1", 1, b"x")
    assert len(fake.requests) == 1 and clock.slept == []


def test_a_401_is_a_rejected_key_and_the_key_is_never_shown(fake, clock):
    fake.script["POST /v0/pose"] = [(401, b"", {})]
    with pytest.raises(KeyRejected) as e:
        client(fake.url, clock).send_pose(b"x")
    assert "rejected" in str(e.value) and "data-key" not in str(e.value) and len(fake.requests) == 1


def test_network_errors_retry_until_the_budget_then_try_later(clock):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens there now
    c = client(f"http://127.0.0.1:{port}", clock, budget_s=50)
    with pytest.raises(TryLater, match="still failing after 5 tries"):
        c.send_pose(b"x")
    assert clock.slept == [2, 4, 8, 16]  # the next wait, 32 s, would pass 50 s


def test_jitter_only_shortens_the_wait(fake):
    clock = Clock()
    fake.script["POST /v0/pose"] = [(503, b"", {})] * 3 + [(200, b"", {})]
    C3D(fake.url, fake.url, 719, "d", "o", "k", sleep=clock.sleep, clock=clock, rand=lambda: 0.0).send_pose(b"x")
    assert clock.slept == [1, 2, 4]


# -- keys

def test_the_command_says_when_it_isnt_signed_in(monkeypatch, capsys, tmp_path):
    for k in SIGN_IN_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert cli.main(["upload", str(er_file("gen3"))]) == 1
    err = capsys.readouterr().err
    assert "no API keys: run c3d-isaac login, or set C3D_DEVELOPER_API_KEY, C3D_APPLICATION_API_KEY" in err


# -- one file

def test_a_file_goes_up_in_order_and_is_uploaded_once_c3d_lists_every_session(fake, uploader, tmp_path):
    path = er_file("franka_blocks")
    with open_recording(path) as rec:
        episodes = len(rec.keys)
    res = uploader().upload(path)
    assert res.status == "uploaded" and res.exit_code == 0 and len(res.sessions) == episodes
    routes = fake.routes()
    sends = [r for r in routes if r not in ("list", "read")]
    first = next(i for i, r in enumerate(sends) if r in ("events", "pose", "recipe"))
    assert sends[0] == "scene" and set(sends[1:first]) == {"model"}
    groups, group = [], []
    for r in sends[first:]:
        group.append(r)
        if r == "events":
            groups, group = groups + [group], []
    assert not group and len(groups) == episodes
    for g in groups:  # each session: its pose parts, its recipe parts, then its events part last
        assert g[0] == "pose" and g[-1] == "events" and g.count("events") == 1
        assert set(g) == {"events", "pose", "recipe"}
        assert min(i for i, r in enumerate(g) if r == "recipe") > max(i for i, r in enumerate(g) if r == "pose")
    assert routes.index("list") > max(i for i, r in enumerate(routes) if r in ("events", "pose", "recipe"))
    keys = {r: {a for (m, p, a, _), name in zip(fake.requests, routes) if name == r} for r in set(routes)}
    assert keys["scene"] == keys["model"] == {"APIKEY:DEVELOPER dev-key"}
    assert keys["events"] == keys["pose"] == keys["recipe"] == {"APIKEY:DATA data-key"}
    assert keys["list"] == {"APIKEY:ORGANIZATION org-key"}  # the readback: a read key
    assert keys["read"] == {"APIKEY:DEVELOPER dev-key", "APIKEY:ORGANIZATION org-key"}  # scenes; pose read back
    assert set(fake.sessions) == set(res.sessions)
    row = Record(tmp_path / "state.sqlite3").file(file_sha256(path))
    assert row["status"] == "uploaded" and [s["id"] for s in row["sessions"]] == res.sessions
    n = len(fake.requests)
    again = uploader().upload(path)
    assert again.status == "uploaded" and again.reason == "already uploaded" and len(fake.requests) == n


def test_sessions_not_listed_in_time_leave_the_file_sent_and_the_next_try_only_reads_back(fake, uploader):
    path = er_file("gen3")
    fake.list_after = 10 ** 6
    res = uploader(wait_s=60).upload(path)
    assert res.status == "later" and res.exit_code == 75 and "C3D lists 0 of" in res.reason
    sends = [r for r in fake.routes() if r not in ("list", "read")]
    fake.list_after = fake.listings
    res = uploader().upload(path)
    assert res.status == "uploaded" and [r for r in fake.routes() if r not in ("list", "read")] == sends


def test_listing_lag_is_waited_out(fake, uploader, clock):
    fake.list_after = 3
    assert uploader().upload(er_file("go2")).status == "uploaded"
    assert clock.slept.count(15) == 3


def test_more_pose_samples_than_were_sent_is_a_note_not_a_failure(fake, uploader):
    path = er_file("gen3")
    with open_recording(path) as rec:
        n = len(rec.keys)
    fake.extra = 240  # as a franka_blocks session sent before, at other times under the same id
    res = uploader().upload(path)
    assert res.status == "uploaded" and sum("more pose samples" in note for note in res.notes) == n


def test_the_readback_counts_the_pose_blocks_of_this_uploads_scene_version(fake, uploader):
    path = er_file("go2")
    up = uploader()
    assert up.upload(path).status == "uploaded"
    reads = [json.loads(b) for p, _, b in fake.posts() if p.endswith("/multiplayerPoseBlocks")]
    vid = fake.scenes["scene-1"]["versions"][-1]["id"]
    assert reads and all(r == {"sessionIds": [r["sessionIds"][0]], "sceneVersionId": vid} for r in reads)
    for blocks in fake.pose.values():  # an earlier send under another scene version: not this upload's
        mid = next(m for v, m in blocks)
        blocks[(vid + 1, mid)] = {(1, 0): (500, b"")}
    res = up.upload(path, resend=True)
    assert res.status == "uploaded" and not any("more pose samples" in n for n in res.notes)


def test_a_pose_blocks_stream_that_breaks_off_is_read_again(fake, uploader, clock):
    fake.cut_streams = 1
    assert uploader().upload(er_file("go2")).status == "uploaded"
    assert len([p for p, _, _ in fake.posts() if p.endswith("/multiplayerPoseBlocks")]) == 3 + 1


def test_sessions_take_the_name_given_else_their_ids(fake, uploader):
    uploader(session_name=" go2 standing ").upload(er_file("go2"))
    names = {s["properties"]["c3d.sessionname"] for s in fake.sessions.values()}
    assert names == {"go2 standing"}
    fake.sessions.clear()
    uploader().upload(er_file("h1"))
    assert all(s["properties"]["c3d.sessionname"] == i for i, s in fake.sessions.items())


def test_missing_pose_samples_wait_then_try_later(fake, uploader):
    real = fake.answer

    def answer(method, raw, headers, body):
        if raw.startswith("/v0/pose"):
            return 200, b""  # C3D takes the parts but never stores them
        return real(method, raw, headers, body)

    fake.answer = answer
    res = uploader(wait_s=60).upload(er_file("gen3"))
    assert res.status == "later" and "pose samples so far" in res.reason


def test_a_400_fails_the_file_with_c3ds_reason(fake, uploader, tmp_path):
    fake.script["POST /v0/capnp/events"] = [(400, b"sessionStartMs: out of range", {})]
    res = uploader().upload(er_file("h1"))
    assert res.status == "failed" and res.exit_code == 1 and "sessionStartMs: out of range" in res.reason
    # the first session's pose and recipe went before its events part, which was refused: C3D lists nothing, and no
    # other session was started
    assert not fake.sessions and set(fake.pose) == {next(iter(fake.pose))} and fake.routes().count("events") == 1


def test_a_resend_sends_the_same_bodies(fake, uploader):
    path = er_file("ur10")
    up = uploader()
    up.upload(path)
    first = [(p, b) for p, _, b in fake.posts() if "/capnp/events/" in p or p == "/v0/pose"]
    del fake.requests[:]
    res = up.upload(path, resend=True)
    again = [(p, b) for p, _, b in fake.posts() if "/capnp/events/" in p or p == "/v0/pose"]
    assert res.status == "uploaded" and again == first


def test_a_file_that_keeps_changing_is_tried_later(uploader, clock, tmp_path):
    path = tmp_path / "growing.hdf5"
    path.write_bytes(b"x")
    clock.on_sleep = lambda s: path.open("ab").write(b"more")
    res = uploader(settle_s=120).upload(path)
    assert res.status == "later" and "still changing" in res.reason and sum(clock.slept) >= 120


def test_a_recorder_holding_the_file_is_tried_later(uploader, monkeypatch, tmp_path):
    from cognitive3d_isaac import readers
    from cognitive3d_isaac.recording import StillWriting

    def held(*a, **k):
        raise StillWriting("episode.hdf5: the recorder still has it open")

    monkeypatch.setattr(readers, "open_recording", held)
    res = uploader(settle_s=30).upload(er_file("gen3"))
    assert res.status == "later" and "still has it open" in res.reason


def test_the_record_says_which_stage_an_upload_is_at(uploader):
    """The file's models are built (how far), then sent, then its sessions, then C3D lists them; the panel
    shows the file queued until its own sessions go."""
    up = uploader()
    seen, real = [], up.record.put_file

    def spy(h, **f):
        if "stage" in f:
            seen.append((f["stage"], f.get("progress")))
        return real(h, **f)

    up.record.put_file = spy
    assert up.upload(er_file("gen3")).status == "uploaded"
    stages = [st for st, _ in seen]
    assert stages[0] == "building" and stages.index("models") < stages.index("sending") < stages.index("sent")
    last = {st: pr for st, pr in seen if pr}
    assert last["building"] == "preparing 2/2" and last["models"] == "1/1"  # gen3: its scene and robot; the robot goes
    assert seen[-1] == (None, None)


def test_a_file_this_process_has_open_for_writing_is_still_being_written(uploader, tmp_path):
    """Inside Isaac Sim, Episode Recorder writes its file in the panel's own process, where HDF5's lock lets a read in:
    the file is still being written until Close Session, however long it stays still between episodes."""
    import h5py

    from cognitive3d_isaac.readers import identify, still_writing
    from cognitive3d_isaac.recording import StillWriting

    path = tmp_path / "episode.hdf5"
    shutil.copy(er_file("gen3"), path)
    with h5py.File(path, "r+"):  # Open Session
        assert still_writing(path) == "episode.hdf5: the recorder still has it open"
        for read in (identify, open_recording):
            with pytest.raises(StillWriting):
                read(path)
        res = uploader(settle_s=0).upload(path)
        assert res.status == "later" and "still has it open" in res.reason
    assert still_writing(path) is None and identify(path)[0] == "episode_recorder"  # Close Session


def test_a_file_removed_after_the_worker_picked_it_isnt_sent_unless_asked_for_by_name(uploader, tmp_path):
    """The panel took the file off the list between the worker taking it from the queue and claiming it; the
    hold wins. Asked for by name, the upload is the confirmation (this one then turns out not a recorder's)."""
    path = tmp_path / "notes.hdf5"
    path.write_bytes(b"not hdf5")
    os.utime(path, (0, 0))
    up = uploader()
    h = up.record.see(path, str(tmp_path))
    up.record.queue(h)
    up.record.remove(path)
    res = up.upload(path, picked=True)
    assert (res.status, res.reason) == ("later", "removed from the list")
    assert up.record.file(h)["hold"] == "removed" and up.record.file(h)["claimed_by"] is None
    assert up.upload(path).status == "skipped" and up.record.file(h)["hold"] is None


def test_a_recording_with_no_episodes_is_left_as_not_uploaded_and_not_queued_again(uploader, tmp_path):
    """Open Session failing in Episode Recorder left this file (from the palletizing example): an
    empty episodes group and no manifest. Reading it raised KeyError, so it stayed queued and was tried every 5 s."""
    import h5py

    from cognitive3d_isaac.readers.episode_recorder import NEVER_OPENED, NO_EPISODES

    path = tmp_path / "never_opened.hdf5"
    shutil.copy(er_file("session_never_opened"), path)
    os.utime(path, (0, 0))
    up = uploader()
    h = up.record.see(path, str(tmp_path))
    up.record.queue(h)
    for _ in range(2):  # asked again by name: the same, with no error
        res = up.upload(path)
        assert (res.status, res.reason) == ("skipped", NEVER_OPENED)
        row = up.record.file(h)
        assert (row["status"], row["hold"], row["reason"]) == ("new", "empty", NEVER_OPENED) and up.record.due() == []
    opened = tmp_path / "opened.hdf5"  # a session that opened, and closed with nothing recorded
    shutil.copy(path, opened)
    with h5py.File(opened, "a") as f:
        f["manifest/tracks"] = "[]"
    os.utime(opened, (0, 0))
    assert up.upload(opened).reason == NO_EPISODES


def test_an_error_of_ours_fails_the_file_instead_of_trying_it_again_and_again(uploader, monkeypatch, tmp_path):
    """An error the uploader doesn't expect (a reader's KeyError, say) marks the file failed, with the error;
    left queued, the worker tried it every 5 s."""
    from cognitive3d_isaac.uploader import Uploader

    path = tmp_path / "a.hdf5"
    shutil.copy(er_file("gen3"), path)
    os.utime(path, (0, 0))
    up = uploader()
    h = up.record.see(path, str(tmp_path))
    up.record.queue(h)

    def broken(self, *a, **kw):
        raise KeyError("Unable to synchronously open object (component not found)")

    monkeypatch.setattr(Uploader, "_open", broken)
    res = up.upload(path, picked=True)
    why = "KeyError: 'Unable to synchronously open object (component not found)'"
    assert (res.status, res.reason) == ("failed", why)
    row = up.record.file(h)
    assert (row["status"], row["reason"], row["claimed_by"]) == ("failed", why, None) and up.record.due() == []


def test_files_that_arent_a_recorders_are_skipped(uploader, tmp_path):
    path = tmp_path / "notes.hdf5"
    path.write_bytes(b"not hdf5")
    os.utime(path, (0, 0))
    res = uploader().upload(path)
    assert res.status == "skipped" and res.exit_code == 2


# -- times kept per file content

def lab_file(tmp_path, name="a.hdf5"):
    path = tmp_path / name
    shutil.copy(FIX / "isaac_lab" / "anymal_newton.hdf5", path)
    return path


def lab():
    task = "Isaac-Velocity-Rough-AnymalD"
    return StandIn(task, {"robot": joints_from_refs(task, "robot")}, terrain_seed=None)


def test_an_isaac_lab_file_keeps_its_first_anchor_when_copied_or_touched(tmp_path):
    now = 1_794_600_000_000_000
    path = lab_file(tmp_path)
    with open_recording(path, lab=lab()) as rec:
        anchor, starts, shift = times_for(rec, path, None, now)
        assert anchor == path.stat().st_mtime_ns // 1000 and shift == 0
        copy = lab_file(tmp_path, "b.hdf5")
        os.utime(copy, ns=(path.stat().st_mtime_ns + 10 ** 12,) * 2)
        row = {"anchor_us": anchor, "shift_us": shift}
        assert times_for(rec, copy, row, now) == (anchor, starts, shift)
        assert times_for(rec, copy, None, now)[0] != anchor


def test_a_stale_files_shift_is_decided_once(tmp_path):
    path = lab_file(tmp_path)
    with open_recording(path, lab=lab()) as rec:
        anchor = path.stat().st_mtime_ns // 1000
        _, _, shift = times_for(rec, path, None, anchor + 100 * 86_400 * 10 ** 6)
        assert shift > 0
        later = anchor + 200 * 86_400 * 10 ** 6
        assert times_for(rec, path, {"anchor_us": anchor, "shift_us": shift}, later)[2] == shift


def test_without_the_organization_key_no_upload_starts(fake, clock, tmp_path):
    """Only the two project keys: C3D can't be asked what it holds of the file, so nothing is sent."""
    record = Record(tmp_path / "two.sqlite3")
    try:
        c3d = C3D(fake.url, fake.url, 719, "d", None, "k", sleep=clock.sleep, clock=clock)
        assert not c3d.can_read
        with pytest.raises(NotSignedIn, match="organization key"):
            Uploader(c3d, record, models="boxes", cache=tmp_path / "cache", log=lambda m: None)
        assert fake.requests == [] and record.listing() == []
    finally:
        record.close()


def test_the_command_refuses_to_upload_without_the_organization_key(fake, monkeypatch, capsys, tmp_path):
    for k in SIGN_IN_ENV:
        monkeypatch.delenv(k, raising=False)
    env = {"C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url, "C3D_DEVELOPER_API_KEY": "d",
           "C3D_APPLICATION_API_KEY": "k", "XDG_DATA_HOME": str(tmp_path / "data"),
           "XDG_CACHE_HOME": str(tmp_path / "cache"), "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    code = cli.main(["upload", str(er_file("go2")), "--models", "boxes", "--json"])
    err = capsys.readouterr().err
    assert code == 1 and "C3D_ORG_API_KEY" in err
    runs = tmp_path / "runs"
    shutil.copytree(er_file("go2").parent, runs / "go2")
    code = cli.main(["watch", str(runs), "--once", "--existing", "upload", "--models", "boxes"])
    err = capsys.readouterr().err
    assert code == 1 and "C3D_ORG_API_KEY" in err
    assert not [r for r in fake.requests if r[0] == "POST"]


def test_the_command_names_sessions_by_the_flag_else_the_panels_setting(fake, monkeypatch, capsys, tmp_path):
    for k in SIGN_IN_ENV:
        monkeypatch.delenv(k, raising=False)
    env = {"C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url, "C3D_DEVELOPER_API_KEY": "d",
           "C3D_APPLICATION_API_KEY": "k", "C3D_ORG_API_KEY": "o", "XDG_DATA_HOME": str(tmp_path / "data"),
           "XDG_CACHE_HOME": str(tmp_path / "cache")}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    r = Record()
    r.put_setting("session_name", "from the panel")
    r.close()
    up = ["upload", str(er_file("go2")), "--models", "boxes", "--json"]
    assert cli.main(up) == 0
    assert {s["properties"]["c3d.sessionname"] for s in fake.sessions.values()} == {"from the panel"}
    fake.sessions.clear()
    assert cli.main(up + ["--resend", "--session-name", "from the flag"]) == 0
    assert {s["properties"]["c3d.sessionname"] for s in fake.sessions.values()} == {"from the flag"}
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main(up + ["--session-name", "é" * 65])
    assert "at most 128 bytes" in capsys.readouterr().err


def test_the_command_imports_the_flags_task_packages_else_the_panels(fake, monkeypatch, capsys, tmp_path):
    """upload and watch hand the uploader --task-package when given, else the panel's Task packages setting."""
    import cognitive3d_isaac.uploader as U

    for k in SIGN_IN_ENV:
        monkeypatch.delenv(k, raising=False)
    env = {"C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url, "C3D_DEVELOPER_API_KEY": "d",
           "C3D_APPLICATION_API_KEY": "k", "C3D_ORG_API_KEY": "o", "XDG_DATA_HOME": str(tmp_path / "data"),
           "XDG_CACHE_HOME": str(tmp_path / "cache")}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    given = []

    class Seen(U.Uploader):
        def __init__(self, *a, **kw):
            given.append(tuple(kw.get("task_packages", ())))
            super().__init__(*a, **kw)

    monkeypatch.setattr(U, "Uploader", Seen)
    r = Record()
    r.put_setting("task_packages", ["my_tasks", "lab.more"])
    r.close()
    up = ["upload", str(er_file("go2")), "--models", "boxes", "--json"]
    assert cli.main(up) == 0
    assert cli.main(up + ["--resend", "--task-package", "other_tasks"]) == 0
    runs = tmp_path / "runs"
    shutil.copytree(er_file("go2").parent, runs / "go2")
    assert cli.main(["watch", str(runs), "--once", "--existing", "skip", "--models", "boxes"]) == 0
    assert given == [("my_tasks", "lab.more"), ("other_tasks",), ("my_tasks", "lab.more")]
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main(up + ["--task-package", "~/my_tasks/"])
    assert "not a folder or a file" in capsys.readouterr().err


def test_the_command_prints_the_outcome_as_json(fake, monkeypatch, capsys, tmp_path):
    env = {"C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url, "C3D_PROJECT_ID": "719",
           "C3D_DEVELOPER_API_KEY": "d", "C3D_APPLICATION_API_KEY": "k", "C3D_ORG_API_KEY": "o",
           "XDG_DATA_HOME": str(tmp_path / "data"), "XDG_CACHE_HOME": str(tmp_path / "cache")}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    code = cli.main(["upload", str(er_file("go2")), "--models", "boxes", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["status"] == "uploaded" and out["sessions"]
    assert (tmp_path / "data" / "cognitive3d-isaac" / "state.sqlite3").exists()
