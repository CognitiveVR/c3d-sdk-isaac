"""The local record (CI): the migration from the first layout's database, the hash cache, claims between processes,
resume after a restart, the retry waits, the listing, and an upload stopped part way that resumes with no duplicates in
C3D."""
import json
import os
import shutil
import sqlite3
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

import cognitive3d_isaac.state as S
from cognitive3d_isaac import cli
from cognitive3d_isaac.c3d import C3D
from cognitive3d_isaac.state import Record
from cognitive3d_isaac.uploader import Uploader
from conftest import er_folder
from fake_c3d import Clock, FakeC3D

FIX = Path(__file__).parent / "fixtures"
HOST = socket.gethostname()


def er_file(folder):
    return next(er_folder(folder).glob("*.hdf5"))


def v1_database(path):
    """A database in the record's first layout (schema version 0, its four tables)."""
    db = sqlite3.connect(path)
    db.executescript(S._V1)
    scene = json.dumps({"scene_id": "scene-1", "version": 2, "version_id": 2002})
    sessions = json.dumps([{"id": "1_isaac-aa-0", "name": "a · episode 0", "episode": "episode_0", "piece": 1,
                            "samples": {"robot": 240}}])
    db.executemany("insert into files (hash, path, recorder, anchor_us, shift_us, status, reason, scene, sessions) "
                   "values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   [("aa", "/data/a.hdf5", "isaaclab", 5, 0, "sent", "sent; C3D lists 0 of 1", scene, sessions),
                    ("bb", "/data/b.hdf5", "isaaclab", 6, 0, "sending", None, None, None),
                    ("cc", "/data/c.hdf5", "episode_recorder", None, 0, "uploaded", None, scene, "[]"),
                    ("dd", "/data/d.hdf5", "isaaclab", 7, 0, "failed", "HTTP 400: nope", None, None)])
    db.execute("insert into scenes values ('isaaclab:Task', 'scene-1', 'Task')")
    db.commit()
    db.close()


def test_fe1542s_database_opens_and_carries_on(tmp_path):
    v1_database(tmp_path / "s.sqlite3")
    r = Record(tmp_path / "s.sqlite3")
    assert r.db.execute("pragma user_version").fetchone()[0] == S.SCHEMA
    a = r.file("aa")
    assert (a["status"], a["stage"], a["anchor_us"]) == ("uploading", "sent", 5)
    assert a["sessions"] == [{"id": "1_isaac-aa-0", "episode": "episode_0", "piece": 1, "name": "a · episode 0",
                              "samples": {"robot": 240}, "listed": False}]
    assert (r.file("bb")["status"], r.file("bb")["stage"]) == ("uploading", "sending")
    assert r.file("cc")["status"] == "uploaded" and r.file("dd")["reason"] == "HTTP 400: nope"
    assert (r.file("cc")["scene_name"], r.file("cc")["snapshot"]) == (None, None)  # read at the next scan
    assert r.paths_of("aa") == ["/data/a.hdf5"] and r.scene_id("isaaclab:Task") == "scene-1"
    assert r.session("1_isaac-aa-0")["paths"] == ["/data/a.hdf5"]
    assert r.resume() == 2  # nobody holds them: a re-reads back, b is sent again
    assert (r.file("aa")["status"], r.file("aa")["stage"]) == ("queued", "sent")
    assert (r.file("bb")["status"], r.file("bb")["stage"]) == ("queued", None)
    r.close()
    assert Record(tmp_path / "s.sqlite3").file("aa")["status"] == "queued"  # opening again changes nothing


def test_a_database_from_a_newer_plugin_is_refused(tmp_path):
    db = sqlite3.connect(tmp_path / "s.sqlite3")
    db.execute(f"pragma user_version = {S.SCHEMA + 1}")
    db.close()
    with pytest.raises(RuntimeError, match="newer"):
        Record(tmp_path / "s.sqlite3")


def test_a_file_is_hashed_again_only_when_it_changes(tmp_path, monkeypatch):
    calls = []
    real = S.file_sha256
    monkeypatch.setattr(S, "file_sha256", lambda p: calls.append(p) or real(p))
    path = tmp_path / "a.hdf5"
    path.write_bytes(b"one")
    r = Record(tmp_path / "s.sqlite3")
    h = r.see(path, folder=str(tmp_path))
    assert r.see(path) == h and len(calls) == 1
    path.write_bytes(b"two")
    os.utime(path, ns=(10**18, 10**18))
    assert r.see(path) != h and len(calls) == 2
    copy = tmp_path / "b.hdf5"
    shutil.copy(path, copy)
    assert r.see(copy) == r.see(path) and set(r.paths_of(r.see(path))) == {str(path), str(copy)}


def test_only_one_process_uploads_a_file(tmp_path):
    a, b = Record(tmp_path / "s.sqlite3"), Record(tmp_path / "s.sqlite3")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        a.put_file("ff", status="uploading", claimed_by=f"{HOST}:{child.pid}", claimed_at=time.time())
        assert not b.claim("ff") and b.claimed_by("ff") == f"{HOST}:{child.pid}"
        assert b.resume() == 0  # its process is alive: left alone
    finally:
        child.kill()
        child.wait()
    assert b.claim("ff") and b.claimed_by("ff") == b.owner  # its process is gone: taken over
    assert b.owner.startswith(f"{HOST}:{os.getpid()}:")  # the process, and which uploader in it
    b.release("ff")
    a.put_file("gg", status="uploading", claimed_by="another-host:1", claimed_at=time.time())
    assert not b.claim("gg")
    a.put_file("gg", claimed_at=time.time() - S.STALE_CLAIM_S - 1)
    assert b.claim("gg")


def test_two_uploaders_in_one_process_dont_take_the_same_file(tmp_path):
    """The extension reloaded mid-upload started a second uploader in the same Isaac Sim, which took the file
    the first was still sending, and both sent it. A claim now names its uploader, alive while its record is open."""
    a, b = Record(tmp_path / "s.sqlite3"), Record(tmp_path / "s.sqlite3")
    a.put_file("ff", status="uploading")
    assert a.claim("ff") and a.claimed_by("ff") == a.owner != b.owner
    assert not b.claim("ff") and b.resume() == 0 and b.file("ff")["status"] == "uploading"  # left to a
    a.close()  # a's uploader is gone, as after Kit's reload ends it
    assert b.resume() == 1 and b.file("ff")["status"] == "queued" and b.claim("ff")


def test_try_later_waits_longer_each_time(tmp_path):
    r = Record(tmp_path / "s.sqlite3")
    waits = []
    for _ in range(5):
        t0 = time.time()
        r.later("ff", "C3D is busy")
        row = r.file("ff")
        waits.append(round(row["next_try"] - t0))
        assert row["status"] == "queued" and row["reason"] == "C3D is busy"
    assert waits == [60, 300, 900, 1800, 1800] and r.file("ff")["attempts"] == 5
    assert r.due() == [] and r.due(now=time.time() + 1801) == ["ff"]
    r.queue("ff")
    assert r.due() == ["ff"] and r.file("ff")["attempts"] == 0


def test_folders_and_settings(tmp_path):
    r = Record(tmp_path / "s.sqlite3")
    r.put_folder(tmp_path / "runs", mode="manual")
    r.put_folder(tmp_path / "runs", pattern="*.h5", mode="auto")
    assert [(f["pattern"], f["mode"]) for f in r.folders()] == [("*.h5", "auto")]
    r.remove_folder(tmp_path / "runs")
    assert r.folders() == []
    r.put_setting("project", {"id": 719})
    assert r.setting("project") == {"id": 719} and r.setting("hosts", "default") == "default"
    with pytest.raises(ValueError):
        r.put_file("ff", status="sending")


# -- with the uploader and the stand-in for C3D

@pytest.fixture
def fake():
    f = FakeC3D()
    yield f
    f.close()


def uploader(fake, record, tmp_path, **kw):
    clock = Clock()
    c3d = C3D(fake.url, fake.url, 719, "d", "o", "k", sleep=clock.sleep, clock=clock)
    return Uploader(c3d, record, models="boxes", cache=tmp_path / "cache", log=lambda m: None, sleep=clock.sleep,
                    clock=clock, **kw)


def test_an_upload_stopped_part_way_resumes_with_the_same_sessions_and_no_duplicates(fake, tmp_path, monkeypatch):
    record = Record(tmp_path / "s.sqlite3")
    up = uploader(fake, record, tmp_path)
    path = er_file("gen3")
    real, sent = up.c3d.send_pose, []

    class Killed(BaseException):  # a kill raises nothing the uploader could catch (it fails a file on an Exception)
        pass

    def dies(body):  # the process stops after one pose part, between sessions' parts
        if sent:
            raise Killed()
        sent.append(body)
        real(body)

    monkeypatch.setattr(up.c3d, "send_pose", dies)
    with pytest.raises(Killed):
        up.upload(path)
    h = record.see(path)
    row = record.file(h)
    assert (row["status"], row["stage"]) == ("uploading", "sending")
    record.put_file(h, claimed_by=f"{HOST}:999999999", claimed_at=time.time())  # as if killed: the claim stays
    assert record.resume() == 1 and record.file(h)["status"] == "queued"
    monkeypatch.setattr(up.c3d, "send_pose", real)
    res = up.upload(path)
    assert res.status == "uploaded" and set(res.sessions) == set(fake.sessions)
    for s in record.sessions_of(h):  # every object holds exactly the samples sent: none twice
        assert fake.samples(s["id"]) == s["samples"]
    assert all(len(v["events"]) == len(set(v["events"])) for v in fake.sessions.values())


def test_a_stop_part_way_puts_the_file_back_and_the_next_upload_sends_only_the_rest(fake, tmp_path):
    """The extension turned off or reloaded tells its uploader to stop; it stops at its next step, during the
    models or between sessions, and the file goes back in the queue with what was sent kept."""
    from cognitive3d_isaac.uploader import STOPPED

    record = Record(tmp_path / "s.sqlite3")
    path = er_file("gen3")
    h = S.file_sha256(path)
    when = {"stop": "models"}

    def should_stop():
        if when["stop"] == "models":
            return (record.file(h) or {}).get("stage") == "models"
        return when["stop"] == "sessions" and bool(record.sessions_of(h))

    res = uploader(fake, record, tmp_path, should_stop=should_stop).upload(path)
    assert (res.status, res.reason) == ("later", STOPPED) and not fake.sessions
    assert record.file(h)["status"] == "queued" and record.claimed_by(h) is None
    when["stop"] = "sessions"
    res = uploader(fake, record, tmp_path, should_stop=should_stop).upload(path)
    assert (res.status, res.reason) == ("later", STOPPED) and len(record.sessions_of(h)) == 1
    when["stop"] = None
    res = uploader(fake, record, tmp_path, should_stop=should_stop).upload(path)
    assert res.status == "uploaded" and len(res.sessions) == 3 == len(fake.sessions)
    assert [r for r in fake.routes() if r == "events"] == ["events"] * 3  # each session's last part went once


def test_a_file_sent_but_not_listed_is_only_read_back_after_a_restart(fake, tmp_path):
    record = Record(tmp_path / "s.sqlite3")
    fake.list_after = 10**6
    assert uploader(fake, record, tmp_path, wait_s=30).upload(er_file("go2")).status == "later"
    h = record.see(er_file("go2"))
    assert (record.file(h)["status"], record.file(h)["stage"]) == ("queued", "sent")
    sends = len([r for r in fake.routes() if r not in ("list", "read")])
    fake.list_after = 0
    assert uploader(fake, record, tmp_path).upload(er_file("go2")).status == "uploaded"
    assert len([r for r in fake.routes() if r not in ("list", "read")]) == sends


def test_a_copied_or_renamed_file_sends_nothing(fake, tmp_path):
    record = Record(tmp_path / "s.sqlite3")
    src = er_file("h1").parent
    a = tmp_path / "a"
    shutil.copytree(src, a)
    up = uploader(fake, record, tmp_path)
    first = up.upload(next(a.glob("*.hdf5")))
    n = len(fake.requests)
    b = tmp_path / "b"
    a.rename(b)
    again = up.upload(next(b.glob("*.hdf5")))
    assert again.reason == "already uploaded" and again.sessions == first.sessions and len(fake.requests) == n
    assert {r["label"] for r in record.listing()} == {"Uploaded"} and len(record.listing()) == 2


def test_a_file_that_isnt_a_recorders_is_listed_as_not_uploaded(fake, tmp_path):
    record = Record(tmp_path / "s.sqlite3")
    path = tmp_path / "notes.hdf5"
    path.write_bytes(b"not hdf5")
    os.utime(path, (0, 0))
    assert uploader(fake, record, tmp_path).upload(path).status == "skipped"
    [row] = record.listing(tmp_path)
    assert row["label"] == "Not uploaded" and "not an HDF5 file" in row["reason"]


def test_the_list_command(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    record = Record()
    folder = tmp_path / "runs"
    shutil.copytree(er_file("ur10").parent, folder)
    uploader(fake, record, tmp_path).upload(next(folder.glob("*.hdf5")))
    record.close()
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "Uploaded" in out and "3 ep" in out and "  runs  " in out and str(folder) in out  # the title: its folder
    assert cli.main(["list", str(tmp_path / "elsewhere")]) == 0
    assert "no files yet" in capsys.readouterr().out
    assert cli.main(["list", str(folder), "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["status"] == "uploaded" and row["sessions"] == 3 and row["episodes"] == 3
