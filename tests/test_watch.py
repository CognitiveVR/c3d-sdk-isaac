"""`c3d-isaac watch` (CI), against the local stand-in for C3D: auto and manual folders, files that were already there,
files still being written, files moved in, a restart, filesystem notices, the folder left exactly as it was, and the
commands. test_watch_local.py watches Isaac Lab's recorder write a dataset."""
import os
import shutil
import threading
import time
from pathlib import Path

import pytest

from cognitive3d_isaac import cli
from cognitive3d_isaac.c3d import C3D
from cognitive3d_isaac.state import Record
from cognitive3d_isaac.uploader import Uploader
from cognitive3d_isaac.watcher import MANUAL, WAITING, Watcher, files_in, pattern_regex
from conftest import er_folder
from fake_c3d import Clock, FakeC3D

FIX = Path(__file__).parent / "fixtures"
LATER = 3600  # a wall clock this far ahead makes every file look long finished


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


def watcher(fake, record, tmp_path, ahead=LATER, **kw):
    clock = Clock()
    c3d = C3D(fake.url, fake.url, 719, "d", "o", "k", sleep=clock.sleep, clock=clock)
    up = Uploader(c3d, record, models="boxes", cache=tmp_path / "cache", log=lambda m: None, sleep=clock.sleep,
                  clock=clock, settle_s=0)
    return Watcher(record, up, wall=lambda: time.time() + ahead, clock=clock, log=lambda m: None, **kw)


def drain(w, limit=20):
    """Steps until nothing is left to do. -> the results."""
    out = []
    for _ in range(limit):
        w.next_scan = 0  # as if the scan interval passed
        res = w.step()
        if res is None:
            return out
        out.append(res)
    raise AssertionError("still busy")


def tree(folder):
    return {p.relative_to(folder): (p.stat().st_size, p.stat().st_mtime_ns) for p in Path(folder).rglob("*")}


def test_the_pattern_is_relative_to_the_folder():
    rx = pattern_regex("**/*.hdf5")
    assert rx.match("a.hdf5") and rx.match("x/y/a.hdf5") and not rx.match("a.hdf5.bak") and not rx.match("a.h5")
    assert pattern_regex("runs/*.hdf5").match("runs/a.hdf5") and not pattern_regex("runs/*.hdf5").match("runs/x/a.hdf5")


def test_hidden_names_and_symlinks_are_skipped(tmp_path):
    for p in ("a.hdf5", ".b.hdf5", ".hidden/c.hdf5", "sub/d.hdf5", "e.h5"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(b"x")
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (outside / "f.hdf5").write_bytes(b"x")
    (tmp_path / "link").symlink_to(outside, target_is_directory=True)
    (tmp_path / "g.hdf5").symlink_to(outside / "f.hdf5")
    assert [p.relative_to(tmp_path).as_posix() for p in files_in(tmp_path)] == ["a.hdf5", "sub/d.hdf5"]


def test_auto_uploads_a_finished_file_within_one_scan(fake, record, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    w = watcher(fake, record, tmp_path)
    assert w.add(runs) == []
    shutil.copytree(er_folder("gen3"), runs / "gen3")
    [res] = drain(w)
    assert res.status == "uploaded" and len(res.sessions) == 3 and set(res.sessions) == set(fake.sessions)
    assert [r["label"] for r in record.listing(runs)] == ["Uploaded"]


def test_manual_waits_for_upload_folder(fake, record, tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    w = watcher(fake, record, tmp_path)
    w.add(runs, mode="manual")
    shutil.copytree(er_folder("go2"), runs / "go2")
    assert drain(w) == [] and not fake.sessions
    [row] = record.listing(runs)
    assert row["label"] == "Not uploaded" and row["reason"] == MANUAL
    [res] = cli.upload_folder(record, w.uploader, runs)
    assert res.status == "uploaded" and fake.sessions
    assert cli.upload_folder(record, w.uploader, runs) == []  # nothing left waiting


def test_files_already_there_wait_for_one_confirmation(fake, record, tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(er_folder("h1"), runs / "h1")
    shutil.copytree(er_folder("ur10"), runs / "ur10")
    w = watcher(fake, record, tmp_path)
    waiting = w.add(runs)
    assert len(waiting) == 2 and drain(w) == [] and not fake.sessions
    assert {r["reason"] for r in record.listing(runs)} == {WAITING}
    w.confirm(waiting[:1])
    [res] = drain(w)
    assert res.status == "uploaded" and res.path == waiting[0]
    [res] = cli.upload_folder(record, w.uploader, runs)  # the confirmation for the other one
    assert res.status == "uploaded" and res.path == waiting[1]


def test_a_file_still_being_written_waits_until_it_is_finished(fake, record, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    w = watcher(fake, record, tmp_path, ahead=0)  # the real clock: a fresh file is a recent one
    w.add(runs)
    src = next(er_folder("gen3").glob("*.hdf5"))
    shutil.copy(er_folder("gen3") / "stage_snapshot.usd", runs)
    data = src.read_bytes()
    out = runs / src.name
    out.write_bytes(data[: len(data) // 2])
    for k in range(3):  # it keeps growing between scans
        assert drain(w) == []
        [row] = record.listing(runs)
        assert row["label"] == "Not uploaded" and row["reason"].startswith("still writing")
        with out.open("ab") as f:
            f.write(data[len(data) // 2 + k * 10:len(data) // 2 + (k + 1) * 10] if k < 2 else data[len(data) // 2 + 20:])
    assert drain(w) == []  # finished growing, but this is the first scan to see it so
    [res] = drain(w)  # the same size and mtime at the next scan: finished
    assert res.status == "uploaded" and out.read_bytes() == data


def test_a_file_the_recorder_holds_waits_without_blocking(fake, record, tmp_path, monkeypatch):
    from cognitive3d_isaac import readers

    runs = tmp_path / "runs"
    runs.mkdir()
    w = watcher(fake, record, tmp_path)
    w.add(runs)
    shutil.copytree(er_folder("go2"), runs / "go2")
    monkeypatch.setattr(readers, "still_writing", lambda p: f"{Path(p).name}: the recorder still has it open")
    t0 = time.monotonic()
    assert drain(w) == [] and time.monotonic() - t0 < 5
    [row] = record.listing(runs)
    assert row["reason"] == "still writing: the recorder still has it open"
    monkeypatch.undo()
    [res] = drain(w)
    assert res.status == "uploaded"


def test_a_file_episode_recorder_has_open_in_this_process_waits_for_close_session(fake, record, tmp_path):
    """Inside Isaac Sim the recorder writes in the panel's own process, where HDF5's lock lets a read in, and its file
    stays still between episodes: only Close Session finishes it, and it goes up once, whole."""
    import h5py

    runs = tmp_path / "runs"
    runs.mkdir()
    w = watcher(fake, record, tmp_path)  # every file looks long finished: only being open holds it
    w.add(runs)
    shutil.copytree(er_folder("gen3"), runs / "gen3")
    path = next((runs / "gen3").glob("*.hdf5"))
    with h5py.File(path, "r+") as f:
        del f["episodes/episode_00002"]
    f = h5py.File(path, "r+")  # Open Session, two episodes in
    try:
        assert drain(w) == []
        [row] = record.listing(runs)
        assert row["reason"] == "still writing: the recorder still has it open"
        with h5py.File(next(er_folder("gen3").glob("*.hdf5")), "r") as src:  # the next episode
            src.copy(src["episodes/episode_00002"], f["episodes"])
        f.flush()
        assert drain(w) == [] and not fake.sessions
    finally:
        f.close()  # Close Session
    [res] = drain(w)
    assert res.status == "uploaded" and len(res.sessions) == 3 == len(fake.sessions)
    assert drain(w) == []


def test_a_file_moved_in_is_found_and_a_known_one_isnt_sent_again(fake, record, tmp_path):
    runs, elsewhere = tmp_path / "runs", tmp_path / "elsewhere"
    runs.mkdir()
    shutil.copytree(er_folder("ur10"), elsewhere / "ur10")
    w = watcher(fake, record, tmp_path)
    w.add(runs)
    w.uploader.upload(next((elsewhere / "ur10").glob("*.hdf5")))  # uploaded from where it was
    n = len(fake.requests)
    (elsewhere / "ur10").rename(runs / "ur10")
    assert drain(w) == [] and len(fake.requests) == n
    assert [r["label"] for r in record.listing(runs)] == ["Uploaded"]


def test_a_restarted_watcher_finishes_what_was_interrupted(fake, record, tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(er_folder("h1"), runs / "h1")
    w = watcher(fake, record, tmp_path)
    w.confirm(w.add(runs))
    h = record.see(next((runs / "h1").glob("*.hdf5")))
    record.put_file(h, status="uploading", stage="sending", claimed_by="this-host-was-replaced:1",
                    claimed_at=time.time() - 7200)  # a crash an hour ago, mid-send
    w2 = watcher(fake, record, tmp_path)
    w2.run(once=True, notices=False)
    assert record.file(h)["status"] == "uploaded" and len(fake.sessions) == 3


def test_the_folder_is_left_exactly_as_it_was(fake, record, tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(er_folder("gen3"), runs / "gen3")
    shutil.copytree(er_folder("go2"), runs / "go2")
    (runs / "notes.hdf5").write_bytes(b"not a recorder's")
    os.utime(runs / "notes.hdf5", (0, 0))
    before = tree(runs)
    w = watcher(fake, record, tmp_path)
    w.confirm(w.add(runs))
    results = drain(w)
    assert sorted(r.status for r in results) == ["uploaded", "uploaded"]
    notes = record.file(record.path_row(runs / "notes.hdf5")["hash"])
    assert notes["status"] == "skipped"  # its header was read when it was found: never queued
    assert tree(runs) == before


def test_a_notice_starts_a_scan_without_waiting_for_the_interval(fake, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    rec = Record(tmp_path / "state.sqlite3")
    w = watcher(fake, rec, tmp_path, scan_s=3600, quiet_s=0.2)
    w.wall = time.time
    w.clock = time.monotonic
    w.add(runs)
    stop = threading.Event()
    t = threading.Thread(target=w.run, kwargs={"stop": stop})
    t.start()
    try:
        time.sleep(0.5)
        shutil.copytree(er_folder("go2"), runs / "go2")
        deadline = time.time() + 30
        while time.time() < deadline and len(fake.sessions) < 3:
            time.sleep(0.2)
        assert len(fake.sessions) == 3
    finally:
        stop.set()
        w.poke.set()
        t.join(timeout=30)
        rec.close()


# -- the commands

def env(fake, tmp_path, monkeypatch):
    for k, v in {"C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url, "C3D_PROJECT_ID": "719",
                 "C3D_DEVELOPER_API_KEY": "d", "C3D_APPLICATION_API_KEY": "k", "C3D_ORG_API_KEY": "o",
                 "XDG_DATA_HOME": str(tmp_path / "data"), "XDG_CACHE_HOME": str(tmp_path / "cache")}.items():
        monkeypatch.setenv(k, v)


def test_the_watch_and_upload_folder_commands(fake, tmp_path, monkeypatch, capsys):
    env(fake, tmp_path, monkeypatch)
    runs = tmp_path / "runs"
    shutil.copytree(er_folder("gen3"), runs / "gen3")
    os.utime(next((runs / "gen3").glob("*.hdf5")), (0, 0))
    assert cli.main(["watch"]) == 1 and "no folders yet" in capsys.readouterr().err
    assert cli.main(["watch", str(runs), "--manual", "--once", "--models", "boxes"]) == 0
    out = capsys.readouterr().out
    assert "watching **/*.hdf5, manual" in out and "1 file(s) already here wait for confirmation" in out
    assert not fake.sessions
    assert cli.main(["upload", "--folder", str(runs), "--models", "boxes"]) == 0
    assert "uploaded" in capsys.readouterr().out and len(fake.sessions) == 3
    assert cli.main(["upload", "--folder", str(runs)]) == 0
    assert "nothing waiting" in capsys.readouterr().out
    shutil.copytree(er_folder("go2"), runs / "go2")
    os.utime(next((runs / "go2").glob("*.hdf5")), (0, 0))
    assert cli.main(["watch", str(runs), "--auto", "--existing", "upload", "--once", "--models", "boxes"]) == 0
    assert "queued" in capsys.readouterr().out and len(fake.sessions) == 6
    assert cli.main(["watch", str(runs), "--remove"]) == 0
    assert cli.main(["watch"]) == 1
    assert cli.main(["upload"]) == 2 and "give a file, or --folder" in capsys.readouterr().err
