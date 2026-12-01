"""A watched file moved out of its folder, deleted, renamed, or replaced by other content under its name, at
each stage of its upload: queued, mid-send, and sent but not yet listed by C3D. Against the stand-in for C3D, through
the watcher, as `c3d-isaac watch` runs. Nothing may be sent twice, and what was sent is finished. Replaced, the
Episode Recorder file keeps its recording (its session_id and created_at) and its episodes: those in C3D already
aren't sent again."""
import os
import shutil

import h5py
import pytest

from cognitive3d_isaac.state import file_sha256
from test_watch import drain, er_folder, fake, record, watcher  # noqa: F401  (fixtures)

OPS = ("moved", "deleted", "renamed", "replaced")


def er_file(runs, name="go2"):
    shutil.copytree(er_folder(name), runs / name)
    return next((runs / name).glob("*.hdf5"))


def act(op, path, tmp_path):
    """Does it to the file. -> the path of other content now under its name (replaced), else None."""
    if op == "moved":
        shutil.move(path.parent, tmp_path / "elsewhere")
    elif op == "deleted":
        shutil.rmtree(path.parent)
    elif op == "renamed":
        path.rename(path.with_name("renamed_" + path.name))
    else:  # replaced: other content (one more attribute) written beside it, then renamed over it, as recorders save
        tmp = path.with_name(".new_" + path.name)
        shutil.copy(path, tmp)
        with h5py.File(tmp, "a") as f:
            f.attrs["replaced"] = "yes"
        os.replace(tmp, path)
        return path
    return None


def by_hash(c3d):
    """{file hash: session ids} as C3D holds them."""
    out = {}
    for sid, s in c3d.sessions.items():
        out.setdefault(s["properties"]["c3d.isaac.file_hash"], []).append(sid)
    return out


def assert_each_once(c3d):
    for sid, s in c3d.sessions.items():
        assert len(s["visits"]) == 1, sid
        parts = [d["part"] for d in c3d.freeform if d["sessionid"] == sid]
        assert len(parts) == len(set(parts)), sid


@pytest.mark.parametrize("op", OPS)
def test_queued(fake, record, tmp_path, op):  # noqa: F811
    runs = tmp_path / "runs"
    runs.mkdir()
    w = watcher(fake, record, tmp_path)
    w.add(runs)
    path = er_file(runs)
    old = file_sha256(path)
    w.next_scan = 0
    w.scan()
    assert record.file(old)["status"] == "queued"
    new = act(op, path, tmp_path)
    drain(w)
    held = by_hash(fake)
    if op in ("moved", "deleted"):
        assert held == {} and record.file(old)["reason"] == "no longer found where it was"
    elif op == "renamed":
        assert list(held) == [old] and len(held[old]) == 3 and record.file(old)["status"] == "uploaded"
    else:
        assert list(held) == [file_sha256(new)] and len(held[file_sha256(new)]) == 3
    assert_each_once(fake)


@pytest.mark.parametrize("op", OPS)
def test_mid_send(fake, record, tmp_path, op):  # noqa: F811
    runs = tmp_path / "runs"
    runs.mkdir()
    w = watcher(fake, record, tmp_path)
    w.add(runs)
    path = er_file(runs)
    old = file_sha256(path)
    real, done = w.uploader.c3d.send_events, []

    def then_act(*a):
        real(*a)
        if not done:
            done.append(act(op, path, tmp_path))

    w.uploader.c3d.send_events = then_act
    results = drain(w)
    assert results[0].status == "uploaded" and len(results[0].sessions) == 3  # the open file reads on
    held = by_hash(fake)
    assert len(held[old]) == 3 and record.file(old)["status"] == "uploaded"
    assert list(held) == [old]
    if op == "replaced":  # the new content: the same recording, whose episodes C3D holds
        new = record.file(file_sha256(path))
        assert new["status"] == "uploaded" and [s["id"] for s in new["sessions"]] == results[0].sessions
    assert_each_once(fake)


@pytest.mark.parametrize("op", OPS)
def test_sent_but_not_listed_yet(fake, record, tmp_path, op):  # noqa: F811
    runs = tmp_path / "runs"
    runs.mkdir()
    w = watcher(fake, record, tmp_path)
    w.add(runs)
    path = er_file(runs)
    old = file_sha256(path)
    fake.list_after = 10 ** 6  # C3D doesn't list the sessions yet
    w.next_scan = 0
    first = w.step()
    assert first.status == "later" and record.file(old)["stage"] == "sent"
    n = len([r for r in fake.routes() if r == "events"])
    new = act(op, path, tmp_path)
    fake.list_after = 0
    drain(w)
    assert record.file(old)["status"] == "uploaded"  # read back, with or without the file
    held = by_hash(fake)
    events = len([r for r in fake.routes() if r == "events"]) - n
    assert list(held) == [old] and events == 0
    if op == "replaced":
        assert record.file(file_sha256(new))["status"] == "uploaded"
    assert_each_once(fake)


def test_a_file_changed_in_place_mid_send_isnt_marked_uploaded_and_its_new_content_goes(fake, record, tmp_path):  # noqa: F811
    """The same file (not a rename over it) gets other bytes while its sessions go: what was read may mix two versions.
    Hashed again once sent, it's marked failed, and the next look at the folder finds the new content as a new file,
    whose sessions go again under the same ids, over C3D's copy."""
    runs = tmp_path / "runs"
    runs.mkdir()
    w = watcher(fake, record, tmp_path)
    w.add(runs)
    path = er_file(runs)
    old = file_sha256(path)
    real, done = w.uploader.c3d.send_events, []

    def then_append(*a):
        real(*a)
        if not done:
            with open(path, "ab") as f:  # same inode, other content
                f.write(b"\0" * 64)
            done.append(True)

    w.uploader.c3d.send_events = then_append
    results = drain(w)
    assert results[0].status == "later" and "changed while it was uploading" in results[0].reason
    assert record.file(old)["status"] == "failed"
    new = file_sha256(path)
    assert new != old and record.file(new)["status"] == "uploaded"
    assert sorted(s["id"] for s in record.file(new)["sessions"]) == sorted(fake.sessions) == sorted(results[1].sessions)
    assert len(fake.sessions) == 3 and [r for r in fake.routes() if r == "events"] == ["events"] * 6  # sent again
    assert_each_once(fake)
