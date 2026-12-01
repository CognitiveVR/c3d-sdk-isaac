"""The record's upload state is one server's and project's. A switch holds what went to the other one for one
confirmation and forgets its sessions and scenes; Cognitive3D says again what the new one holds. Against two stand-ins
for C3D (two servers), as test_known does for one."""
import os
import socket

import pytest

from cognitive3d_isaac.state import LEFT, SWITCHED, Record, TargetError, file_sha256
from fake_c3d import Clock, FakeC3D
from test_known import SENDS, er_copy, uploader


@pytest.fixture
def fake():
    f = FakeC3D()
    yield f
    f.close()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def records(tmp_path):
    made = []

    def make(name):
        made.append(Record(tmp_path / f"{name}.sqlite3"))
        return made[-1]

    yield make
    for r in made:
        r.close()


def test_a_switch_holds_what_went_to_the_other_one_and_forgets_its_sessions_and_scenes(tmp_path):
    r = Record(tmp_path / "state.sqlite3")
    try:
        assert r.target() is None and r.switch_to("http://a/", 719) == [] and r.target() == {"api": "http://a",
                                                                                             "project": 719}
        for h, fields in (("h1", {"status": "uploaded", "scene": {"scene_id": "S", "version": 2}, "progress": "3/3"}),
                          ("h2", {"status": "failed", "reason": "refused"}), ("h3", {"status": "queued"}),
                          ("h4", {"status": "new", "reason": "waiting for Upload"}), ("h6", {"status": "skipped"})):
            r.put_file(h, **fields)
        r.hold("h5", "was already here")
        r.put_sessions("h1", {"scene_id": "S", "version": 2}, [{"id": "isaac-h1-0", "episode": "0"}])
        r.put_scene("isaaclab:Reach", "S", "Reach")
        r.put_version("S", "reach_boxes_1", 2, "V2")
        r.put_sent("S", 2, "ur10_boxes_1")
        r.put_folder(tmp_path, mode="manual")
        r.put_setting("models", "boxes")

        assert r.switch_to("http://a", 719) == []  # the same server and project: nothing changes
        assert r.file("h1")["status"] == "uploaded" and r.scene_id("isaaclab:Reach") == "S"

        assert sorted(r.switch_to("http://a", 718)) == ["h1", "h2", "h3"]
        for h in ("h1", "h2", "h3"):
            row = r.file(h)
            assert (row["status"], row["hold"], row["reason"], row["scene"], row["sessions"], row["progress"]) == \
                ("new", "confirm", SWITCHED, None, [], None)
        assert (r.file("h4")["status"], r.file("h4")["hold"]) == ("new", None)
        assert (r.file("h5")["hold"], r.file("h6")["status"]) == ("confirm", "skipped")
        assert r.scene_id("isaaclab:Reach") is None and r.version("S", "reach_boxes_1") is None
        assert not r.sent("S", 2, "ur10_boxes_1") and r.session("isaac-h1-0") is None
        assert [f["mode"] for f in r.folders()] == ["manual"] and r.setting("models") == "boxes"
        assert r.switched() == ["h1", "h2", "h3"] and r.due() == []  # nothing goes unasked

        r.leave_switched()
        assert r.switched() == [] and {r.file(h)["reason"] for h in ("h1", "h2", "h3")} == {LEFT}
        assert {r.file(h)["hold"] for h in ("h1", "h2", "h3")} == {"confirm"}

        # another live process uploading for the old one: the switch waits, and nothing changes
        r.put_file("h7", status="uploading", claimed_by=f"{socket.gethostname()}:{os.getppid()}",
                   claimed_at=1.0)
        with pytest.raises(TargetError, match="another process"):
            r.switch_to("http://b", 718)
        assert r.target() == {"api": "http://a", "project": 718} and r.file("h7")["status"] == "uploading"
    finally:
        r.close()


def test_switching_servers_asks_before_sending_and_switching_back_takes_what_cognitive3d_holds(fake, clock, tmp_path,
                                                                                               records):
    other = FakeC3D()
    try:
        rec = records("r")
        path = er_copy(tmp_path)
        h = file_sha256(path)
        first = uploader(fake, clock, tmp_path, rec).upload(path)
        assert first.status == "uploaded"
        [(scene_a,)] = rec.db.execute("select scene_id from scenes").fetchall()

        said = []
        to_b = uploader(other, clock, tmp_path, rec, log=said.append)
        assert any("0 of 1 file(s) sent before are in it" in m for m in said), said
        row = rec.file(h)
        assert (row["status"], row["hold"], row["reason"], row["sessions"]) == ("new", "confirm", SWITCHED, [])
        assert rec.switched() == [h] and rec.due() == [] and not other.sessions  # nothing sent to B unasked

        rec.queue(h)  # Upload them
        sent = to_b.upload(path)
        assert sent.status == "uploaded" and set(sent.sessions) <= set(other.sessions)
        [(scene_b,)] = rec.db.execute("select scene_id from scenes").fetchall()
        # B made a scene of its own rather than being sent A's id (the two stand-ins number theirs alike)
        assert "scene" in other.routes() and scene_b in other.scenes and scene_a in fake.scenes

        n = len(fake.requests)
        said.clear()
        back = uploader(fake, clock, tmp_path, rec, log=said.append)  # A holds the file: it goes again unasked
        assert any("1 of 1 file(s) sent before are in it" in m for m in said), said
        assert rec.switched() == [] and rec.file(h)["status"] == "queued"
        again = back.upload(path)
        assert again.status == "uploaded" and "already in Cognitive3D" in again.reason
        assert again.sessions == first.sessions and not SENDS & set(fake.routes()[n:])

        with pytest.raises(TargetError, match="switched to another server or project"):
            to_b.upload(path)  # built before the switch back: it stops rather than write A's record as B's
    finally:
        other.close()
