"""`c3d-isaac upload` with Isaac Lab (local only: `tools/test_isaac.sh`): an Isaac Lab file against the local stand-in
for C3D, boxes from the task's own spawners; then a copy of the file, touched, keeps the same sessions, from the same
record and from a new one (the times come back from C3D's sessions)."""
import os
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.isaac
pytest.importorskip("isaaclab")
from cognitive3d_isaac.c3d import C3D  # noqa: E402
from cognitive3d_isaac.state import Record  # noqa: E402
from cognitive3d_isaac.uploader import Uploader  # noqa: E402
from fake_c3d import Clock, FakeC3D  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


def test_an_isaac_lab_file_goes_up_and_a_touched_copy_is_the_same_sessions(tmp_path):
    fake, clock = FakeC3D(), Clock()
    record = Record(tmp_path / "state.sqlite3")
    try:
        c3d = C3D(fake.url, fake.url, 719, "d", "o", "k", sleep=clock.sleep, clock=clock)
        up = Uploader(c3d, record, models="boxes", cache=tmp_path / "cache", log=print, sleep=clock.sleep, clock=clock)
        path = tmp_path / "reach_ur10.hdf5"
        shutil.copy(FIX / "isaac_lab" / "reach_ur10.hdf5", path)
        os.utime(path, ns=(1_794_500_000_000_000_000,) * 2)
        first = up.upload(path)
        assert first.status == "uploaded", first
        starts = [int(s.split("_")[0]) for s in first.sessions]  # episodes back to back, ending at the file's mtime
        assert len(starts) == 5 and starts == sorted(starts) and 1_794_499_000 < starts[0] < starts[-1] <= 1_794_500_000
        bodies = [b for p, _, b in fake.posts() if "/capnp/events/" in p or p == "/v0/pose"]

        copy = tmp_path / "copied" / "reach_ur10.hdf5"
        copy.parent.mkdir()
        shutil.copy(path, copy)
        os.utime(copy, ns=(1_794_600_000_000_000_000,) * 2)
        del fake.requests[:]
        again = up.upload(copy, resend=True)
        assert again.status == "uploaded" and again.sessions == first.sessions
        assert [b for p, _, b in fake.posts() if "/capnp/events/" in p or p == "/v0/pose"] == bodies
        assert not fake.posts("/v0/scenes") and not fake.posts("/v0/objects/")  # models went up once
    finally:
        record.close()
        fake.close()


def test_a_touched_copy_from_a_new_record_gets_the_first_times_from_c3d(tmp_path):
    fake, clock = FakeC3D(), Clock()
    a, b = Record(tmp_path / "a.sqlite3"), Record(tmp_path / "b.sqlite3")
    try:
        def up(record):
            c3d = C3D(fake.url, fake.url, 719, "d", "o", "k", sleep=clock.sleep, clock=clock)
            return Uploader(c3d, record, models="boxes", cache=tmp_path / "cache", log=print, sleep=clock.sleep,
                            clock=clock)

        path = tmp_path / "reach_ur10.hdf5"
        shutil.copy(FIX / "isaac_lab" / "reach_ur10.hdf5", path)
        os.utime(path, ns=(1_794_500_000_000_000_000,) * 2)
        first = up(a).upload(path)
        assert first.status == "uploaded", first
        props = fake.sessions[first.sessions[0]]["properties"]
        assert props["c3d.isaac.anchor_us"] == str(1_794_500_000_000_000) and props["c3d.isaac.shift_us"] == "0"
        copy = tmp_path / "copied" / "reach_ur10.hdf5"
        copy.parent.mkdir()
        shutil.copy(path, copy)
        os.utime(copy, ns=(1_794_600_000_000_000_000,) * 2)  # a day later: another anchor, were it decided now
        gone = first.sessions[-1]
        del fake.sessions[gone]
        fake.pose.pop(gone, None)
        del fake.requests[:]
        again = up(b).upload(copy)
        assert again.status == "uploaded" and again.sessions == first.sessions and gone in fake.sessions
        assert len(fake.posts("/v0/capnp/events/")) == 1
        assert not fake.posts("/v0/scenes") and not fake.posts("/v0/objects/")
    finally:
        a.close()
        b.close()
        fake.close()
