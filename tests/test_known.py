"""The same file from a new record (another computer, or a lost one) makes no session twice, and a restart
sends only the sessions not sent yet. Against the stand-in for C3D, which keeps a session's data per scene version as
C3D does, so a re-send into the same version overwrites and one into a new version would be a copy. An Isaac Lab
copy touched later is in test_upload_local.py (it needs Isaac Lab)."""
import shutil

import pytest

from cognitive3d_isaac.c3d import TryLater
from cognitive3d_isaac.known import MAX_TERMS
from cognitive3d_isaac.state import Record, file_sha256
from cognitive3d_isaac.uploader import Uploader
from fake_c3d import Clock, FakeC3D
from test_upload import client, er_file

SENDS = {"scene", "version", "model", "events", "pose", "recipe"}
FIELD_VALUES = "POST /v0/datasets/sessions/slicerFieldValuesQueries"
DAY_US = 86_400 * 10 ** 6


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


def uploader(fake, clock, tmp_path, record, **kw):
    kw = {"models": "boxes", "cache": tmp_path / "cache", "log": lambda m: None, "sleep": clock.sleep,
          "clock": clock, **kw}
    return Uploader(client(fake.url, clock), record, **kw)


def er_copy(tmp_path, folder="go2"):
    src = er_file(folder)
    dst = tmp_path / folder / src.name
    dst.parent.mkdir(exist_ok=True)
    shutil.copy(src, dst)
    for f in src.parent.iterdir():  # the snapshot beside it
        if f != src and f.is_file():
            shutil.copy(f, dst.parent / f.name)
    return dst


def versions(fake):
    return sum(len(s["versions"]) for s in fake.scenes.values())


def forget(fake, sid):
    """C3D lists the session no more, as if it had never been sent."""
    del fake.sessions[sid]
    fake.pose.pop(sid, None)


def test_a_file_c3d_holds_whole_is_not_sent_again_from_a_new_record(fake, clock, tmp_path, records):
    path = er_copy(tmp_path)
    first = uploader(fake, clock, tmp_path, records("a")).upload(path)
    n, held = len(fake.requests), versions(fake)
    b = records("b")
    again = uploader(fake, clock, tmp_path, b).upload(path)
    assert again.status == "uploaded" and "already in Cognitive3D" in again.reason
    assert again.sessions == first.sessions and not SENDS & set(fake.routes()[n:]) and versions(fake) == held
    row = b.file(file_sha256(path))
    assert row["status"] == "uploaded" and [s["id"] for s in row["sessions"]] == first.sessions
    assert row["scene"]["version_id"] == fake._version_id(*fake.sessions[first.sessions[0]]["visits"][0])
    assert uploader(fake, clock, tmp_path, b).upload(path).reason == "already uploaded"  # the record knows now


def test_only_the_episodes_c3d_lacks_go_at_the_same_times_into_the_same_version(fake, clock, tmp_path, records):
    path = er_copy(tmp_path, "gen3")
    first = uploader(fake, clock, tmp_path, records("a")).upload(path)
    visits = fake.sessions[first.sessions[0]]["visits"]
    gone = first.sessions[1]
    forget(fake, gone)
    n, held = len(fake.requests), versions(fake)
    again = uploader(fake, clock, tmp_path, records("b")).upload(path)
    assert again.status == "uploaded" and again.sessions == first.sessions
    new = fake.routes()[n:]
    assert new.count("events") == 1 and not {"scene", "version", "model"} & set(new) and versions(fake) == held
    assert fake.sessions[gone]["visits"] == visits


def test_an_episode_recorder_file_that_changes_after_upload_sends_only_its_new_episodes(fake, clock, tmp_path,
                                                                                          records):
    """An episode's session id comes from the recording (the file's session_id and created_at, set at Open Session),
    not the file's content: a file that changes after its episodes went up sends only the new ones, whether this record
    or a new one looks, and its earlier sessions keep their ids."""
    import h5py

    path = er_copy(tmp_path, "gen3")
    with h5py.File(path, "r+") as f:  # uploaded with two episodes
        del f["episodes/episode_00002"]
    a = records("a")
    first = uploader(fake, clock, tmp_path, a).upload(path)
    assert first.status == "uploaded" and len(first.sessions) == 2
    old = file_sha256(path)
    shutil.copy(er_file("gen3"), path)  # then a third
    n, held = len(fake.requests), versions(fake)
    again = uploader(fake, clock, tmp_path, a).upload(path)
    assert again.status == "uploaded" and again.sessions[:2] == first.sessions and len(fake.sessions) == 3
    new = fake.routes()[n:]
    assert new.count("events") == 1 and not {"scene", "version", "model"} & set(new) and versions(fake) == held
    assert [s["id"] for s in a.file(file_sha256(path))["sessions"]] == again.sessions and not a.file(old)["sessions"]
    n = len(fake.requests)
    assert "already in Cognitive3D" in uploader(fake, clock, tmp_path, records("b")).upload(path).reason
    assert not SENDS & set(fake.routes()[n:])


def test_sessions_sent_before_they_carried_their_recording_are_found_by_the_files_hash(fake, clock, tmp_path,
                                                                                         records):
    path = er_copy(tmp_path)
    first = uploader(fake, clock, tmp_path, records("a")).upload(path)
    for s in fake.sessions.values():
        del s["properties"]["c3d.isaac.recording"]
    n = len(fake.requests)
    again = uploader(fake, clock, tmp_path, records("b")).upload(path)
    assert "already in Cognitive3D" in again.reason and again.sessions == first.sessions
    assert not SENDS & set(fake.routes()[n:])


def test_a_file_older_than_62_days_keeps_its_first_shift(fake, clock, tmp_path, records):
    path = er_copy(tmp_path, "ur10")
    later = 1_794_400_000_000_000 + 100 * DAY_US
    first = uploader(fake, clock, tmp_path, records("a"), now_us=later).upload(path)
    shift = fake.sessions[first.sessions[0]]["properties"]["c3d.isaac.shift_us"]
    assert int(shift) > 0
    gone = first.sessions[0]
    forget(fake, gone)
    again = uploader(fake, clock, tmp_path, records("b"), now_us=later + 10 * DAY_US).upload(path)
    assert again.status == "uploaded" and again.sessions == first.sessions and gone in fake.sessions
    assert fake.sessions[gone]["properties"]["c3d.isaac.shift_us"] == shift


def test_c3d_is_asked_again_after_the_models(fake, clock, tmp_path, records):
    """Another computer's sessions of the file are listed while this one uploads the models: none is sent."""
    path = er_copy(tmp_path)
    first = uploader(fake, clock, tmp_path, records("a")).upload(path)
    fake.script[FIELD_VALUES] = [(200, b"[]", {})]  # the first look: not listed yet
    n = len(fake.requests)
    again = uploader(fake, clock, tmp_path, records("b")).upload(path)
    assert again.status == "uploaded" and again.sessions == first.sessions
    assert not {"events", "pose", "recipe"} & set(fake.routes()[n:])


def test_a_full_list_of_hashes_may_be_cut_off_so_each_file_is_looked_for(fake, clock, tmp_path, records):
    import json

    path = er_copy(tmp_path)
    first = uploader(fake, clock, tmp_path, records("a")).upload(path)
    full = json.dumps([f"{k:064x}" for k in range(MAX_TERMS)]).encode()
    fake.script[FIELD_VALUES] = [(200, full, {})]
    n = len(fake.requests)
    again = uploader(fake, clock, tmp_path, records("b")).upload(path)
    assert again.status == "uploaded" and "already in Cognitive3D" in again.reason
    assert again.sessions == first.sessions and not SENDS & set(fake.routes()[n:])


def test_a_restart_sends_only_the_sessions_not_sent(fake, clock, tmp_path, records):
    path = er_copy(tmp_path, "h1")
    record = records("a")
    up = uploader(fake, clock, tmp_path, record)
    real, calls = up.c3d.send_events, []

    def down_on_the_second(*a):
        calls.append(a)
        if len(calls) == 2:
            raise TryLater("C3D is down")
        return real(*a)

    up.c3d.send_events = down_on_the_second
    cut = up.upload(path)
    assert cut.status == "later" and len(record.file(file_sha256(path))["sessions"]) == 1
    up.c3d.send_events = real
    fake.script[FIELD_VALUES] = [(200, b"[]", {})] * 2  # C3D doesn't list the first yet: the record says it went
    n = len(fake.requests)
    done = uploader(fake, clock, tmp_path, record).upload(path)
    assert done.status == "uploaded" and len(done.sessions) == 3
    assert fake.routes()[n:].count("events") == 2


def test_resend_overwrites_in_the_version_c3d_has(fake, clock, tmp_path, records):
    path = er_copy(tmp_path, "gen3")
    first = uploader(fake, clock, tmp_path, records("a")).upload(path)
    parts, held = len(fake.freeform), versions(fake)
    again = uploader(fake, clock, tmp_path, records("b")).upload(path, resend=True)
    assert again.status == "uploaded" and again.sessions == first.sessions
    assert len(fake.freeform) == parts and versions(fake) == held  # one copy of each part, the same version


def cut_on_the_second(up, name, nth=2):
    """up's C3D client fails, as C3D down, on the nth (second) call of one of its send methods."""
    real, calls = getattr(up.c3d, name), []

    def down(*a):
        calls.append(a)
        if len(calls) == nth:
            raise TryLater("C3D is down")
        return real(*a)

    setattr(up.c3d, name, down)
    return real


def test_a_session_cut_off_before_its_events_part_is_not_listed_and_goes_again(fake, clock, tmp_path, records):
    """The events part goes last, so a session cut off at its recipe isn't listed at all (before, C3D listed
    it without its recipe, which the kill soak found). The record knows it began and didn't finish, and it goes again
    into the same version."""
    path = er_copy(tmp_path, "ur10")
    record = records("a")
    up = uploader(fake, clock, tmp_path, record)
    real = cut_on_the_second(up, "send_freeform")
    assert up.upload(path).status == "later"
    assert len(fake.sessions) == 1 and all(any(d["sessionid"] == s for d in fake.freeform) for s in fake.sessions)
    assert record.begun(file_sha256(path))
    up.c3d.send_freeform = real
    done = uploader(fake, clock, tmp_path, record).upload(path)
    assert done.status == "uploaded" and set(done.sessions) == set(fake.sessions)
    assert all(any(d["sessionid"] == s for d in fake.freeform) for s in done.sessions) and versions(fake) == 1
    assert not record.begun(file_sha256(path))


def test_a_session_another_computer_cut_off_goes_again_whole(fake, clock, tmp_path, records):
    """Computer A is cut off at its second session's recipe and its record is lost.
    When the events part went first, C3D listed that session without its recipe and B took it as sent. Now B finds
    only the first session in C3D, whole, and sends the others; every session ends listed once, with all its pose
    samples and its recipe, in one scene version."""
    path = er_copy(tmp_path, "h1")
    a = records("a")
    up = uploader(fake, clock, tmp_path, a)
    cut_on_the_second(up, "send_freeform")
    assert up.upload(path).status == "later"
    sent = {s["id"]: s["samples"] for s in a.file(file_sha256(path))["sessions"]}
    assert set(fake.sessions) == set(sent) and len(sent) == 1  # the cut session's pose went, not its events: unlisted
    n = len(fake.requests)
    done = uploader(fake, clock, tmp_path, records("b")).upload(path)  # another computer: a record of its own
    assert done.status == "uploaded" and len(done.sessions) == 3 and set(fake.sessions) == set(done.sessions)
    assert fake.routes()[n:].count("events") == 2 and versions(fake) == 1
    whole = next(iter(sent))
    assert fake.samples(whole) == sent[whole]  # the session A finished: as A sent it
    assert all(fake.samples(s) and any(d["sessionid"] == s for d in fake.freeform) for s in done.sessions)


# -- the scene version another computer made, found by the content name its glTF carries

def er_named(tmp_path, folder, name, tag):
    """A copy of an Episode Recorder fixture in a folder called `name` (the scene's name), its file changed by `tag`
    so its content hash and its recording are new."""
    import h5py

    dst = tmp_path / tag / name
    shutil.copytree(er_file(folder).parent, dst)
    path = next(dst.glob("*.hdf5"))
    with h5py.File(path, "a") as f:
        f.attrs["copy"] = tag
        f.attrs["session_id"] = f"session_{tag}"
    return path


def test_another_computer_uses_the_version_that_holds_its_scene(fake, clock, tmp_path, records):
    first = er_named(tmp_path, "gen3", "gen3", "a")
    a = uploader(fake, clock, tmp_path, records("a")).upload(first)
    n = len(fake.requests)
    b = uploader(fake, clock, tmp_path, records("b")).upload(er_named(tmp_path, "gen3", "gen3", "b"))
    assert a.status == b.status == "uploaded" and versions(fake) == 1
    assert not {"scene", "version", "model"} & set(fake.routes()[n:])  # nor its robot model again
    v = {fake.sessions[s]["visits"][0] for s in a.sessions} | {fake.sessions[s]["visits"][0] for s in b.sessions}
    assert len(v) == 1


def test_a_version_holding_other_content_or_no_marker_is_not_used(fake, clock, tmp_path, records):
    """A version is used only when its glTF names this content: other content (the marker rewritten), or a version made
    before the marker (none), gets a new version. A recorder file's scene leaves its robots out, so gen3's and ur10's
    scenes are the same ground: ur10's goes into gen3's version, with its own robot model."""
    import gzip
    import json

    uploader(fake, clock, tmp_path, records("a")).upload(er_named(tmp_path, "gen3", "gen3", "a"))
    n = len(fake.requests)
    uploader(fake, clock, tmp_path, records("b")).upload(er_named(tmp_path, "ur10", "gen3", "b"))
    assert versions(fake) == 1 and fake.routes()[n:].count("model") == 1
    [scene] = fake.scenes.values()

    def rewrite(change):
        for v in scene["versions"]:
            doc = json.loads(gzip.decompress(v["files"]["scene/scene.gltf"]))
            change(doc["asset"])
            v["files"]["scene/scene.gltf"] = gzip.compress(json.dumps(doc).encode())

    rewrite(lambda a: a["extras"]["cognitive3d_isaac"].update(content="gen3_boxes_00000000"))
    uploader(fake, clock, tmp_path, records("c")).upload(er_named(tmp_path, "gen3", "gen3", "c"))
    assert versions(fake) == 2
    rewrite(lambda a: a.pop("extras"))
    uploader(fake, clock, tmp_path, records("d")).upload(er_named(tmp_path, "gen3", "gen3", "d"))
    assert versions(fake) == 3


def test_a_session_another_computer_cut_off_goes_again_into_its_version(fake, clock, tmp_path, records):
    """As seen live: A is cut off at its first session's recipe, so C3D lists none of the file and its record is
    lost. B's re-send lands in the version A made, found by its content, overwriting what A sent of the cut session:
    one copy of each recipe part."""
    import collections

    path = er_copy(tmp_path, "h1")
    up = uploader(fake, clock, tmp_path, records("a"))
    cut_on_the_second(up, "send_freeform", nth=1)
    assert up.upload(path).status == "later" and not fake.sessions
    done = uploader(fake, clock, tmp_path, records("b")).upload(path)
    assert done.status == "uploaded" and versions(fake) == 1
    copies = collections.Counter((d["sessionid"], d.get("part")) for d in fake.freeform)
    assert set(s for s, _ in copies) == set(done.sessions) and max(copies.values()) == 1
