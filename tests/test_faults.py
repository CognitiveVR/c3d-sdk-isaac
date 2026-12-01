"""An upload through broken connections and 429 storms, against the stand-in for C3D. Each fault hits one
route once: the connection closes or is reset before C3D acts on the request, or C3D acts and then the reply never
comes, breaks off halfway or hangs past the client's timeout. The upload must finish, and nothing may be made twice:
one scene, one version, each session once with one copy of each recipe part."""
import json

import pytest

from cognitive3d_isaac.state import Record
from cognitive3d_isaac.uploader import Uploader
from fake_c3d import FAULTS, Clock, FakeC3D
from test_known import er_copy, forget, versions
from test_upload import client

# every route an upload of a new file takes
ROUTES = ("GET /v0/scenes", "POST /v0/datasets/sessions/slicerFieldValuesQueries", "POST /v0/scenes",
          "POST /v0/objects/", "POST /v0/capnp/events/", "POST /v0/pose", "POST /v0/freeformJson/",
          "POST /v0/datasets/sessions/multiQueries", "POST /v0/projects/719/multiplayerPoseBlocks")
# and those it takes for a file Cognitive3D holds some of
LOOKUP = ("POST /v0/datasets/sessions/paginatedListQueries", "POST /v0/datasets/sessions/multiProjectSessionQueries")


@pytest.fixture
def fake():
    f = FakeC3D()
    f.hang_s = 1.0
    yield f
    f.close()


def upload(fake, tmp_path, path, name="state"):
    clock = Clock()
    record = Record(tmp_path / f"{name}.sqlite3")
    try:
        up = Uploader(client(fake.url, clock, timeout=0.4), record, models="boxes", cache=tmp_path / "cache",
                      log=lambda m: None, sleep=clock.sleep, clock=clock)
        return up.upload(path)
    finally:
        record.close()


def assert_once(fake, res, episodes):
    assert res.status == "uploaded", res.reason
    assert len(fake.scenes) == 1 and versions(fake) == 1, fake.scenes
    assert sorted(fake.sessions) == sorted(res.sessions) and len(res.sessions) == episodes
    for sid in res.sessions:
        assert len(fake.sessions[sid]["visits"]) == 1
        parts = [d["part"] for d in fake.freeform if d["sessionid"] == sid]
        assert parts and len(parts) == len(set(parts))


@pytest.mark.parametrize("kind", FAULTS)
@pytest.mark.parametrize("route", ROUTES)
def test_a_broken_connection_on_any_route_is_tried_again_and_nothing_doubles(fake, tmp_path, route, kind):
    path = er_copy(tmp_path, "go2")
    fake.faults[route] = [kind]
    res = upload(fake, tmp_path, path)
    assert not fake.faults[route], f"{route} was never asked"
    assert_once(fake, res, 3)


@pytest.mark.parametrize("kind", FAULTS)
@pytest.mark.parametrize("route", LOOKUP)
def test_a_broken_lookup_is_tried_again_and_only_the_missing_session_goes(fake, tmp_path, route, kind):
    path = er_copy(tmp_path, "go2")
    first = upload(fake, tmp_path, path, "a")
    forget(fake, first.sessions[1])
    fake.faults[route] = [kind]
    n = len(fake.requests)
    res = upload(fake, tmp_path, path, "b")
    assert not fake.faults[route]
    assert_once(fake, res, 3)
    assert res.sessions == first.sessions and fake.routes()[n:].count("events") == 1


def test_a_429_storm_slows_a_file_down_but_it_goes_up_once(fake, tmp_path):
    path = er_copy(tmp_path, "h1")
    fake.every = (3, 429, {"Retry-After": "1"})
    clock = Clock()
    record = Record(tmp_path / "state.sqlite3")
    try:
        up = Uploader(client(fake.url, clock), record, models="boxes", cache=tmp_path / "cache", log=lambda m: None,
                      sleep=clock.sleep, clock=clock)
        res = up.upload(path)
    finally:
        record.close()
    told = fake.counted // 3
    assert told >= 10 and clock.slept.count(1.0) == told  # each 429 waited out its Retry-After, nothing more
    assert_once(fake, res, 3)


@pytest.mark.parametrize("kind", ("after", "half", "hang"))
def test_a_scene_or_version_whose_reply_was_lost_is_made_once(fake, tmp_path, kind):
    """C3D made it, but the reply never came: C3D is asked before the request goes again."""
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"sceneName": "lab"}))
    clock = Clock()
    c3d = client(fake.url, clock, timeout=0.4)
    fake.faults["POST /v0/scenes"] = [kind]
    sid = c3d.create_scene([settings], "lab")
    assert list(fake.scenes) == [sid] and versions(fake) == 1
    fake.faults["POST /v0/scenes/"] = [kind]
    c3d.new_version(sid, [settings])
    assert versions(fake) == 2 and c3d.latest_version(sid)[0] == 2
