"""Episodes as C3D sessions without Isaac Sim (CI): the events part against the gateway's conformance fixtures, the
session properties and events, the pose groups against the rig, the recipe through a stand-in of Cognitive3D's merge,
splitting, non-finite samples and placing episodes in time. test_session_local.py does the gate fixtures with real
models and the formatter's upload checker."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import cognitive3d_isaac.session.build as SB
from cognitive3d_isaac import __version__
from cognitive3d_isaac.models.build import Model, build
from cognitive3d_isaac.models.rig import local_poses
from cognitive3d_isaac.readers import open_recording
from cognitive3d_isaac.session import events as E, recipe as RC, wire as W
from conftest import er_folder
from test_isaac_lab import StandIn, joints_from_refs

FIX = Path(__file__).parent / "fixtures"
ER = ["franka_blocks", "gen3", "go2", "h1", "ur10"]
SCENE = {"scene_id": "scene-1", "version": 3}
NOW_US = 1_794_600_000_000_000  # 2026-11-13
REQUIRED = {"c3d.version", "c3d.app.version", "c3d.app.name", "c3d.app.sdktype", "c3d.app.engine",
            "c3d.app.engine.version", "c3d.deviceid", "c3d.sessiontag.robotics", "c3d.session_tag.junk", "c3d.sessionname"}


def er_file(folder):
    return next(er_folder(folder).glob("*.hdf5"))


def decoded(body):
    msg = E.schema().EventsPayload.from_bytes_packed(body)
    props = {p.key: getattr(p, p.which()) for p in msg.header.properties}
    evs = [(e.name, e.timeMs, {p.key: getattr(p, p.which()) for p in e.properties}) for e in msg.events]
    return msg.header, props, evs


@pytest.fixture(scope="module")
def er(tmp_path_factory):
    cache = tmp_path_factory.mktemp("models")
    out = {}
    for folder in ER:
        rec = open_recording(er_file(folder))
        out[folder] = (rec, build(rec, "boxes", cache=cache), SB.file_sha256(er_file(folder)))
    yield out
    for rec, _, _ in out.values():
        rec.close()


def er_sessions(er, folder, **kw):
    rec, models, h = er[folder]
    starts, shift = SB.layout(rec, now_us=kw.pop("now_us", NOW_US))
    return [SB.session(rec, ep, models, SCENE, h, starts[ep.key], shift_us=shift, **kw) for ep in rec.episodes()]


# -- the events part


@pytest.mark.parametrize("name", sorted(p.stem for p in (FIX / "conformance" / "events").glob("*.bin")))
def test_local_rules_answer_as_the_gateway_does(name):
    d = FIX / "conformance" / "events"
    want = json.loads((d / f"{name}.expected.json").read_text())
    got = E.problem((d / f"{name}.bin").read_bytes())
    assert got == (None if want["status"] == 200 else want["message"])


def test_a_part_the_gateway_would_refuse_is_never_built():
    with pytest.raises(E.Rejected, match=r"events\[0\]\.timeMs: 1700000001 is before 2017-07-14"):
        E.part({"sessionId": "1700000000_d", "userId": "d", "sessionStartMs": 1_700_000_000_000}, {},
               [{"name": "x", "timeMs": 1_700_000_001, "point": (0, 0, 0)}])
    with pytest.raises(E.Rejected, match=r"events\[0\]\.point\.y: NaN must be finite"):
        E.part({"sessionId": "1700000000_d", "userId": "d", "sessionStartMs": 1_700_000_000_000}, {},
               [{"name": "x", "timeMs": 1_700_000_000_000, "point": (0, float("nan"), 0)}])


@pytest.mark.parametrize("v,kind,wire", [(True, "bool", True), (3, "num", 3.0), (2 ** 24, "num", 16777216.0),
                                         (2 ** 24 + 1, "str", "16777217"), (12345678901, "str", "12345678901"),
                                         (0.02, "num", 0.02), (float("nan"), "str", "nan"), ("x", "str", "x")])
def test_property_values_stay_exact_where_it_matters(v, kind, wire):
    assert E.value(v) == (kind, wire)


# -- sessions from Episode Recorder files


@pytest.mark.parametrize("folder", ER)
def test_every_episode_becomes_a_session_the_gateway_takes(er, folder):
    rec, models, h = er[folder]
    sessions = er_sessions(er, folder)
    assert len(sessions) == len(rec.keys)
    for s, key in zip(sessions, rec.keys):
        header, props, evs = decoded(s.events_part)
        assert E.problem(s.events_part) is None and header.sessionId == s.id and header.userId == s.device
        # the id from the recording, set at Open Session: an episode keeps it however the file changes after
        made = hashlib.sha256(f"{rec.facts['session_id']}\n{rec.facts['created_at']}".encode()).hexdigest()
        assert s.id == f"{s.start_ms // 1000}_isaac-{made[:12]}-{int(key.rsplit('_', 1)[1])}"
        assert REQUIRED <= set(props) and props["c3d.sessiontag.robotics"] is True and props["c3d.session_tag.junk"] is False
        assert props["c3d.app.engine"] == "IsaacSim" and props["c3d.isaac.file_hash"] == h and props["c3d.isaac.outcome"] == "outcome_unknown"
        assert props["c3d.isaac.recording"] == made
        # identity as the ROS 2 SDK records it: the SDK's own version, plain; the engine's release beside the engine
        assert props["c3d.version"] == props["c3d.app.version"] == __version__
        assert (props["c3d.app.name"], props["c3d.app.sdktype"]) == ("cognitive3d_isaac", "isaac")
        assert props["c3d.app.engine.version"] == SB.app_version("episode_recorder")
        assert not {"c3d.participant.id", "c3d.device.os"} & set(props)
        assert [e[0] for e in evs] == ["c3d.sessionStart", "isaac.episode.started", "isaac.episode.outcome_unknown",
                                       "c3d.sessionEnd"]
        assert evs[0][1] == evs[1][1] == s.start_ms == header.sessionStartMs and evs[3][1] == s.end_ms
        assert evs[3][2] == {"Reason": "outcome_unknown", "sessionlength": pytest.approx((s.end_ms - s.start_ms) / 1000)}
        length = pytest.approx((s.end_ms - s.start_ms) / 1000)
        assert evs[0][2] == {} and evs[1][2] == {"status": "started", "duration_s": 0.0}
        assert evs[2][2] == {"status": "outcome_unknown", "previous_status": "started", "duration_s": length}
        assert s.pose_parts and s.recipe_parts
        assert s.name == props["c3d.sessionname"] == s.id  # no name given: the session id, as the ROS SDK does
    assert [s.id for s in er_sessions(er, folder)] == [s.id for s in sessions]  # the same file, the same ids


def test_a_camera_that_wasnt_encoded_is_left_out_with_why_and_the_next_one_still_goes(er, tmp_path, monkeypatch):
    import dataclasses

    from cognitive3d_isaac.session import camera as CAM
    from test_camera import camera, encoded

    rec, models, h = er["gen3"]
    monkeypatch.setitem(rec.facts, "step_s", 0.05)  # as an Isaac Lab file with cameras says it
    starts, shift = SB.layout(rec, now_us=NOW_US)
    ep = next(iter(rec.episodes()))
    first, second = dataclasses.replace(camera(), name="first"), dataclasses.replace(camera(), name="second")
    ep = dataclasses.replace(ep, cameras=[first, second])
    enc = {(ep.key, "first"): {"error": "RuntimeError: the encoder broke"},
           (ep.key, "second"): {**encoded(tmp_path, second.n, 20.0), "scale": 2}}
    s = SB.session(rec, ep, models, SCENE, h, starts[ep.key], shift_us=shift, encoded=enc)
    msgs = [CAM.schema().CameraPayload.from_bytes_packed(b) for b in s.camera_chunks()]
    assert [m.cameraId for m in msgs] == ["second", "second"] and [m.seq for m in msgs] == [0, 1]
    assert (msgs[0].width, msgs[0].height) == (128, 96)
    assert "camera first: images not sent: RuntimeError: the encoder broke" in s.notes
    assert s.properties["c3d.isaac.cameras"] == "first,second" and s.properties["c3d.isaac.camera.second.scale"] == 2


def test_a_name_given_names_every_session_trimmed(er):
    sessions = er_sessions(er, "gen3", name="  pick and place, run 4 ")
    assert {s.name for s in sessions} == {"pick and place, run 4"}
    assert {decoded(s.events_part)[1]["c3d.sessionname"] for s in sessions} == {"pick and place, run 4"}
    assert [s.name for s in er_sessions(er, "gen3", name="   ")] == [s.id for s in sessions]


def test_a_session_name_is_at_most_what_c3d_keeps():
    assert SB.session_name("é" * 64) == "é" * 64  # 128 bytes
    with pytest.raises(ValueError, match="at most 128 bytes"):
        SB.session_name("é" * 64 + "x")
    assert SB.session_name("") is None and SB.session_name(None) is None


def test_episode_recorder_sessions_start_at_started_at(er):
    rec, _, _ = er["gen3"]
    starts, shift = SB.layout(rec, now_us=NOW_US)
    assert shift == 0 and starts == {k: rec.facts["episode_times"][k][0] for k in rec.keys}


def test_a_stale_file_moves_to_now_and_keeps_its_real_time(er):
    late = NOW_US + 90 * 86_400 * 1_000_000
    sessions = er_sessions(er, "gen3", now_us=late)
    first = sessions[0]
    assert 0 <= late - sessions[-1].end_ms * 1000 < 10_000_000  # ends by now (ended_at runs a little past the last sample)
    assert first.properties["c3d.isaac.recorded_at"].startswith("2026-11-1")
    assert er_sessions(er, "gen3")[0].id != first.id


@pytest.mark.parametrize("folder", ["franka_blocks", "h1"])
def test_pose_groups_are_the_rig_in_the_wire_frame(er, folder):
    rec, models, _ = er[folder]
    ep = rec.episode(rec.keys[0])
    by_id = {m.id: m for m in models}
    for o in ep.objects:
        rig = by_id[o.id].rig
        groups, ok = SB._groups(o, rig)
        assert ok.all()
        unwire_p = lambda p: np.stack([p[:, 2], -p[:, 0], p[:, 1]], 1)  # noqa: E731
        unwire_q = lambda q: np.stack([q[:, 2], -q[:, 0], q[:, 1], -q[:, 3]], 1)  # noqa: E731
        assert np.allclose(unwire_p(groups[(0, "p")]), o.root[:, :3])
        local = local_poses(rig, {j.name: o.q[:, i] for i, j in enumerate(o.joints)})
        for lk in rig["links"][1:]:
            m = local[lk["link"]]
            assert np.allclose(unwire_p(groups[(lk["j"], "p")]), m[:, :3, 3], atol=1e-12)
            q = unwire_q(groups[(lk["j"], "r")])
            from cognitive3d_isaac.models.gltf import q2m
            assert max(np.abs(q2m(qq) - mm).max() for qq, mm in zip(q, m[:, :3, :3])) < 1e-9


def test_pose_parts_name_every_object_and_its_model(er):
    from cognitive3d_isaac.pose import parts as P

    rec, models, _ = er["franka_blocks"]
    s = er_sessions(er, "franka_blocks")[0]
    msg = P.schema().PosePayload.from_bytes_packed(s.pose_parts[0])
    meshes = {m.mesh: len(m.joints) for m in msg.manifests}
    assert meshes == {m.name: len(m.rig["links"]) for m in models[1:]}
    assert msg.sessionId == s.id and msg.sceneId == SCENE["scene_id"] and msg.sceneVersion == SCENE["version"]


def test_an_object_with_nothing_to_draw_gets_no_pose_and_says_so(er):
    """Isaac's collisionPlane (a guide prim) and a parent Xform whose only mesh is recorded on its own draw nothing:
    no pose goes for them."""
    import dataclasses

    from cognitive3d_isaac.pose import parts as P

    rec, models, h = er["franka_blocks"]
    gone = models[-1]
    models = models[:-1] + [dataclasses.replace(gone, drawn=False)]
    ep = rec.episode(rec.keys[0])
    name = next(o.name for o in ep.objects if o.id == gone.id)
    s = SB.session(rec, ep, models, SCENE, h, SB.layout(rec)[0][ep.key])
    msg = P.schema().PosePayload.from_bytes_packed(s.pose_parts[0])
    assert gone.name not in {m.mesh for m in msg.manifests} and f"{name}: nothing to draw, so no pose is sent for it" in s.notes


def test_non_finite_samples_are_left_out_and_said(er, monkeypatch):
    rec, models, h = er["gen3"]
    ep = rec.episode(rec.keys[0])
    ep.objects[0].root[5:9, 0] = np.nan
    starts, _ = SB.layout(rec)
    s = SB.session(rec, ep, models, SCENE, h, starts[ep.key])
    assert s.properties["c3d.isaac.nonfinite"] is True and s.samples == len(ep.t_us) - 4
    _, _, evs = decoded(s.events_part)
    assert not any("c3d.position_unknown" in e[2] for e in evs)  # a pose was there: the events are at it


def test_an_episode_with_no_pose_says_its_events_have_no_position(er):
    """As the ROS 2 SDK does before its first pose: the origin, with c3d.position_unknown, so Session Replay doesn't
    draw the events there."""
    rec, models, h = er["gen3"]
    ep = rec.episode(rec.keys[0])
    for o in ep.objects:
        o.root[:, 0] = np.nan
    starts, _ = SB.layout(rec)
    s = SB.session(rec, ep, models, SCENE, h, starts[ep.key])
    _, _, evs = decoded(s.events_part)
    assert len(evs) == 4 and all(e[2].get("c3d.position_unknown") is True for e in evs)
    msg = E.schema().EventsPayload.from_bytes_packed(s.events_part)
    assert all((e.point.x, e.point.y, e.point.z) == (0, 0, 0) for e in msg.events)


# -- Isaac Lab, with a stand-in for Isaac Lab and rigs made from the answer keys


def lab_recording():
    task = "Isaac-Velocity-Rough-AnymalD"
    lab = StandIn(task, {"robot": joints_from_refs(task, "robot")}, terrain_seed=None)
    return open_recording(FIX / "isaac_lab" / "anymal_newton.hdf5", lab=lab)


def fake_models(rec, tmp_path):
    ep = rec.episode(rec.keys[0])
    [robot] = ep.objects
    rig = {"mesh": "anymal_x", "root": "base", "links": [{"j": 0, "link": "base", "type": "root"}] + [
        {"j": k, "link": f"link_{j.name}", "parent": "base", "joint": j.name, "type": "revolute", "axis": [0, 0, 1],
         "pre": np.eye(4).tolist(), "post": None} for k, j in enumerate(robot.joints, start=1)]}
    return [Model("scene", "scene", "scene_x", "full", tmp_path, []),
            Model("robot", robot.id, "anymal_x", "full", tmp_path, [], rig)]


def test_an_episode_over_a_million_samples_is_one_session(tmp_path):
    """No split: Session Replay reads the stored pose blocks, which have no sample cap (only the POSE json stops at
    1,000,000). The robot's rig is cut to its root here so the encoder has 1M rows of one joint (about 3 s)."""
    with lab_recording() as rec:
        ep = rec.episode(rec.keys[0])
        [robot] = ep.objects
        n0 = len(ep.t_us)
        k = -(-1_000_001 // n0)
        ep.t_us = np.arange(n0 * k, dtype=np.int64) * int(ep.t_us[1] - ep.t_us[0])
        robot.root, robot.q = np.tile(robot.root, (k, 1)), np.tile(robot.q, (k, 1))
        models = fake_models(rec, tmp_path)
        models[1].rig["links"] = models[1].rig["links"][:1]
        s = SB.session(rec, ep, models, SCENE, "ab" * 32, 1_794_000_000_000_000)
        assert s.samples == n0 * k > 1_000_000 and s.id.endswith(f"-{ep.index}")
        assert "c3d.isaac.piece" not in s.properties
        _, _, evs = decoded(s.events_part)
        assert [e[0] for e in evs] == ["c3d.sessionStart", "isaac.terrain_unavailable", "isaac.episode.started",
                                       f"isaac.episode.{ep.outcome}", "c3d.sessionEnd"]
        assert s.recipe_parts


def test_a_session_whose_terrain_was_left_out_says_why(tmp_path):
    """As the ROS 2 SDK says at the first pose that the frame it wanted isn't there: isaac.terrain_unavailable right
    after c3d.sessionStart, naming the terrain and the reader's reason. A session whose terrain went up has none."""
    with lab_recording() as rec:
        ep = rec.episode(rec.keys[0])
        models = fake_models(rec, tmp_path)
        s = SB.session(rec, ep, models, SCENE, "ab" * 32, 1_794_000_000_000_000)
        _, _, evs = decoded(s.events_part)
        name, t, props = evs[1]
        assert name == "isaac.terrain_unavailable" and t == s.start_ms and props["terrain"] == "terrain"
        assert props["reason"] == rec.models["terrain_left_out"]["terrain"] and "set a seed" in props["reason"]
        msg = E.schema().EventsPayload.from_bytes_packed(s.events_part)
        assert (msg.events[1].point.x, msg.events[1].point.y) == (msg.events[0].point.x, msg.events[0].point.y)
        rec.models["terrain_left_out"] = {}
        s = SB.session(rec, ep, models, SCENE, "ab" * 32, 1_794_000_000_000_000)
        assert "isaac.terrain_unavailable" not in [e[0] for e in decoded(s.events_part)[2]]


def test_isaac_lab_episodes_sit_back_to_back_ending_at_the_anchor(tmp_path):
    with lab_recording() as rec:
        anchor = 1_794_500_000_000_000
        starts, shift = SB.layout(rec, anchor_us=anchor, now_us=NOW_US)
        models = fake_models(rec, tmp_path)
        sessions = [SB.session(rec, ep, models, SCENE, "ab" * 32, starts[ep.key]) for ep in rec.episodes()]
        step = 20_000
        assert shift == 0 and abs(sessions[-1].end_ms * 1000 - anchor) < 1000
        for a, b in zip(sessions, sessions[1:]):
            assert 0 < b.start_ms - a.end_ms <= step // 1000 + 1
        with pytest.raises(SB.SessionError, match="anchor"):
            SB.layout(rec)
        props = sessions[0].properties
        assert props["c3d.app.engine"] == "IsaacLab" and props["c3d.isaac.physics"] == "newton"
        assert props["c3d.isaac.task"] == "Isaac-Velocity-Rough-AnymalD" and "terrain left out" in props["c3d.isaac.notes"]


@pytest.mark.parametrize("mode", ["basic", "full"])
def test_the_recipe_comes_back_bit_exact_through_melders_merge(tmp_path, mode):
    import h5py

    with lab_recording() as rec:
        ep = rec.episode(rec.keys[1])
        items = RC.contents(rec, ep, mode)
        parts = RC.parts(items, "sid", cap=6_000)
        assert len(parts) > 2 and all(len(json.dumps(p)) < 6_000 for p in parts)
        assert not any(k in p for p in parts for k in ("manifest", "data"))
        back = RC.read(RC.merge(list(reversed(parts))))
    with h5py.File(FIX / "isaac_lab" / "anymal_newton.hdf5") as f:
        demo = f["data"][rec.keys[1]]
        assert back["actions"].tobytes() == demo["actions"][()].tobytes()
        assert back["initial_state/articulation/robot/joint_position"].tobytes() == \
            demo["initial_state/articulation/robot/joint_position"][()].tobytes()
        assert back["env_args"] == json.loads(f["data"].attrs["env_args"])
        for n in ("obs", "processed_actions"):
            assert back[n].dtype == demo[n].dtype and back[n].tobytes() == demo[n][()].tobytes()
        assert back["left_out"] == {}
        full = "states/articulation/robot/joint_velocity" in back
        assert full == (mode == "full")
        if full:
            assert back["states/articulation/robot/joint_velocity"].tobytes() == \
                demo["states/articulation/robot/joint_velocity"][()].tobytes()


def test_the_default_part_cap_keeps_parts_under_one_mebibyte():
    big = {"actions": np.random.default_rng(0).normal(size=(200_000, 12)).astype(np.float32)}
    parts = RC.parts(big, "sid")
    assert len(parts) > 10 and max(len(json.dumps(p)) for p in parts) < 1 << 20
    assert RC.read(RC.merge(parts))["actions"].tobytes() == big["actions"].tobytes()


def test_the_wire_turn_matches_week_two():
    p, q = np.array([[1.0, 2, 3]]), np.array([[0.1, 0.2, 0.3, 0.9]])
    assert W.pos(p).tolist() == [[-2, 3, 1]] and W.quat(q).tolist() == [[-0.2, 0.3, 0.1, -0.9]]
