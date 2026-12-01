"""The Episode Recorder reader on the fixtures (tests/fixtures/README.md): robots rebuilt from the stage snapshot, joint
values derived from link poses against what the articulation reported (truth/), times, and the refusals."""
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pytest

from cognitive3d_isaac.readers import NotRecorderFile, Refused, StillWriting, open_recording
from conftest import er_folder

FIX = Path(__file__).parent / "fixtures" / "episode_recorder"
TRUTH = Path(__file__).parent / "fixtures" / "truth"
GATE = {  # folder: [(kind, name, joints)]
    "franka_blocks": [("robot", "Franka", 9), ("rigid", "cube_3/Cube", 0), ("rigid", "cube_2/Cube", 0),
                      ("rigid", "cube_1/Cube", 0)],
    "ur10": [("robot", "UR10", 6)],  # its 8 links also recorded as rigid bodies: folded into the robot
    "go2": [("robot", "Go2", 12)],  # its legs recorded only as rigid bodies
    "gen3": [("robot", "Gen3", 7)],
    "h1": [("robot", "H1", 19)],
}


def hdf5(folder):
    return next(er_folder(folder).glob("*.hdf5"))


def copy(folder, tmp_path):
    for f in er_folder(folder).iterdir():
        shutil.copy(f, tmp_path)
    return next(tmp_path.glob("*.hdf5"))


@pytest.mark.parametrize("folder", GATE)
def test_gate_folders_read_as_robots_and_objects(folder):
    with open_recording(hdf5(folder)) as rec:
        assert rec.recorder == "episode_recorder" and rec.episode_count == 3 and rec.notes == []
        for ep in rec.episodes():
            assert [(o.kind, o.name, len(o.joints)) for o in ep.objects] == GATE[folder]
            assert ep.outcome == "outcome_unknown" and not ep.nonfinite
            assert all(o.root.shape == (240, 7) for o in ep.objects)


@pytest.mark.parametrize("folder", GATE)
def test_joints_match_what_the_articulation_reported(folder):
    """The window's default pose backend trails sim_time by one physics step: sample k shows step k-1."""
    truth = np.load(TRUTH / f"{folder}.truth.npz")
    names = [str(n) for n in truth["dof_names"]]
    with open_recording(hdf5(folder)) as rec:
        for e, ep in enumerate(rec.episodes()):
            robot = ep.objects[0]
            actual = truth[f"ep{e}_actual"][:, [names.index(j.name) for j in robot.joints]]
            err = np.abs(robot.q[1:] - actual[:-1])
            for k, j in enumerate(robot.joints):
                assert err[:, k].max() < (1e-3 if j.kind == "revolute" else 1e-4), (ep.key, j.name)


def test_times_are_started_at_plus_sim_time_in_whole_microseconds():
    path = hdf5("franka_blocks")
    with h5py.File(path) as f:
        g = f["episodes/episode_00001"]
        st = g["meta/time/sim_time"][:]
        started = int(round(datetime.fromisoformat(g.attrs["started_at"]).timestamp() * 1e6))
    with open_recording(path) as rec:
        ep = rec.episode("episode_00001")
    assert ep.start_us == started and ep.t_us.dtype == np.int64
    assert ep.t_us.tolist() == np.round((st - st[0]) * 1e6).astype(np.int64).tolist()
    assert st[0] > 1  # sim_time counts from the simulation's start, not the episode's


def test_root_is_the_root_bodys_recorded_pose_in_xyzw():
    with h5py.File(hdf5("go2")) as f:  # Go2's articulation track holds one link: its base
        p = f["episodes/episode_00002/state/base/positions"][:, 0]
        q = f["episodes/episode_00002/state/base/orientations"][:, 0]  # wxyz
    with open_recording(hdf5("go2")) as rec:
        root = rec.episode("episode_00002").objects[0].root
    assert np.allclose(root[:, :3], p, atol=1e-6)
    assert np.allclose(root[:, 3:], q[:, [1, 2, 3, 0]] / np.linalg.norm(q, axis=1, keepdims=True), atol=1e-6)
    assert np.ptp(root[:, :3], axis=0).max() > 0.01  # a floating base moves


def test_no_snapshot_is_refused_with_what_to_do():
    with pytest.raises(Refused, match="Export Scene"):
        open_recording(hdf5("franka_no_snapshot"))


def test_unknown_schema_version_is_refused(tmp_path):
    path = copy("ur10", tmp_path)
    with h5py.File(path, "a") as f:
        f.attrs["schema_version"] = 3
    with pytest.raises(Refused, match="schema version 3"):
        open_recording(path)


def test_a_snapshot_from_another_stage_is_refused(tmp_path):
    path = copy("ur10", tmp_path)
    with h5py.File(path, "a") as f:
        tracks = json.loads(f["manifest/tracks"][()])
        tracks.append({"type": "rigid_body", "group": "state/Nope", "prim_path": "/World/Nope"})
        del f["manifest/tracks"]
        f["manifest/tracks"] = json.dumps(tracks)
    with pytest.raises(Refused, match="/World/Nope"):
        open_recording(path)


def test_unfinished_episodes_are_left_out(tmp_path):
    path = copy("ur10", tmp_path)
    with h5py.File(path, "a") as f:
        del f["episodes/episode_00002"].attrs["num_frames"]
    with open_recording(path) as rec:
        assert rec.keys == ["episode_00000", "episode_00001"]
        assert any("episode_00002" in n for n in rec.notes)


def test_a_joint_whose_body_wasnt_recorded_holds_the_stages_value(tmp_path):
    path = copy("go2", tmp_path)
    with h5py.File(path, "a") as f:
        tracks = [t for t in json.loads(f["manifest/tracks"][()]) if t.get("prim_path") != "/World/Go2/FL_calf"]
        del f["manifest/tracks"]
        f["manifest/tracks"] = json.dumps(tracks)
    with open_recording(path) as rec:
        assert any("FL_calf_joint" in n for n in rec.notes)
        robot = rec.episode("episode_00000").objects[0]
    q = robot.q[:, [j.name for j in robot.joints].index("FL_calf_joint")]
    assert np.ptp(q) == 0


def test_a_snapshot_exported_later_is_noted(tmp_path):
    path = copy("gen3", tmp_path)
    sidecar = tmp_path / "stage_snapshot.sidecar.json"
    sidecar.write_text(json.dumps({**json.loads(sidecar.read_text()), "created_at": "2030-01-01T00:00:00+00:00"}))
    with open_recording(path) as rec:
        assert any("exported after" in n for n in rec.notes)


def test_recorded_prims_that_never_move_are_part_of_the_scene(tmp_path):
    """Episode Recorder records every Xform under its root by default. In Isaac Sim's palletizing example
    that was 2,115 prims of a warehouse, and each became a model of its own: 1,182 models to build and send. A prim
    that never moves in the file and sits where the snapshot has it is part of the scene; the recipe holds it still,
    so an import still writes its track."""
    ground = ["/World/ground_plane", "/World/ground_plane/collisionPlane", "/World/ground_plane/geom"]
    with open_recording(hdf5("franka_pick_place")) as rec:
        assert [o["prim"] for o in rec.models["objects"]] == ["/World/Cube"]  # the cube moves
        assert any(n.startswith("3 recorded prims never moved") for n in rec.notes)
        ep = rec.episode(rec.keys[0])
        assert [o.id for o in ep.objects] == ["/World/robot", "/World/Cube"]
        assert set(ground) <= set(ep.replay["kinematics"]["held"])  # held where the snapshot has them
    path = copy("franka_pick_place", tmp_path)
    with h5py.File(path, "r+") as f:  # still all along, but not where the snapshot has it: drawn where it was
        f["episodes/episode_00003/state/geom/position"][:, 0] += 0.5
    with open_recording(path) as rec:
        assert [o["prim"] for o in rec.models["objects"]] == ["/World/Cube", "/World/ground_plane/geom"]
    with h5py.File(path, "r+") as f:  # back in place, but moving 2 mm once: it moves
        f["episodes/episode_00003/state/geom/position"][:, 0] -= 0.5
        f["episodes/episode_00003/state/geom/position"][100, 2] += 0.002
    with open_recording(path) as rec:
        assert "/World/ground_plane/geom" in [o["prim"] for o in rec.models["objects"]]


def test_other_hdf5_files_are_not_recorder_files(tmp_path):
    with h5py.File(tmp_path / "x.hdf5", "w") as f:
        f["foo"] = 1
    with pytest.raises(NotRecorderFile):
        open_recording(tmp_path / "x.hdf5")


def test_a_file_still_open_for_writing_waits(tmp_path):
    path = copy("ur10", tmp_path)
    holder = subprocess.Popen([sys.executable, "-c", "import h5py, sys; f = h5py.File(sys.argv[1], 'a'); "
                               "print('open', flush=True); sys.stdin.read()", str(path)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "open"
        with pytest.raises(StillWriting):
            open_recording(path)
    finally:
        holder.communicate("")
    open_recording(path).close()


def test_angles_unwrap_around_nonfinite_samples_onto_the_branch_inside_the_limits():
    from types import SimpleNamespace

    from cognitive3d_isaac.readers.episode_recorder import _branch

    true = np.linspace(2.5, 4.5, 50)  # a joint limited to [2, 5] rad turning past pi
    seen = (true + np.pi) % (2 * np.pi) - np.pi
    seen[20] = np.nan
    out = _branch(seen, SimpleNamespace(lower=2.0, upper=5.0, state=None))
    assert np.isnan(out[20]) and np.allclose(np.delete(out, 20), np.delete(true, 20))
