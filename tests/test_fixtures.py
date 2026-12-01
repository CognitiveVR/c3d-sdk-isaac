"""The fixtures are real recorder files: check each opens and has the layout its recorder writes. Plain h5py, so CI runs
it (it also catches a checkout without Git LFS, where the files are pointer stubs)."""
import json
from pathlib import Path

import h5py
import pytest
from conftest import er_folder

F = Path(__file__).parent / "fixtures"
LAB = sorted((F / "isaac_lab").glob("*.hdf5"))
# session_never_opened: what Episode Recorder leaves when Open Session fails, no episodes
ER = sorted(p for p in (F / "episode_recorder").iterdir() if p.is_dir() and p.name != "session_never_opened")


def test_there_are_five_of_each_format_for_the_gate():
    assert len(LAB) >= 5 and len(ER) >= 5


@pytest.mark.parametrize("path", LAB, ids=lambda p: p.stem)
def test_isaac_lab_dataset(path):
    truth = json.loads((F / "truth" / f"{path.stem}.truth.json").read_text())
    with h5py.File(path, "r") as f:
        assert int(f.attrs["format_version"]) == 1
        env_args = json.loads(f["data"].attrs["env_args"])
        assert env_args["env_name"] == truth["task"]
        assert {"dt", "decimation"} <= set(env_args["sim_args"])
        demos = [f["data"][k] for k in f["data"]]
        assert demos and all(int(d.attrs["num_samples"]) > 0 for d in demos)
        for name, art in truth["articulations"].items():
            q = demos[0][f"states/articulation/{name}/joint_position"]
            assert q.shape == (int(demos[0].attrs["num_samples"]), len(art["joint_names"]))


@pytest.mark.parametrize("folder", ER, ids=lambda p: p.name)
def test_episode_recorder_file(folder):
    [h5] = folder.glob("*.hdf5")
    with h5py.File(h5, "r") as f:
        assert int(f.attrs["schema_version"]) == 2
        eps = f["episodes"]
        assert int(f.attrs["num_episodes"]) == len(eps) > 0
        assert all(int(eps[e].attrs["num_frames"]) > 0 for e in eps)
        tracks = json.loads(f["manifest/tracks"][()])
        assert any(t["type"] == "articulation" for t in tracks)
        snap = f.attrs.get("stage_snapshot")
        assert (snap is not None) == (folder.name != "franka_no_snapshot")
        if snap:
            assert (er_folder(folder.name) / snap).stat().st_size > 1000
