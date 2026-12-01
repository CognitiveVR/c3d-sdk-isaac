"""The Isaac Lab reader without Isaac Lab (CI): the backend decision on the real fixtures with candidate orders from
Isaac Lab's own answer keys (truth/ref_*.json), and the file rules on small made-up datasets. A stand-in plays the part
Isaac Lab plays at run time (task config and USD joints); test_isaac_lab_local.py checks the real thing."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from cognitive3d_isaac.readers import Refused, open_recording
from cognitive3d_isaac.readers.isaac_lab import Vote, decide
from cognitive3d_isaac.readers.isaac_lab_task import Entity, Joints, Task

FIX = Path(__file__).parent / "fixtures"


def ref(task, backend):
    return json.loads((FIX / "truth" / f"ref_{task}__{backend}.json").read_text())["articulations"]


def joints_from_refs(task, art):
    px, nw = ref(task, "physx")[art], ref(task, "newton")[art]
    return Joints(physx=px["joint_names"], newton=nw["joint_names"],
                  kinds=dict.fromkeys(px["joint_names"], "revolute" if "Anymal" in task else "prismatic"),
                  limits=dict(zip(px["joint_names"], map(tuple, px["limits"]))),
                  defaults=dict(zip(px["joint_names"], px["default"])))


class StandIn:
    """Isaac Lab's part: a task's entities and each articulation's joints."""

    def __init__(self, task, joints, success_term=False, terrain_seed="none"):
        ents = {a: Entity(a, "articulation", "ArticulationCfg", usd_path=f"{a}.usd") for a in joints}
        if terrain_seed != "none":
            ents["terrain"] = Entity("terrain", "terrain", "TerrainImporterCfg",
                                     terrain={"type": "generator", "generator": "TerrainGeneratorCfg", "seed": terrain_seed})
        self._task = Task(task, sim_dt=0.005, decimation=4, success_term=success_term, entities=ents)
        self._joints = joints

    def task(self, name, packages=()):
        assert name == self._task.name
        return self._task

    def joints(self, entity):
        return self._joints[entity.name]


def votes_for(path, task, arts):
    out = {}
    with h5py.File(path) as f:
        for a in arts:
            j = joints_from_refs(task, a)
            v = Vote({"physx": j.physx, "newton": j.newton}, j.limits, j.defaults)
            for k in f["data"]:
                d = f["data"][k]
                v.add(d[f"states/articulation/{a}/joint_position"][:], d[f"initial_state/articulation/{a}/joint_position"][:])
            out[a] = v
    return out


@pytest.mark.parametrize("name,backend", [("anymal_physx", "physx"), ("anymal_newton", "newton")])
def test_anymal_files_pick_the_backend_that_wrote_them(name, backend):
    votes = votes_for(FIX / "isaac_lab" / f"{name}.hdf5", "Isaac-Velocity-Rough-AnymalD", ["robot"])
    assert decide(votes) == (backend, ["robot"])


@pytest.mark.parametrize("name", ["drawer_physx", "drawer_newton"])
def test_drawer_files_cant_be_told(name):
    votes = votes_for(FIX / "isaac_lab" / f"{name}.hdf5", "Isaac-Open-Drawer-Franka", ["cabinet"])
    with pytest.raises(Refused, match="can't tell"):
        decide(votes)


def test_a_robot_touching_its_limits_as_it_falls_still_decides():
    names = ["a", "b"]
    v = Vote({"physx": names, "newton": names[::-1]}, {"a": (-0.5, 0.5), "b": (1.0, 3.0)}, {"a": 0.0, "b": 2.0})
    q = np.tile([0.0, 2.0], (100, 1))
    q[:3, 0] = 0.6  # 3% of samples past a's limit by 0.1
    v.add(q, [[0.0, 2.0]])
    assert v.winner() == "physx"
    q[:10, 0] = 0.6  # 10%: too many
    v2 = Vote(v.orders, {"a": (-0.5, 0.5), "b": (1.0, 3.0)}, {"a": 0.0, "b": 2.0})
    v2.add(q, [[0.0, 2.0]])
    assert v2.winner() is None


def test_deciders_that_disagree_are_refused():
    class Fixed:
        def __init__(self, w):
            self.w = w

        def winner(self):
            return self.w

    with pytest.raises(Refused, match="different physics backends"):
        decide({"a": Fixed("physx"), "b": Fixed("newton")})


def test_anymal_reads_with_the_stand_in():
    lab = StandIn("Isaac-Velocity-Rough-AnymalD", {"robot": joints_from_refs("Isaac-Velocity-Rough-AnymalD", "robot")},
                  terrain_seed=None)
    with open_recording(FIX / "isaac_lab" / "anymal_newton.hdf5", lab=lab) as rec:
        assert rec.recorder == "isaaclab" and rec.facts["physics"] == "newton" and rec.episode_count == 3
        assert rec.facts["step_s"] == pytest.approx(0.02)
        assert any("terrain left out" in n for n in rec.notes)
        ep = rec.episode(rec.keys[0])
    [robot] = ep.objects
    assert [j.name for j in robot.joints] == ref("Isaac-Velocity-Rough-AnymalD", "newton")["robot"]["joint_names"]
    assert ep.start_us is None and ep.outcome == "outcome_unknown"
    assert ep.t_us.tolist() == [k * 20_000 for k in range(len(ep.t_us))]
    assert np.allclose(np.linalg.norm(robot.root[:, 3:], axis=1), 1)


# -- small made-up datasets

def dataset(path, demos, env_name="Isaac-Fake-v0", format_version=1, sim_args=None, extra_states=False, obs=False):
    with h5py.File(path, "w") as f:
        if format_version is not None:
            f.attrs["format_version"] = format_version
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": env_name, "type": 2,
                                             "sim_args": {"dt": 0.01, "decimation": 2} if sim_args is None else sim_args})
        for i, d in enumerate(demos):
            g = data.create_group(f"demo_{i}")
            n = d.get("n", 5)
            g.attrs["num_samples"] = n
            if "success" in d:
                g.attrs["success"] = d["success"]
            g["actions"] = np.zeros((n, 2), np.float32)
            root = np.tile(d.get("root", [1, 2, 3, 0, 0, 0, 1]), (n, 1)).astype(np.float32)
            g["states/articulation/robot/root_pose"] = root
            g["states/articulation/robot/joint_position"] = np.zeros((n, 2), np.float32)
            g["initial_state/articulation/robot/joint_position"] = np.zeros((1, 2), np.float32)
            g["initial_state/articulation/robot/root_pose"] = root[:1]
            if extra_states:
                g["states/deformable_object/cloth/nodal_position"] = np.zeros((n, 4, 3), np.float32)
            if obs:  # as Isaac Lab's recorder writes a policy group of separate terms, and Mimic's annotations
                rng = np.random.default_rng(i)
                g["obs/joint_pos"] = rng.normal(size=(n, 2)).astype(np.float32)
                g["obs/datagen_info/eef_pose/hand"] = rng.normal(size=(n, 4, 4)).astype(np.float32)
                g["obs/datagen_info/subtask_term_signals/grasp"] = rng.random(n) > 0.5
                g["obs/table_cam"] = rng.integers(0, 255, size=(n, 8, 8, 3), dtype=np.uint8)
                g["processed_actions"] = rng.normal(size=(n, 3)).astype(np.float32)
                g["states/articulation/robot/joint_velocity"] = rng.normal(size=(n, 2)).astype(np.float32)
    return path


def fake_lab(success_term=False):
    j = Joints(physx=["j1", "j2"], newton=["j1", "j2"], kinds={"j1": "revolute", "j2": "revolute"},
               limits={"j1": (-1, 1), "j2": (-1, 1)}, defaults={"j1": 0, "j2": 0})
    return StandIn("Isaac-Fake-v0", {"robot": j}, success_term=success_term)


def test_a_file_that_names_no_task_is_refused(tmp_path):
    path = dataset(tmp_path / "d.hdf5", [{}], env_name="")
    with pytest.raises(Refused, match="names no task"):
        open_recording(path, lab=fake_lab())


def test_unknown_format_version_is_refused(tmp_path):
    path = dataset(tmp_path / "d.hdf5", [{}], format_version=2)
    with pytest.raises(Refused, match="format version 2"):
        open_recording(path, lab=fake_lab())


def test_older_files_are_wxyz(tmp_path):
    path = dataset(tmp_path / "d.hdf5", [{"root": [1, 2, 3, 1, 0, 0, 0]}], format_version=None)
    with open_recording(path, lab=fake_lab()) as rec:
        root = rec.episode("demo_0").objects[0].root
    assert root[0].tolist() == [1, 2, 3, 0, 0, 0, 1]


def test_step_time_falls_back_to_the_task_config(tmp_path):
    path = dataset(tmp_path / "d.hdf5", [{}], sim_args={})
    with open_recording(path, lab=fake_lab()) as rec:
        assert rec.facts["step_s"] == pytest.approx(0.02) and any("step time" in n for n in rec.notes)


def test_episodes_without_samples_are_left_out(tmp_path):
    path = dataset(tmp_path / "d.hdf5", [{"n": 4}, {"n": 0}, {"n": 3}])
    with open_recording(path, lab=fake_lab()) as rec:
        assert rec.keys == ["demo_0", "demo_2"] and any("demo_1" in n for n in rec.notes)
        assert [e.index for e in rec.episodes()] == [0, 2]


@pytest.mark.parametrize("success,term,outcome", [(True, True, "succeeded"), (False, True, "aborted"),
                                                   (False, False, "outcome_unknown"), (True, False, "succeeded"),
                                                   (None, True, "outcome_unknown")])
def test_success_flag_is_an_outcome_only_when_the_task_has_a_success_term(tmp_path, success, term, outcome):
    path = dataset(tmp_path / "d.hdf5", [{} if success is None else {"success": success}])
    with open_recording(path, lab=fake_lab(success_term=term)) as rec:
        assert rec.episode("demo_0").outcome == outcome


def test_other_states_arent_drawn_but_are_kept_and_named(tmp_path):
    path = dataset(tmp_path / "d.hdf5", [{}], extra_states=True)
    with open_recording(path, lab=fake_lab()) as rec:
        ep = rec.episode("demo_0")
        assert [o.id for o in ep.objects] == ["robot"]
        assert any("deformable object" in n and "cloth" in n for n in rec.notes)
    assert "states/deformable_object/cloth/nodal_position" in ep.replay["datasets"]


def test_every_dataset_but_the_poses_and_images_is_kept_exact(tmp_path):
    path = dataset(tmp_path / "d.hdf5", [{}], obs=True)
    with open_recording(path, lab=fake_lab()) as rec:
        ep = rec.episode("demo_0")
    r = ep.replay
    assert r["left_out"] == {"obs/table_cam": "images"}
    with h5py.File(path) as f:
        demo = f["data/demo_0"]
        names = []
        demo.visit(lambda n: names.append(n) if isinstance(demo[n], h5py.Dataset) else None)
        posed = {"states/articulation/robot/root_pose", "states/articulation/robot/joint_position"}
        assert sorted(r["datasets"]) == sorted(set(names) - posed - {"obs/table_cam"})
        for p, a in r["datasets"].items():
            assert a.dtype == demo[p].dtype and a.tobytes() == demo[p][()].tobytes(), p
    assert r["velocities"] == ["states/articulation/robot/joint_velocity"]


def test_an_articulation_the_task_doesnt_have_is_refused(tmp_path):
    path = dataset(tmp_path / "d.hdf5", [{}])
    lab = fake_lab()
    lab._task.entities = {}
    with pytest.raises(Refused, match="no articulation named robot"):
        open_recording(path, lab=lab)


MIMIC = r"""
import json, sys
from cognitive3d_isaac.readers.isaac_lab_task import mimic
before = list(sys.path)
why = mimic()
envs = sys.modules.get("isaaclab_mimic.envs")
added = [p for p in sys.path if p not in before]
print(json.dumps({"why": why, "from": envs.__file__ if envs else None, "added": added}))
"""


def _package(root, name, envs="REGISTERED = True\n"):
    (root / name / "envs").mkdir(parents=True)
    (root / name / "__init__.py").write_text("")
    (root / name / "envs" / "__init__.py").write_text(envs)


@pytest.mark.parametrize("case", ["from_source", "installed", "neither", "source_breaks", "installed_breaks"])
def test_mimic_tasks_come_from_the_installed_package_else_from_isaac_labs_folder(case, tmp_path):
    """Isaac Lab's Mimic tasks are registered with no Task packages and nothing installed. Installed Mimic is
    used as is, with this process's path left alone; else its source in the Isaac Lab checkout isaaclab_tasks comes
    from; else why not. Stand-in packages play Isaac Lab here."""
    import os
    import subprocess
    import sys

    source = tmp_path / "IsaacLab" / "source"
    (source / "isaaclab_tasks" / "isaaclab_tasks").mkdir(parents=True)
    (source / "isaaclab_tasks" / "isaaclab_tasks" / "__init__.py").write_text("")
    path = [source / "isaaclab_tasks"]
    breaks = "import no_such_dependency\n"
    if case != "neither":
        _package(source / "isaaclab_mimic", "isaaclab_mimic", breaks if case == "source_breaks" else "REGISTERED = 1\n")
    if case.startswith("installed"):
        _package(tmp_path / "site", "isaaclab_mimic", breaks if case == "installed_breaks" else "REGISTERED = 1\n")
        path.append(tmp_path / "site")
    src = Path(__file__).parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(p) for p in [*path, src])}
    run = subprocess.run([sys.executable, "-c", MIMIC], env=env, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.strip().splitlines()[-1])
    there = str(source / "isaaclab_mimic")
    if case == "from_source":
        assert out == {"why": None, "from": f"{there}/isaaclab_mimic/envs/__init__.py", "added": [there]}
    elif case == "installed":
        assert out == {"why": None, "from": str(tmp_path / "site" / "isaaclab_mimic" / "envs" / "__init__.py"),
                       "added": []}
    elif case == "neither":
        assert out["from"] is None and out["added"] == [] and "isn't installed" in out["why"]
    elif case == "source_breaks":
        assert out["added"] == [there] and f"can't be loaded from {there}" in out["why"]
        assert "no_such_dependency" in out["why"]
    else:
        assert out["added"] == [] and "can't be imported" in out["why"] and "no_such_dependency" in out["why"]
