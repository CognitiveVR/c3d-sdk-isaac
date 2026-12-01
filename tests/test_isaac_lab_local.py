"""The Isaac Lab reader with Isaac Lab itself (local only: `tools/test_isaac.sh`): task configs resolved, joint orders
and limits computed from each asset's USD, against what Isaac Lab reported when the fixtures were recorded (truth/)."""
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.isaac
isaaclab = pytest.importorskip("isaaclab")
from cognitive3d_isaac.readers import Refused, open_recording  # noqa: E402
from cognitive3d_isaac.readers.isaac_lab_task import IsaacLab  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
READABLE = ["stack_physx", "anymal_physx", "anymal_newton", "lift_franka", "reach_ur10", "h1_flat"]


def truth(name):
    t = json.loads((FIX / "truth" / f"{name}.truth.json").read_text())
    return t, "newton" if "Newton" in t["physics"] else "physx"


@pytest.mark.parametrize("name", READABLE)
def test_joint_names_are_isaac_labs_and_the_backend_is_right_when_it_matters(name):
    t, backend = truth(name)
    with open_recording(FIX / "isaac_lab" / f"{name}.hdf5") as rec:
        assert rec.facts["task"] == t["task"] and rec.facts["physics"] in (backend, None)
        assert rec.facts["physics"] == backend or not rec.facts["joint_order"]["scores"]  # None only when orders agree
        for ep in rec.episodes():
            robots = {o.id: [j.name for j in o.joints] for o in ep.objects if o.kind == "robot"}
            assert robots == {a: v["joint_names"] for a, v in t["articulations"].items()}
            assert sorted(o.id for o in ep.objects if o.kind == "rigid") == sorted(t["rigid_objects"])


@pytest.mark.parametrize("name", READABLE + ["drawer_physx", "drawer_newton"])
def test_usd_rules_give_isaac_labs_order_on_the_backend_that_wrote_the_file(name):
    t, backend = truth(name)
    lab = IsaacLab()
    task = lab.task(t["task"])
    for a, v in t["articulations"].items():
        j = lab.joints(task.entities[a])
        assert getattr(j, backend) == v["joint_names"]


@pytest.mark.parametrize("task", ["Isaac-Velocity-Rough-AnymalD", "Isaac-Open-Drawer-Franka"])
def test_orders_limits_and_defaults_match_isaac_lab_on_both_backends(task):
    lab = IsaacLab()
    t = lab.task(task)
    for backend in ("physx", "newton"):
        ref = json.loads((FIX / "truth" / f"ref_{task}__{backend}.json").read_text())["articulations"]
        for a, r in ref.items():
            j = lab.joints(t.entities[a])
            assert getattr(j, backend) == r["joint_names"]
            for n, (lo, hi), d in zip(r["joint_names"], r["limits"], r["default"]):
                assert j.limits[n] == pytest.approx((lo, hi), abs=1e-4) and j.defaults[n] == pytest.approx(d, abs=1e-6)


@pytest.mark.parametrize("name", ["drawer_physx", "drawer_newton"])
def test_drawer_files_are_refused_because_the_order_cant_be_told(name):
    with pytest.raises(Refused, match="can't tell whether PhysX or Newton"):
        open_recording(FIX / "isaac_lab" / f"{name}.hdf5")


def test_terrain_without_a_seed_is_left_out_and_said_so():
    with open_recording(FIX / "isaac_lab" / "anymal_physx.hdf5") as rec:
        assert any("terrain left out" in n and "seed" in n for n in rec.notes)
        assert rec.models["entities"]["terrain"]["terrain"]["seed"] is None


def test_a_task_nothing_registers_is_refused_saying_its_package_isnt_installed(tmp_path):
    import h5py
    with h5py.File(tmp_path / "x.hdf5", "w") as f:
        f.attrs["format_version"] = 1
        f.create_group("data").attrs["env_args"] = json.dumps({"env_name": "Isaac-No-Such-Task-v0", "sim_args": {}})
    with pytest.raises(Refused, match="no package this Python can import registers it. Install the package"):
        open_recording(tmp_path / "x.hdf5")


OWN_TASK = r"""
import json, sys
from cognitive3d_isaac.readers import open_recording
with open_recording(sys.argv[1]) as rec:
    eps = list(rec.episodes())
    print(json.dumps({"task": rec.facts["task"], "episodes": len(eps), "imported": "c3d_test_tasks" in sys.modules}))
"""


def test_your_own_task_is_found_without_task_packages(tmp_path):
    """A file naming a task from the user's own package (tests/c3d_test_tasks registers C3D-Test-Reach-UR10)
    is read with no Task packages: the plugin finds the package and imports it. In a process of its own, so nothing
    earlier tests imported registers the task first."""
    import os
    import shutil
    import subprocess
    import sys

    import h5py

    path = tmp_path / "own_task.hdf5"
    shutil.copy(FIX / "isaac_lab" / "reach_ur10.hdf5", path)
    with h5py.File(path, "a") as f:
        args = json.loads(f["data"].attrs["env_args"])
        f["data"].attrs["env_args"] = json.dumps({**args, "env_name": "C3D-Test-Reach-UR10"})
    tests = str(Path(__file__).parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([tests, os.environ.get("PYTHONPATH", "")])}
    p = subprocess.run([sys.executable, "-c", OWN_TASK, str(path)], capture_output=True, text=True, timeout=600,
                       env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert got == {"task": "C3D-Test-Reach-UR10", "episodes": 5, "imported": True}, got


def test_mimic_tasks_need_no_task_packages(tmp_path):
    """A file naming one of Isaac Lab's Mimic tasks is read with no Task packages. Mimic isn't installed in
    this Isaac Lab's venv, so its source in the checkout is what registers the task here."""
    import h5py

    task = "Isaac-Stack-Cube-Franka-IK-Rel-Mimic-v0"
    with h5py.File(tmp_path / "x.hdf5", "w") as f:
        f.attrs["format_version"] = 1
        f.create_group("data").attrs["env_args"] = json.dumps({"env_name": task, "sim_args": {}})
    with pytest.raises(Refused, match="no episode with samples"):  # past the task: refused only for holding nothing
        open_recording(tmp_path / "x.hdf5")
    assert IsaacLab().task(task).entities["robot"].kind == "articulation"


READ_ALL = r"""
import ctypes, json, os, sys
libc = ctypes.CDLL("libc.so.6")
def rss():
    libc.malloc_trim(0)  # what the process holds, not what the allocator keeps of freed memory
    return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 2 ** 20
from cognitive3d_isaac.readers import open_recording
with open_recording(sys.argv[1]) as rec:
    eps = rec.episodes()
    next(eps)
    first = rss()
    n = 1 + sum(1 for _ in eps)
    last = rss()
print(json.dumps({"episodes": n, "grew_mb": last - first}))
"""


def test_reading_a_1000_demo_file_holds_memory_flat(tmp_path):
    """With HDF5's metadata cache at its default, reading a 1,000-demo file grew the process by 217 MB, held
    until the file closed; capped, by 27 MB. In a process of its own, measured after the allocator gives back what was
    freed."""
    import os
    import subprocess
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    from large_files import lab_copies

    path = lab_copies(FIX / "isaac_lab" / "lift_franka.hdf5", tmp_path / "lab_1000.hdf5", 1000)
    p = subprocess.run([sys.executable, "-c", READ_ALL, str(path)], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ))
    assert p.returncode == 0, p.stderr[-2000:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert got["episodes"] == 1000 and got["grew_mb"] < 40, got
