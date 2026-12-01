"""Articulations from the Episode Recorder fixtures' stage snapshots: root body, tree, and both joint orders against the
orders Isaac reported (truth/: the snapshots were recorded on PhysX; h1_flat is Isaac Lab's H1 on Newton)."""
import json
from pathlib import Path

import numpy as np
import pytest

from cognitive3d_isaac.usd_joints import StageJoints, open_stage
from conftest import er_folder

FIX = Path(__file__).parent / "fixtures"
ROBOTS = {  # folder: (asset prim, root body, fixed base, movable joints)
    "franka_blocks": ("/World/Franka", "/World/Franka/Geometry/panda_link0", True, 9),
    "ur10": ("/World/UR10", "/World/UR10/base_link", True, 6),
    "go2": ("/World/Go2", "/World/Go2/base", False, 12),
    "gen3": ("/World/Gen3", "/World/Gen3/base_link", True, 7),
    "h1": ("/World/H1", "/World/H1/pelvis", False, 19),
}


def stage_joints(folder):
    return StageJoints(open_stage(er_folder(folder) / "stage_snapshot.usd"))


@pytest.mark.parametrize("folder", ROBOTS)
def test_one_articulation_with_its_root_body_and_every_joint(folder):
    asset, root, fixed, movable = ROBOTS[folder]
    [a] = stage_joints(folder).articulations
    assert (a.asset_prim, a.root_body, a.anchor is not None, len(a.movable)) == (asset, root, fixed, movable)
    assert not a.loops and not a.unsupported
    assert a.bodies[0] == root and len(set(a.bodies)) == len(a.bodies)


@pytest.mark.parametrize("folder", ROBOTS)
def test_physx_order_is_the_order_isaac_reported(folder):
    [a] = stage_joints(folder).articulations
    assert a.physx_order() == [str(n) for n in np.load(FIX / "truth" / f"{folder}.truth.npz")["dof_names"]]


def test_newton_order_is_isaac_labs_on_newton():
    [a] = stage_joints("h1").articulations
    lab = json.loads((FIX / "truth" / "h1_flat.truth.json").read_text())["articulations"]["robot"]["joint_names"]
    assert a.newton_order() == lab != a.physx_order()


def test_limits_in_radians_and_unlimited_joints():
    [a] = stage_joints("gen3").articulations
    lim = {j.name: (j.lower, j.upper) for j in a.movable}
    assert lim["joint_1"] == (-np.inf, np.inf)  # continuous
    assert lim["joint_2"] == pytest.approx((-2.41, 2.41), abs=0.01)  # 138.08 degrees
