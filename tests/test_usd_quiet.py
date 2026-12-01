"""Reading Isaac Sim's stage snapshots and building models prints none of USD's harmless warnings, which
cluttered `c3d-isaac watch`'s log: Kit's prim metadata the USD outside Kit doesn't know, and material bindings written
before USD asked for MaterialBindingAPI. In a subprocess, as USD prints to stderr itself."""
import subprocess
import sys
from pathlib import Path
from conftest import er_folder

REPO = Path(__file__).resolve().parents[1]
SNAPSHOTS = sorted((REPO / "tests" / "fixtures" / "episode_recorder").glob("*/stage_snapshot.usd"))

SCRIPT = """
import sys
from pxr import Usd, UsdGeom, UsdShade
from cognitive3d_isaac.models import stages
from cognitive3d_isaac.usd_joints import open_stage
for p in sys.argv[1:]:
    open_stage(p).Flatten()
st = Usd.Stage.CreateInMemory()
mesh = UsdGeom.Mesh.Define(st, "/W/Box")
mat = UsdShade.Material.Define(st, "/W/Looks/Red")
mesh.GetPrim().CreateRelationship("material:binding").AddTarget(mat.GetPath())  # bound without the API
stages.export(st, sys.argv[0] + ".usda")
flat = Usd.Stage.Open(sys.argv[0] + ".usda")
assert flat.GetPrimAtPath("/W/Box").HasAPI(UsdShade.MaterialBindingAPI)
print("ok")
"""


def test_snapshots_and_model_builds_print_no_usd_warnings(tmp_path):
    for folder in ("franka_blocks", "franka_pick_place", "gen3", "go2", "h1", "ur10"):
        er_folder(folder)
    assert len(SNAPSHOTS) == 6
    script = tmp_path / "quiet.py"
    script.write_text(SCRIPT)
    p = subprocess.run([sys.executable, str(script), *map(str, SNAPSHOTS)], capture_output=True, text=True,
                       env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"}, timeout=300)
    assert p.returncode == 0 and p.stdout.strip() == "ok", p.stderr[-2000:]
    assert "Failed copying metadata" not in p.stderr and "MaterialBindingAPI is not applied" not in p.stderr, \
        p.stderr[-2000:]
