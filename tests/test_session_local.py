"""The ten gate fixtures as sessions, with full models (local only: `tools/test_isaac.sh`): every part passes the
gateway's rules, the pose parts pass the formatter's upload checker, and the recipe comes back bit-exact."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.isaac
pytest.importorskip("isaaclab")
from cognitive3d_isaac.session import events as E, recipe as RC  # noqa: E402
from cognitive3d_isaac.session.build import file_sha256, layout, session  # noqa: E402
from conftest import FORMATTER, GATE_ER, GATE_LAB, formatter_problem  # noqa: E402

ANCHOR_US = 1_794_500_000_000_000
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def made(gate):
    out, t0 = {}, time.time()
    for name, (rec, models) in gate.items():
        starts, shift = layout(rec, anchor_us=ANCHOR_US, now_us=ANCHOR_US)
        h = file_sha256(rec.path)
        out[name] = [session(rec, ep, models, {"scene_id": "scene-1", "version": 1}, h, starts[ep.key], shift_us=shift)
                     for ep in rec.episodes()]
    print(f"made {sum(len(v) for v in out.values())} sessions in {time.time() - t0:.1f} s")
    return out


@pytest.mark.parametrize("name", GATE_ER + GATE_LAB)
def test_every_episode_of_the_gate_becomes_a_session_the_gateway_takes(name, made, gate):
    rec, models = gate[name]
    assert [s.episode for s in made[name]] == rec.keys
    for s in made[name]:
        assert E.problem(s.events_part) is None and s.pose_parts and s.recipe_parts
        assert s.properties["c3d.isaac.models"] == "full" and s.samples == sum(
            len(o.root) for o in rec.episode(s.episode).objects)


@pytest.mark.parametrize("name", GATE_ER + GATE_LAB)
def test_pose_parts_pass_the_formatters_upload_checker(name, made, tmp_path):
    why = formatter_problem()
    if why:
        pytest.skip(why)
    python = REPO / ".venv" / "bin" / "python"  # the checker's own dependencies live in the dev venv
    for s in made[name]:
        d = tmp_path / s.id
        d.mkdir()
        for k, body in enumerate(s.pose_parts, start=1):
            (d / f"{k}.bin").write_bytes(body)
        r = subprocess.run([str(python if python.is_file() else sys.executable), "-m", "c3d_stream_formatter.pose.uploads",
                            str(d)], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(FORMATTER)})
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


@pytest.mark.parametrize("name", GATE_LAB)
def test_isaac_lab_recipes_come_back_bit_exact(name, made, gate):
    import h5py

    rec, _ = gate[name]
    with h5py.File(rec.path) as f:
        for s in made[name]:
            back = RC.read(RC.merge(s.recipe_parts))
            demo = f["data"][s.episode]
            assert back["actions"].tobytes() == demo["actions"][()].tobytes()
            assert back["env_args"] == json.loads(f["data"].attrs["env_args"])
            assert back["facts"]["physics"] == rec.facts["physics"]
