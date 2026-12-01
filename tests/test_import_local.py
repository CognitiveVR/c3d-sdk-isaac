"""The importer with the gate's full models (local only: `tools/test_isaac.sh`): the ten gate fixtures uploaded to the
stand-in for C3D (Isaac Lab ones with recipe full), then imported back. Copies are bit-identical; rebuilds hold what the
recipe carries bit-exact, Isaac Lab states within the pose stream's steps, Episode Recorder link poses within 0.3 mm
and 0.04° (errors add up along a robot's chain). `tools/replay_validate.py` replays a dataset in Isaac Lab."""
import h5py
import numpy as np
import pytest

pytestmark = pytest.mark.isaac
pytest.importorskip("isaaclab")
import cognitive3d_isaac.importer as I  # noqa: E402
from cognitive3d_isaac.state import Record  # noqa: E402
from cognitive3d_isaac.uploader import Uploader  # noqa: E402
from conftest import GATE_LAB  # noqa: E402
from fake_c3d import Clock, FakeC3D  # noqa: E402
from test_upload import client  # noqa: E402


def angle(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    b = b * np.sign((a * b).sum(axis=-1, keepdims=True))
    return np.degrees(4 * np.arctan2(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1)))


@pytest.fixture(scope="module")
def imported(gate, tmp_path_factory):
    import cognitive3d_isaac.models.build as MB

    tmp = tmp_path_factory.mktemp("import")
    fake, record, clock = FakeC3D(), Record(tmp / "state.sqlite3"), Clock()
    models = {rec.path: m for rec, m in gate.values()}
    ids = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MB, "build_all", lambda recs, *a, **k: [models[r.path] for r in recs])
        for name, (rec, _) in gate.items():
            up = Uploader(client(fake.url, clock), record, recipe="full" if name in GATE_LAB else "basic",
                          log=lambda m: None, sleep=clock.sleep, clock=clock)
            res = up.upload(rec.path)
            assert res.status == "uploaded", (name, res.reason)
            ids += res.sessions
    c3d = client(fake.url, clock)
    out = {"copied": I.run(c3d, record, tmp / "copied", links=ids, log=lambda m: None),
           "rebuilt": I.run(c3d, record, tmp / "rebuilt", links=ids, rebuild=True, log=lambda m: None)}
    yield out, {str(rec.path): name for name, (rec, _) in gate.items()}, record
    fake.close()
    record.close()


def _pairs(report, paths, record):
    for e in report.episodes:
        src = next(p for p in record.paths_of(e.file_hash) if p in paths)
        group = "data" if e.recorder == "isaaclab" else "episodes"
        with h5py.File(src) as a, h5py.File(e.output) as b:
            yield paths[src], e, a[group][e.key], b[group][e.written_as]


def test_every_gate_session_comes_back_both_ways(imported):
    out, paths, _ = imported
    for way in ("copied", "rebuilt"):
        assert len(out[way].episodes) == 41 and not out[way].failed and {e.how for e in out[way].episodes} == {way}


def test_copies_are_bit_identical(imported):
    out, paths, record = imported
    for name, e, a, b in _pairs(out["copied"], paths, record):
        names = []
        a.visit(lambda n: names.append(n) if isinstance(a[n], h5py.Dataset) else None)
        assert names and all(a[n][()].tobytes() == b[n][()].tobytes() for n in names), (name, e.key)
        assert dict(a.attrs) == dict(b.attrs)


def test_rebuilds_hold_the_recipe_exact_and_poses_within_the_steps(imported):
    out, paths, record = imported
    for name, e, a, b in _pairs(out["rebuilt"], paths, record):
        names = []
        a.visit(lambda n: names.append(n) if isinstance(a[n], h5py.Dataset) else None)
        for n in names:
            if n.startswith("obs/") and a[n].ndim >= 4:  # camera images: in C3D as video only
                assert n not in b
                continue
            x, y = a[n][()], b[n][()]
            assert np.isfinite(y).all(), (name, n)
            if n.startswith(("actions", "initial_state", "meta/time", "obs", "processed_actions")) or \
                    n.endswith("_velocity"):
                assert x.tobytes() == y.tobytes(), (name, e.key, n)
            elif n.endswith("root_pose"):
                assert np.abs(x[:, :3] - y[:, :3]).max() <= 5.1e-5 and angle(x[:, 3:], y[:, 3:]).max() < 0.012, n
            elif n.endswith("joint_position"):
                assert np.abs(x - y).max() < 3e-4, (name, n)
            elif n.endswith(("position", "positions")):
                assert np.abs(x - y).max() < 3e-4, (name, n)
            elif n.endswith(("orientation", "orientations")):
                assert angle(x.astype(float), y.astype(float)).max() < 0.04, (name, n)
