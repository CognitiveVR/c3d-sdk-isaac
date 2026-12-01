"""Shared test setup. The `formatter` marker needs a local checkout of c3d-stream-formatter (private; the plugin only
tests against it): C3D_STREAM_FORMATTER or ~/cvr/c3d-stream-formatter, at the pinned commit.

The public repository leaves out the fixtures made from NVIDIA's Isaac Sim assets: each Episode Recorder folder's stage
snapshot and models/. Tests reach them through need() and er_folder(), so there they skip, saying why; the private
repository runs them all."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
LEFT_OUT = "made from NVIDIA's Isaac Sim assets, so the public repository leaves it out (the private one runs this test)"
FORMATTER_PIN = "e872249"
FORMATTER = Path(os.environ.get("C3D_STREAM_FORMATTER", Path.home() / "cvr" / "c3d-stream-formatter"))


def need(path):
    """path, or the test skips when it isn't here (a fixture the public repository leaves out)."""
    path = Path(path)
    if not path.exists():
        pytest.skip(f"{path.relative_to(FIXTURES)}: {LEFT_OUT}")
    return path


def er_folder(name):
    """An Episode Recorder fixture folder, its stage snapshot needed when it has one (its sidecar says so)."""
    folder = FIXTURES / "episode_recorder" / name
    if (folder / "stage_snapshot.sidecar.json").exists():
        need(folder / "stage_snapshot.usd")
    return folder


def formatter_problem():
    """None when the checkout is usable, else why not."""
    if not (FORMATTER / "c3d_stream_formatter").is_dir():
        return f"no c3d-stream-formatter checkout at {FORMATTER}"
    head = subprocess.run(["git", "-C", str(FORMATTER), "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True)
    if head.returncode == 0 and head.stdout.strip() != FORMATTER_PIN:
        return f"c3d-stream-formatter is at {head.stdout.strip()}, the tests pin {FORMATTER_PIN}"
    return None


@pytest.fixture(scope="session")
def formatter():
    why = formatter_problem()
    if why:
        pytest.skip(why)
    if str(FORMATTER) not in sys.path:
        sys.path.insert(0, str(FORMATTER))
    import c3d_stream_formatter
    return c3d_stream_formatter


def pytest_configure(config):
    config.addinivalue_line("markers", "formatter: checks against Cognitive3D's pose decoder (not public; not in CI)")


GATE_ER = ["franka_blocks", "gen3", "go2", "h1", "ur10"]
GATE_LAB = ["stack_physx", "anymal_physx", "lift_franka", "reach_ur10", "h1_flat"]


@pytest.fixture(scope="session")
def gate(tmp_path_factory):
    """The ten gate fixtures, read, with full models built in one Isaac Sim run: {name: (recording, models)}. Isaac only."""
    import time

    from cognitive3d_isaac.models.build import build_all
    from cognitive3d_isaac.readers import open_recording

    fix = Path(__file__).parent / "fixtures"
    paths = [next((fix / "episode_recorder" / f).glob("*.hdf5")) for f in GATE_ER] + \
        [fix / "isaac_lab" / f"{n}.hdf5" for n in GATE_LAB]
    recs = [open_recording(p) for p in paths]
    t0 = time.time()
    models = build_all(recs, "full", cache=tmp_path_factory.mktemp("models"), log=print)
    print(f"built {sum(len(m) for m in models)} models for {len(recs)} files in {time.time() - t0:.1f} s")
    yield {name: (rec, m) for name, rec, m in zip(GATE_ER + GATE_LAB, recs, models)}
    for rec in recs:
        rec.close()


@pytest.fixture(autouse=True)
def no_os_keyring(monkeypatch):
    """Tests never read or write this machine's keyring; the ones about sign-in hand in a keyring of their own."""
    import cognitive3d_isaac.account as account

    monkeypatch.setattr(account, "keyring_backend", lambda: (None, "turned off in tests"))
