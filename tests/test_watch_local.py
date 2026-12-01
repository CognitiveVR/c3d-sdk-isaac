"""`c3d-isaac watch` with Isaac Lab (local only: `tools/test_isaac.sh`): Isaac Lab's own recorder writes a dataset into
a watched folder. Nothing goes up while the recorder has it open; it goes up once the recorder closes it."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.isaac
pytest.importorskip("isaaclab")
from cognitive3d_isaac.c3d import C3D  # noqa: E402
from cognitive3d_isaac.state import Record, file_sha256  # noqa: E402
from cognitive3d_isaac.uploader import Uploader  # noqa: E402
from cognitive3d_isaac.watcher import Watcher  # noqa: E402
from fake_c3d import Clock, FakeC3D  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def test_a_dataset_goes_up_once_isaac_labs_recorder_closes_it(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    fake, clock = FakeC3D(), Clock()
    record = Record(tmp_path / "state.sqlite3")
    try:
        c3d = C3D(fake.url, fake.url, 719, "d", "o", "k", sleep=clock.sleep, clock=clock)
        up = Uploader(c3d, record, models="boxes", cache=tmp_path / "cache", log=print, sleep=clock.sleep,
                      clock=clock, settle_s=0)
        w = Watcher(record, up, quiet_s=2, log=print)
        assert w.add(runs) == []
        log = (tmp_path / "recorder.log").open("w")
        proc = subprocess.Popen(
            [sys.executable, str(REPO / "tools/fixtures/record_isaaclab.py"), "--task", "Isaac-Reach-UR10",
             "--out", str(runs), "--name", "live", "--steps", "300", "--truth_dir", str(tmp_path / "truth"),
             "env.episode_length_s=2.0"],
            cwd=Path(sys.prefix).parent, env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}, stdout=log,
            stderr=subprocess.STDOUT)
        reasons, results, went_up = set(), [], None
        while proc.poll() is None:  # Isaac Sim takes a while to shut down after the recorder closes the file
            w.next_scan = 0
            res = w.step()
            if res is not None:
                results.append(res)
                went_up = record.see(res.path)  # what went up: the file as it was then
            reasons |= {r["reason"] for r in record.listing(runs)}
            time.sleep(1)
        assert proc.returncode == 0, (tmp_path / "recorder.log").read_text()[-2000:]
        assert any(r and r.startswith("still writing") for r in reasons), reasons
        deadline = time.time() + 120
        while time.time() < deadline and not results:
            w.next_scan = 0
            res = w.step()
            results += [res] if res else []
            time.sleep(1)
        [res] = results
        assert res.status == "uploaded", res
        assert len(res.sessions) == 5 and set(res.sessions) == set(fake.sessions)
        assert went_up is None or went_up == file_sha256(runs / "live.hdf5"), "went up before it was finished"
    finally:
        record.close()
        fake.close()
