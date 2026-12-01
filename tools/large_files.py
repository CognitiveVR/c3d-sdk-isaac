"""Large files (local; Isaac Lab's Python, as tools/test_isaac.sh runs it): each file is made from a gate fixture,
then `c3d-isaac upload` sends it to the stand-in for C3D in a process of its own, whose peak memory and time are
reported. The stand-in runs here, so what it keeps doesn't count against the upload.

    lab_1000      lift_franka's 3 demos copied to 1,000
    lab_camera    stack_physx's 5 demos copied to 10, each with 236 camera frames (480 x 640 RGB) in obs: 2.2 GB the
                  reader must leave on disk (the task has no camera, so they're no camera's frames)
    lab_video     stack_visuomotor's 2 demos copied to 40: two cameras' 200 x 200 frames, 4,800 each, encoded and sent
                  as camera chunks
    er_300        an Episode Recorder file (h1) with its 3 episodes copied to 300
    lab_3, lab_5  lift_franka and stack_physx as they are: what an Isaac Lab upload costs before its size counts

    tools/large_files.sh [--only lab_1000 ...] [--keep]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from fake_c3d import FakeC3D  # noqa: E402

FIX = REPO / "tests" / "fixtures"
CHILD = """import json, resource, sys, time
from cognitive3d_isaac import cli
t0 = time.monotonic()
code = cli.main(sys.argv[1:])
print("@@" + json.dumps({"code": code, "s": time.monotonic() - t0,
                         "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}), file=sys.stderr)
"""


def lab_copies(src, dst, n, camera=False):
    shutil.copy(src, dst)
    with h5py.File(dst, "a") as f:
        data = f["data"]
        have = sorted(data, key=lambda k: int(k.split("_")[1]))
        for k in range(len(have), n):
            f.copy(data[have[k % len(have)]], data, name=f"demo_{k}")
        data.attrs["total"] = int(sum(int(data[k].attrs["num_samples"]) for k in data))
        if camera:
            for k in data:
                steps = int(data[k].attrs["num_samples"])
                cam = data[k]["obs"].create_dataset("camera_rgb", (steps, 480, 640, 3), dtype=np.uint8,
                                                    chunks=(1, 480, 640, 3))
                frame = np.random.default_rng(int(k.split("_")[1])).integers(0, 255, (480, 640, 3), dtype=np.uint8)
                for t in range(steps):
                    cam[t] = frame
    return dst


def er_copies(src_dir, dst_dir, n):
    shutil.copytree(src_dir, dst_dir)
    path = next(dst_dir.glob("*.hdf5"))
    with h5py.File(path, "a") as f:
        eps = f["episodes"]
        have = sorted(eps)
        for k in range(len(have), n):
            name = f"episode_{k:05d}"
            f.copy(eps[have[k % len(have)]], eps, name=name)
            eps[name].attrs["episode_index"] = k
    return path


def make(work, which):
    if which in ("lab_3", "lab_5"):
        src = FIX / "isaac_lab" / ("lift_franka.hdf5" if which == "lab_3" else "stack_physx.hdf5")
        shutil.copy(src, work / f"{which}.hdf5")
        return work / f"{which}.hdf5"
    if which == "lab_1000":
        return lab_copies(FIX / "isaac_lab" / "lift_franka.hdf5", work / "lab_1000.hdf5", 1000)
    if which == "lab_camera":
        return lab_copies(FIX / "isaac_lab" / "stack_physx.hdf5", work / "lab_camera.hdf5", 10, camera=True)
    if which == "lab_video":
        return lab_copies(FIX / "isaac_lab" / "stack_visuomotor.hdf5", work / "lab_video.hdf5", 40)
    return er_copies(FIX / "episode_recorder" / "h1", work / "er_300", 300)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["lab_3", "lab_5", "lab_1000", "lab_camera", "lab_video", "er_300"])
    ap.add_argument("--keep", action="store_true", help="keep the work folder (the files are large)")
    args = ap.parse_args(argv)
    work = Path(tempfile.mkdtemp(prefix="large-"))
    fake = FakeC3D()
    out = []
    try:
        env = {**os.environ, "C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url, "C3D_DEVELOPER_API_KEY": "d",
               "C3D_APPLICATION_API_KEY": "k", "C3D_ORG_API_KEY": "o", "XDG_DATA_HOME": str(work / "data"),
               "XDG_CACHE_HOME": str(work / "cache"), "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
               "OMNI_KIT_ACCEPT_EULA": "YES"}
        for which in args.only:
            t0 = time.monotonic()
            path = make(work, which)
            os.utime(path, (time.time() - 3600,) * 2)
            made = time.monotonic() - t0
            before, chunks = len(fake.sessions), len(fake.cameras)
            p = subprocess.run([sys.executable, "-c", CHILD, "upload", str(path), "--models", "boxes", "--json"],
                               env=env, capture_output=True, text=True, timeout=3600)
            stats = next((json.loads(line[2:]) for line in p.stderr.splitlines() if line.startswith("@@")), {})
            text = p.stdout  # Isaac Lab may print before the result
            at = 0 if text.startswith("{") else text.find("\n{") + 1
            result = json.loads(text[at:]) if at or text.startswith("{") else {}
            row = {"file": which, "size_mb": round(path.stat().st_size / 2 ** 20), "made_s": round(made, 1),
                   "status": result.get("status"), "reason": result.get("reason"),
                   "sessions": len(result.get("sessions") or []), "held": len(fake.sessions) - before,
                   "camera_chunks": len(fake.cameras) - chunks,
                   "upload_s": round(stats.get("s", 0), 1), "peak_mb": round(stats.get("peak_mb", 0))}
            out.append(row)
            print(json.dumps(row), flush=True)
            if p.returncode != 0:
                print(p.stderr[-3000:], flush=True)
    finally:
        fake.close()
        if args.keep:
            print(f"work folder: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)
    return 0 if all(r["status"] == "uploaded" and r["sessions"] == r["held"] for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
