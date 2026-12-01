"""Kill soak (local; Isaac Lab's Python, as tools/test_isaac.sh runs it): `c3d-isaac watch` over the 10 gate
fixtures, killed with SIGKILL at random moments, then left to finish. Each round adds new work first: copies of gate
fixtures with other content (one more file attribute), so every kill lands while something is being sent. Against the
stand-in for C3D, which runs here and outlives every kill. Afterwards every file must be uploaded, each of its episodes
one session in one scene version, with every pose sample the record says was sent and one copy of each recipe part,
and no scene version to spare.

    tools/soak_kill.sh [--kills 30] [--per-round 2] [--seed 1] [--models boxes]
"""
import argparse
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from fake_c3d import FakeC3D  # noqa: E402

LAB = ("reach_ur10", "lift_franka", "anymal_physx", "h1_flat", "stack_physx")
ER = ("gen3", "franka_blocks", "ur10", "go2", "h1")
CLI = "import sys; from cognitive3d_isaac import cli; sys.exit(cli.main(sys.argv[1:]))"


def variant(runs, rnd, k):
    """A copy of a gate fixture with other content, so another file: Isaac Lab or Episode Recorder at random."""
    import h5py

    fix = REPO / "tests" / "fixtures"
    if rnd.random() < 0.5:
        name = rnd.choice(LAB)
        dst = runs / "isaac_lab" / f"{name}_{k}.hdf5"
        shutil.copy(fix / "isaac_lab" / f"{name}.hdf5", dst)
    else:
        name = rnd.choice(ER)
        shutil.copytree(fix / "episode_recorder" / name, runs / f"{name}_{k}")
        dst = next((runs / f"{name}_{k}").glob("*.hdf5"))
    with h5py.File(dst, "a") as f:
        f.attrs["soak_round"] = k
    os.utime(dst, (time.time() - 3600,) * 2)


def gate(runs):
    fix = REPO / "tests" / "fixtures"
    for name in LAB:
        (runs / "isaac_lab").mkdir(parents=True, exist_ok=True)
        shutil.copy(fix / "isaac_lab" / f"{name}.hdf5", runs / "isaac_lab" / f"{name}.hdf5")
    for name in ER:
        shutil.copytree(fix / "episode_recorder" / name, runs / name)
    for p in runs.rglob("*.hdf5"):
        os.utime(p, (time.time() - 3600,) * 2)  # finished an hour ago


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kills", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--models", default="boxes")
    ap.add_argument("--per-round", type=int, default=2, help="new files added before each start")
    ap.add_argument("--after", type=float, nargs=2, default=(2.0, 10.0), metavar=("MIN_S", "MAX_S"),
                    help="each kill comes this long after the start, at random")
    args = ap.parse_args(argv)
    rnd = random.Random(args.seed)
    work = Path(tempfile.mkdtemp(prefix="soak-"))
    fake = FakeC3D()
    try:
        runs = work / "runs"
        gate(runs)
        env = {**os.environ, "C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url, "C3D_DEVELOPER_API_KEY": "d",
               "C3D_APPLICATION_API_KEY": "k", "C3D_ORG_API_KEY": "o", "XDG_DATA_HOME": str(work / "data"),
               "XDG_CACHE_HOME": str(work / "cache"), "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
               "OMNI_KIT_ACCEPT_EULA": "YES"}
        log = open(work / "watch.log", "w")

        def start(*extra):
            return subprocess.Popen([sys.executable, "-c", CLI, "watch", *extra, "--models", args.models],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)

        t0 = time.monotonic()
        first = True
        for k in range(args.kills):
            if not first:
                for j in range(args.per_round):
                    variant(runs, rnd, k * args.per_round + j)
            p = start(str(runs), "--existing", "upload") if first else start()
            first = False
            wait = rnd.uniform(*args.after)
            try:
                p.wait(wait)
            except subprocess.TimeoutExpired:
                p.send_signal(signal.SIGKILL)
                p.wait()
            print(f"kill {k + 1}: after {wait:.1f} s, {len(fake.sessions)} sessions held", flush=True)
        p = start("--once")
        p.wait(1800)
        took = time.monotonic() - t0
        print(f"finished: exit {p.returncode}, {took:.0f} s in all", flush=True)
        return check(fake, work, runs, took)
    finally:
        fake.close()
        print(f"work folder: {work}")


def check(fake, work, runs, took):
    from cognitive3d_isaac.state import Record

    record = Record(work / "data" / "cognitive3d-isaac" / "state.sqlite3")
    problems, sessions = [], 0
    try:
        rows = {r["hash"]: r for r in record.listing() if r["hash"]}
        for h, r in rows.items():
            f = record.file(h)
            if f["status"] != "uploaded":
                problems.append(f"{r['path']}: {f['status']}: {f['reason']}")
                continue
            held = [sid for sid, s in fake.sessions.items() if s["properties"].get("c3d.isaac.file_hash") == h]
            ids = [s["id"] for s in f["sessions"]]
            if sorted(held) != sorted(ids) or len(ids) != f["episodes"]:
                problems.append(f"{r['path']}: {f['episodes']} episodes, record {len(ids)} sessions, C3D {len(held)}")
            for s in f["sessions"]:
                sessions += 1
                c = fake.sessions.get(s["id"]) or {}
                if len(c.get("visits") or []) != 1:
                    problems.append(f"{s['id']}: in {len(c.get('visits') or [])} scene versions")
                if s["samples"] and fake.samples(s["id"]) != s["samples"]:
                    problems.append(f"{s['id']}: pose {fake.samples(s['id'])}, sent {s['samples']}")
                parts = [d["part"] for d in fake.freeform if d["sessionid"] == s["id"]]
                if not parts or len(parts) != len(set(parts)):
                    problems.append(f"{s['id']}: recipe parts {parts}")
        scenes = {(record.file(h)["scene"]["scene_id"], str(record.file(h)["scene"]["version_id"])) for h in rows}
        versions = sum(len(s["versions"]) for s in fake.scenes.values())
        if versions != len(scenes):
            problems.append(f"{versions} scene versions in C3D for {len(scenes)} used")
        found = len(list(runs.rglob("*.hdf5")))
        if len(rows) != found:
            problems.append(f"{len(rows)} files known, {found} in the folder")
    finally:
        record.close()
    print(f"{len(rows)} files, {sessions} sessions, {len(fake.scenes)} scenes; "
          + ("no problems" if not problems else f"{len(problems)} problems:"))
    for p in problems:
        print(f"  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
