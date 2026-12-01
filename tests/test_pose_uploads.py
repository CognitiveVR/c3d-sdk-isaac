"""Our parts through the formatter's upload checker (spec §10.4), for a multi-object session: two robots, one rigid
object, samples at 60 Hz for 70 s, one robot appearing late. Local only (needs the formatter checkout)."""
import subprocess
import sys

import numpy as np
import pytest

from cognitive3d_isaac.pose import parts
from cognitive3d_isaac.pose.blocks import ObjectTrack, encode_object
from conftest import FORMATTER

pytestmark = pytest.mark.formatter
START_MS = 1_794_000_000_000


def unit_quats(n, rng):
    q = rng.normal(size=(n, 4))
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def robot(oid, joints, t_us, rng):
    n = len(t_us)
    groups = {(0, "p"): rng.normal(size=(n, 3)).cumsum(0).astype(np.float32) * 0.001, (0, "r"): unit_quats(n, rng)}
    for j in range(1, joints):
        groups[(j, "p")] = np.tile(rng.normal(size=3), (n, 1)).astype(np.float32)
        groups[(j, "r")] = unit_quats(n, rng)
    track = ObjectTrack(oid, joints, t_us, groups, events=[(0, 1)])
    manifest = {"manifestId": oid, "name": oid, "mesh": f"{oid}_model", "fileType": "gltf",
                "riggingMappingType": "meshName", "joints": [{"j": j, "meshName": f"link{j}"} for j in range(joints)]}
    return manifest, encode_object(track)


def session(rng):
    t = START_MS * 1000 + np.round(np.arange(70 * 60) * 1e6 / 60).astype(np.int64)
    objects = [robot("arm", 10, t, rng), robot("cube", 1, t, rng), robot("walker", 13, t[1200:], rng)]
    header = dict(userId="isaac-test", sessionId=f"{START_MS // 1000}_isaac-test", sceneId="scene-0",
                  sceneVersion=1, sessionStartMs=START_MS, sdkVersion="cognitive3d-isaac-test")
    return parts.build(header, [m for m, _ in objects], [b for _, bs in objects for b in bs])


def test_upload_checker_passes_our_parts(formatter, tmp_path):
    bodies = session(np.random.default_rng(0))
    for k, body in enumerate(bodies, start=1):
        (tmp_path / f"{k}.bin").write_bytes(body)
    r = subprocess.run([sys.executable, "-m", "c3d_stream_formatter.pose.uploads", str(tmp_path)],
                       capture_output=True, text=True, env={"PYTHONPATH": str(FORMATTER)})
    assert r.returncode == 0, r.stdout + r.stderr
