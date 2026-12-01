"""The pose encoder's rules (Cognitive3D's pose stream spec), checked without the formatter so CI runs them.
A small reader here undoes §2's layout; the formatter's own decoder checks the same blocks locally
(test_pose_conformance.py)."""
import struct

import numpy as np
import pytest
import zstandard

from cognitive3d_isaac.pose import parts, spec
from cognitive3d_isaac.pose.blocks import EncodeError, ObjectTrack, encode_object

STEP = 100_000 * 1e-9


def read(blob):
    """Our blob -> (keyframe, n, j, start_us, times, masks, {(j, g): int64 (n, channels)}, events)."""
    assert blob[:3] == bytes([spec.MAGIC, spec.VERSION, spec.CODEC_ZSTD])
    body = zstandard.ZstdDecompressor().decompress(blob[4:])
    n, j, start, *_ = struct.unpack_from("<iiqiii", body)
    off = spec.HEADER_BYTES
    times = np.frombuffer(body, "<i4", n, off); off += 4 * n
    masks = np.frombuffer(body, "u1", j, off); off += j
    groups = {}
    for jj in range(j):
        for g in spec.GROUP_ORDER:
            if masks[jj] & spec.GROUP_BIT[g]:
                c = spec.GROUP_CHANNELS[g]
                d = np.frombuffer(body, "<i4", n * c, off).reshape(c, n).T.astype(np.int64); off += 4 * n * c
                groups[(jj, g)] = np.cumsum(d, axis=0)
    (ne,) = struct.unpack_from("<i", body, off); off += 4
    events = [struct.unpack_from("<ii", body, off + 8 * k) for k in range(ne)]
    assert off + 8 * ne == len(body)
    return bool(blob[3] & 1), n, j, start, times, masks, groups, events


def track(n=300, hz=60, joints=2, t0_us=1_794_000_000_000_000, **kw):
    t = t0_us + np.round(np.arange(n) * 1e6 / hz).astype(np.int64)
    rng = np.random.default_rng(1)
    q = rng.normal(size=(n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    groups = {(0, "p"): rng.normal(size=(n, 3)).astype(np.float32), (0, "r"): q.astype(np.float32)}
    for j in range(1, joints):
        groups[(j, "r")] = q[::-1].copy().astype(np.float32)
    return ObjectTrack("obj", joints, t, groups, events=[(0, 1)], **kw)


def test_n_max_matches_the_spec_examples():
    assert spec.n_max(240, 240 * 10) == 218  # §3 rule 1: 240 joints with p, r, s
    assert spec.n_max(11, 7 + 10 * 10) == 4766  # generated/n_max_small: the root p, r; 10 joints p, r, s


def test_blocks_cover_the_samples_in_5_s_windows_with_exact_times():
    tr = track(n=60 * 12)
    blocks = encode_object(tr)
    assert [b.n for b in blocks] == [300, 300, 120]
    t = np.concatenate([read(b.blob)[3] + np.cumsum(read(b.blob)[4]) for b in blocks])
    assert t.tolist() == tr.t_us.tolist()
    assert [b.seq for b in blocks] == [0, 1, 2] and [b.reset_before for b in blocks] == [True, False, False]


def test_values_within_half_a_step_even_1_km_out():
    tr = track(n=120)
    tr.groups[(0, "p")] = (np.float32(1000.0) + np.random.default_rng(2).random((120, 3), dtype=np.float32))
    [b] = encode_object(tr)
    p = read(b.blob)[6][(0, "p")] * STEP
    assert np.abs(p - tr.groups[(0, "p")].astype(np.float64)).max() <= STEP / 2 + 1e-12


def test_quaternion_signs_start_with_w_positive_and_never_flip():
    tr = track(n=50)
    q = tr.groups[(0, "r")]
    q[0] = -np.abs(q[0])  # w < 0 at sample 0
    q[1::2] *= -1  # every other sample captured with the other sign
    [b] = encode_object(tr)
    r = read(b.blob)[6][(0, "r")]
    assert r[0, 3] > 0
    assert (np.einsum("ij,ij->i", r[1:], r[:-1]) >= 0).all()


def test_a_zero_rotation_is_repaired_and_counted():
    tr = track(n=20)
    tr.groups[(0, "r")][5] = 0
    [b] = encode_object(tr)
    r = read(b.blob)[6][(0, "r")]
    assert r[5].tolist() == r[4].tolist() and tr.repairs == 1


def test_keyframes_every_30_s_period_write_every_group_and_restate_enabled():
    tr = track(n=60 * 70, t0_us=29_000_000)  # 29 s to 99 s: periods 0, 1, 2 and 3
    tr.groups[(1, "r")][:] = tr.groups[(1, "r")][0]  # joint 1 never moves
    blocks = encode_object(tr)
    seen = []
    for b in blocks:
        kf, n, j, start, times, masks, groups, events = read(b.blob)
        seen.append(start // spec.KEYFRAME_PERIOD_US)
        first_in_period = seen.count(seen[-1]) == 1
        assert kf == first_in_period
        if kf:
            assert set(groups) == set(tr.groups) and events[:1] == [(0, 1)]
        else:
            assert (1, "r") not in groups  # unchanged: carried over, not written
    assert sum(b.keyframe for b in blocks) == 4


def test_manifest_sends_close_the_block_reset_and_keyframe():
    tr = track(n=200, reset_at=(0, 90))
    blocks = encode_object(tr)
    assert [(b.n, b.reset_before, b.keyframe) for b in blocks] == [(90, True, True), (110, True, True)]


def test_n_max_closes_blocks_and_oversized_blocks_split_at_the_midpoint():
    n, joints = 3800, 40  # the spec's generated/split recipe: incompressible positions, every joint p only
    rng = np.random.default_rng(3)
    t = 29_100_000 + np.arange(n, dtype=np.int64) * 1000
    groups = {(j, "p"): (rng.random((n, 3)) * 200 - 100).astype(np.float32) for j in range(joints)}
    blocks = encode_object(ObjectTrack("split", joints, t, groups, events=[(0, 1)], interval_us=10_000_000))
    assert [b.n for b in blocks] == [1900, 1900]
    assert all(len(b.blob) <= spec.STORED_BLOCK_LIMIT for b in blocks)
    assert [b.keyframe for b in blocks] == [True, True]  # the second half starts after the 30 s mark


def test_unsorted_times_or_out_of_range_values_are_refused():
    tr = track(n=10)
    tr.t_us = tr.t_us[::-1].copy()
    with pytest.raises(EncodeError):
        encode_object(tr)
    tr = track(n=10)
    tr.groups[(0, "p")][3] = 1e6  # 1,000 km at 0.1 mm steps does not fit int32
    with pytest.raises(EncodeError):
        encode_object(tr)


def test_parts_manifests_alone_then_blocks_by_time_and_size():
    objs = {"a": track(n=60 * 40), "b": track(n=60 * 40, joints=3)}
    blocks = []
    for oid, tr in objs.items():
        tr.object_id = oid
        blocks += encode_object(tr)
    manifests = [{"manifestId": oid, "name": oid, "mesh": oid, "fileType": "gltf", "riggingMappingType": "meshName",
                  "joints": [{"j": j, "meshName": f"n{j}"} for j in range(tr.joint_count)]} for oid, tr in objs.items()]
    header = dict(userId="u", sessionId="1_u", sceneId="s", sceneVersion=1, sessionStartMs=1, sdkVersion="t")
    bodies = parts.build(header, manifests, blocks)
    msgs = [parts.schema().PosePayload.from_bytes_packed(b) for b in bodies]
    assert [m.part for m in msgs] == list(range(1, len(msgs) + 1))
    assert len(msgs[0].manifests) == 2 and len(msgs[0].blocks) == 0 and msgs[0].startUs == msgs[0].endUs == 0
    seqs = {}
    for m in msgs[1:]:
        assert len(m.manifests) == 0 and sum(len(b.data) for b in m.blocks) <= spec.PART_BYTE_CAP
        assert m.startUs == min(b.startUs for b in m.blocks)
        for oid in {b.manifestId for b in m.blocks}:
            mine = [b for b in blocks if b.object_id == oid and b.seq in {x.seq for x in m.blocks if x.manifestId == oid}]
            assert max(b.end_us for b in mine) - min(b.start_us for b in mine) <= 15_000_000
        for b in m.blocks:
            seqs.setdefault(b.manifestId, []).append(b.seq)
    assert all(sorted(s) == list(range(len(s))) for s in seqs.values())
