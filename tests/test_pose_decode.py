"""The block decoder (pose/decode.py): every encoder output comes back within the spec's bounds (CI), and the
formatter's conformance vectors decode as expected (local, `formatter` marker): zstd and codec none, and every bad blob
of those codecs rejected with its code."""
import json

import numpy as np
import pytest

from cognitive3d_isaac.pose import decode as D, spec
from cognitive3d_isaac.pose.blocks import ObjectTrack, encode_object


def _track(seed, n=2400, joints=4, hz=60, t0=1_794_000_000_000_000):
    rng = np.random.default_rng(seed)
    t = t0 + np.round(np.arange(n) * 1e6 / hz).astype(np.int64)
    groups = {}
    for j in range(joints):
        groups[(j, "p")] = np.cumsum(rng.normal(scale=0.01, size=(n, 3)), axis=0).astype(np.float32)
        q = rng.normal(size=(n, 4))
        groups[(j, "r")] = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    groups[(2, "p")][:] = groups[(2, "p")][0]  # a joint that never moves: carried over between blocks
    return ObjectTrack("o", joints, t, groups, events=[(0, 1)])


@pytest.mark.parametrize("seed", [0, 1])
def test_every_sample_comes_back_within_the_spec_bounds(seed):
    track = _track(seed)
    blocks = encode_object(track)
    assert len(blocks) > 3 and sum(b.keyframe for b in blocks) >= 1
    d = D.Decoder(track.joint_count)
    ts, vals = [], {}
    for b in blocks:
        t, v, _ = d.decode(b.blob)
        ts.append(t)
        for k, a in v.items():
            vals.setdefault(k, []).append(a)
    assert np.array_equal(np.concatenate(ts), track.t_us)
    for (j, g), want in track.groups.items():
        got = np.concatenate(vals[(j, g)])
        if g == "p":
            assert np.abs(got - want.astype(np.float64)).max() <= 0.5 * spec.DEFAULT_STEPS["pos"] * 1e-9 + 1e-12
        else:
            u = want.astype(np.float64) / np.linalg.norm(want, axis=1, keepdims=True)  # float32 isn't unit exactly
            u *= np.sign((got * u).sum(axis=1))[:, None]
            between = 2 * np.arctan2(np.linalg.norm(got - u, axis=1), np.linalg.norm(got + u, axis=1))
            assert (2 * between).max() <= 2 * np.arctan(1e-4)  # the rotation angle, spec §5


def test_a_decoder_can_start_at_any_keyframe():
    blocks = encode_object(_track(3, n=4000, hz=60))
    full = D.Decoder(4)
    whole = [full.decode(b.blob) for b in blocks]
    k = next(i for i, b in enumerate(blocks) if b.keyframe and i > 0)
    late = D.Decoder(4)
    for i in range(k, len(blocks)):
        t, v, _ = late.decode(blocks[i].blob)
        assert np.array_equal(t, whole[i][0]) and all(np.array_equal(v[g], whole[i][1][g]) for g in v)


def test_a_rejected_block_leaves_the_decoder_as_it_was():
    blocks = encode_object(_track(4))
    d = D.Decoder(4)
    d.decode(blocks[0].blob)
    before = {k: v.copy() for k, v in d.last.items()}
    with pytest.raises(D.BlockError) as e:
        d.decode(blocks[1].blob[:-3])
    assert e.value.code in ("corrupt_payload", "truncated_payload", "bad_frame")
    assert d.last.keys() == before.keys() and all(np.array_equal(d.last[k], before[k]) for k in before)
    d.decode(blocks[1].blob)


def _vector_block_problems(where, blk, eb):
    problems = []
    if blk.keyframe != bool(bytes.fromhex(eb["prefix_hex"])[3] & 1):
        problems.append(f"{where}: keyframe flag")
    if [int(x) for x in blk.t_us] != eb["t_us"] or blk.start_us != eb["start_us"]:
        problems.append(f"{where}: times")
    if [list(e) for e in blk.events] != eb["events"]:
        problems.append(f"{where}: events")
    if [blk.steps[g] for g in "prs"] != eb["steps"]:
        problems.append(f"{where}: steps")
    if {f"{j},{g}": v.tolist() for (j, g), v in blk.ints.items()} != eb["ints"]:
        return problems + [f"{where}: ints differ"]
    for key, fl in eb["floats"].items():
        mine = blk.floats[(int(key.split(",")[0]), key.split(",")[1])]
        if mine.shape != np.shape(fl) or np.abs(mine - np.array(fl)).max() > 1e-12:
            problems.append(f"{where}: floats {key}")
    return problems


@pytest.mark.formatter
def test_the_formatters_vectors_decode_as_expected(formatter):
    from conftest import FORMATTER

    vdir = FORMATTER / "vectors" / "pose"
    problems, checked = [], 0
    for d in sorted(p for p in vdir.iterdir() if p.is_dir() and p.name not in ("bad", "generated", "codec_variants",
                                                                               "queue") and not p.name.startswith(".")):
        exp = json.loads((d / "expected.json").read_text())
        joints = json.loads((d / "input.json").read_text())["joint_count"]
        for codec in ("zstd", "none"):
            dec = D.Decoder(joints, allow_none=codec == "none")
            for k, eb in enumerate(exp["blocks"]):
                if k in exp.get("resets_at_block", []):
                    dec = D.Decoder(joints, allow_none=codec == "none")
                try:
                    blk = dec.block((d / codec / f"block_{k:03d}.bin").read_bytes())
                except D.BlockError as e:
                    problems.append(f"{d.name} {codec} block {k}: rejected ({e})")
                    break
                problems += _vector_block_problems(f"{d.name} {codec} block {k}", blk, eb)
                checked += 1
    bad = json.loads((vdir / "bad" / "expected.json").read_text())
    for name, e in bad.items():
        if name.startswith(("lz4_", "gzip_")):
            continue  # codecs this plugin never writes, so never reads
        want = e.get("error_any") or [e["error"]]
        dec = D.Decoder(e["joint_count"])
        for prior in e.get("after", []):
            dec.block((vdir / "bad" / prior).read_bytes())
        try:
            dec.block((vdir / "bad" / f"{name}.bin").read_bytes())
            problems.append(f"bad/{name}: accepted")
        except D.BlockError as err:
            if err.code not in want:
                problems.append(f"bad/{name}: {err.code} not in {want}")
        checked += 1
    assert not problems, problems[:10]
    assert checked > 60
