"""Pose blocks -> samples (Cognitive3D's pose stream spec, §4), the inverse of blocks.py: what the importer reads
from C3D's pose blocks stream (pose/stream.py). Written from the spec.

    d = Decoder(joint_count)
    for blob in an object's blocks, in seq order:
        t_us, values, events = d.decode(blob)     # values: {(j, "p" | "r" | "s"): float64 (N, channels)}

`objects(session)` does a whole session as C3D's read-stream client rules say (read-stream.md §5), for the streams this
plugin sends: per object, the scene version its manifest names, blocks in seq order, a new decoder at every start and a
keyframe restarting after a gap. Every check below rejects the block (BlockError, with the reference decoder's code).
"""
import struct
from dataclasses import dataclass, field

import numpy as np
import zstandard

from . import spec

BODY_CAP = 8 * 1024 * 1024  # §4: decoders accept bodies up to 8 MiB
CODEC_NONE = 0


class BlockError(ValueError):
    def __init__(self, code, msg=""):
        super().__init__(f"{code}: {msg}" if msg else code)
        self.code = code


@dataclass
class Block:
    keyframe: bool
    start_us: int
    t_us: np.ndarray  # int64 (N,)
    steps: dict  # {"p", "r", "s"}: step fields
    ints: dict  # (j, g) -> int64 (N, channels): the groups written (parse), every group (Decoder.block)
    events: list  # [(sample index, 0 | 1)]
    joint_count: int
    floats: dict = field(default_factory=dict)  # (j, g) -> float64 (N, channels) (Decoder.block)


def _body(blob, allow_none):
    if len(blob) < 4:
        raise BlockError("truncated_prefix")
    magic, version, codec, flags = blob[0], blob[1], blob[2], blob[3]
    if magic != spec.MAGIC:
        raise BlockError("bad_magic")
    if version != spec.VERSION:
        raise BlockError("unknown_version", str(version))
    if codec not in (0, 1, 2, 3):
        raise BlockError("unknown_codec", str(codec))
    if codec == CODEC_NONE and not allow_none:
        raise BlockError("codec_not_allowed")
    if codec in (2, 3):  # lz4, gzip: valid in the format, never written by this plugin
        raise BlockError("unknown_codec", f"codec {codec} isn't read here (this plugin writes zstd)")
    if flags & ~spec.FLAG_KEYFRAME:
        raise BlockError("unknown_flags")
    payload = bytes(blob[4:])
    if codec == CODEC_NONE:
        if len(payload) > BODY_CAP:
            raise BlockError("declared_size_over_cap")
        return payload, bool(flags & spec.FLAG_KEYFRAME)
    try:
        params = zstandard.get_frame_parameters(payload)
    except zstandard.ZstdError as e:
        raise BlockError("bad_frame", str(e)) from None
    if not params.has_checksum:
        raise BlockError("missing_checksum")
    if params.content_size == zstandard.CONTENTSIZE_UNKNOWN:
        raise BlockError("missing_content_size")
    if params.content_size > BODY_CAP:
        raise BlockError("declared_size_over_cap")
    try:
        body = zstandard.ZstdDecompressor().decompress(payload, allow_extra_data=False)
    except zstandard.ZstdError as e:
        text = str(e).lower()
        code = "trailing_payload" if "unused data" in text or "extra" in text or "trailing" in text else \
            "truncated_payload" if "truncat" in text or "incomplete" in text else "corrupt_payload"
        raise BlockError(code, str(e)) from None
    return body, bool(flags & spec.FLAG_KEYFRAME)


def parse(blob, joint_count=None, allow_none=False):
    """One stored block -> Block (integers as written: each written group's absolute values). Raises BlockError."""
    body, keyframe = _body(blob, allow_none)
    if len(body) < spec.HEADER_BYTES:
        raise BlockError("truncated_body")
    n, j, start, ps, rs, ss = struct.unpack_from("<iiqiii", body)
    if n < 1:
        raise BlockError("bad_sample_count")
    if j < 1:
        raise BlockError("bad_joint_count")
    if joint_count is not None and j != joint_count:
        raise BlockError("joint_count_mismatch", f"{j} joints in the block, {joint_count} in the manifest")
    if ps <= 0 or rs <= 0 or ss <= 0 or rs > 100_000_000:
        raise BlockError("bad_step")
    p = spec.HEADER_BYTES

    def take(count, dtype):
        nonlocal p
        size = count * np.dtype(dtype).itemsize
        if p + size > len(body):
            raise BlockError("truncated_body")
        out = np.frombuffer(body, dtype=dtype, count=count, offset=p)
        p += size
        return out

    times = take(n, "<i4").astype(np.int64)
    if times[0] != 0:
        raise BlockError("bad_first_time")
    if (times[1:] < 0).any():
        raise BlockError("negative_time_delta")
    if int(start) + int(times.sum()) > 2 ** 63 - 1:
        raise BlockError("time_overflow")
    t = start + np.cumsum(times)
    masks = take(j, "u1")
    ints = {}
    for jj in range(j):
        for g in spec.GROUP_ORDER:
            if masks[jj] & spec.GROUP_BIT[g]:
                c = spec.GROUP_CHANNELS[g]
                d = take(c * n, "<i4").astype(np.int64).reshape(c, n)
                vals = np.cumsum(d, axis=1).T  # (N, C): first absolute, then deltas
                if g == "r" and not vals.any(axis=1).all():
                    raise BlockError("zero_quaternion", f"joint {jj}")
                ints[(jj, g)] = vals
    count = take(1, "<i4")[0]
    if count < 0:
        raise BlockError("bad_event_count")
    ev = take(2 * count, "<i4").reshape(count, 2) if count else np.zeros((0, 2), dtype=np.int32)
    if ((ev[:, 0] < 0) | (ev[:, 0] >= n)).any():
        raise BlockError("bad_event_index")
    if (np.diff(ev[:, 0]) <= 0).any():
        raise BlockError("events_out_of_order")
    if not np.isin(ev[:, 1], (0, 1)).all():
        raise BlockError("bad_enabled_value")
    if p != len(body):
        raise BlockError("trailing_body")
    events = [(int(i), int(v)) for i, v in ev]
    if keyframe and (not events or events[0][0] != 0):
        raise BlockError("keyframe_without_enabled")
    return Block(keyframe, int(start), t, {"p": ps, "r": rs, "s": ss}, ints, events, j)


def floats(ints, step, rotation):
    """§4.1: int64 x step / 1e9, widened before multiplying; a rotation divided by its length."""
    v = (np.asarray(ints, dtype=np.int64) * int(step)) / 1e9
    if rotation:
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return v


@dataclass
class Decoder:
    """One object's decoder state (§4.1): restart it at a manifest send, a reset, or a keyframe after a gap."""
    joint_count: int | None = None
    allow_none: bool = False
    last: dict = field(default_factory=dict)  # (j, g) -> int64 vector last written
    enabled: int = 1

    def block(self, blob):
        """-> the Block with every group the object has, carried ones included (`ints`), and `floats`. Raises
        BlockError; the state is then unchanged."""
        b = parse(blob, self.joint_count, self.allow_none)
        if b.keyframe:
            missing = [k for k in self.last if k not in b.ints]
            if missing:
                raise BlockError("keyframe_missing_group", f"joint {missing[0][0]} {missing[0][1]}")
        n = len(b.t_us)
        carried = {} if b.keyframe else self.last
        written = b.ints
        b.ints, b.floats = {}, {}
        for key in sorted(set(written) | set(carried), key=lambda k: (k[0], spec.GROUP_ORDER.index(k[1]))):
            g = key[1]
            if key in written:
                b.ints[key] = written[key]
            else:
                b.ints[key] = np.tile(carried[key], (n, 1))
            b.floats[key] = floats(b.ints[key], b.steps[g], g == "r")
        self.last = {**carried, **{k: v[-1] for k, v in written.items()}}
        for _, v in b.events:
            self.enabled = v
        return b

    def decode(self, blob):
        """-> (t_us (N,), {(j, g): float64 (N, C)}, events). Raises BlockError; the state is then unchanged."""
        b = self.block(blob)
        return b.t_us, b.floats, b.events


class StreamDecodeError(ValueError):
    pass


def objects(session, joint_counts=None, version_id=None):
    """A pose blocks stream's session (stream.Session) -> {manifest id: (t_us (N,), {(j, g): (N, C)})}.

    Per object: only one scene version's blocks (a session id sent again into another version keeps the blocks of
    each), `version_id` when given, else the one its manifest entry names; blocks in seq order, a new decoder at the first block and at every reset, and after a
    missing block the next keyframe restarts it (the samples between are missing). Two blocks with one seq mean C3D
    holds two different sends of the session: refused, since which one is meant can't be told."""
    out = {}
    by_object = {}
    for b in session.blocks:
        want = version_id if version_id is not None else (session.manifest.get(b.object) or {}).get("versionId")
        if want is None or int(want) == b.version_id:
            by_object.setdefault(b.object, []).append(b)
    for mid, blocks in by_object.items():
        blocks.sort(key=lambda b: b.seq)
        seqs = [b.seq for b in blocks]
        if len(set(seqs)) != len(seqs):
            raise StreamDecodeError(f"{mid}: C3D holds two different sends of this session (a seq repeats)")
        jc = (joint_counts or {}).get(mid)
        d, prev, hidden = None, None, False
        ts, vals = [], {}
        for b in blocks:
            keyframe = bool(b.data[3] & spec.FLAG_KEYFRAME) if len(b.data) > 3 else False
            follows = prev is not None and b.seq == prev + 1
            if d is None or b.reset or (keyframe and (hidden or not follows)):
                if not keyframe and not b.reset and b.seq != 0:
                    hidden = True  # a start that isn't a keyframe or a send's first block: blocks before it are lost
                    prev = b.seq
                    continue
                d, hidden = Decoder(jc), False
            elif hidden or not follows:
                hidden = True
                prev = b.seq
                continue
            try:
                t, v, _ = d.decode(b.data)
            except BlockError as e:
                raise StreamDecodeError(f"{mid}: block {b.seq}: {e}") from None
            if len(t) != b.samples or int(t[0]) != b.start_us:
                raise StreamDecodeError(f"{mid}: block {b.seq} holds {len(t)} samples from {int(t[0])} µs, its "
                                        f"record says {b.samples} from {b.start_us}")
            ts.append(t)
            for k, a in v.items():
                vals.setdefault(k, []).append((len(ts) - 1, a))
            prev = b.seq
        if not ts:
            continue
        t_all = np.concatenate(ts)
        groups = {}
        for k, parts in vals.items():
            if len(parts) != len(ts):
                raise StreamDecodeError(f"{mid}: joint {k[0]} {k[1]} is missing from some blocks")
            groups[k] = np.concatenate([a for _, a in parts])
        out[mid] = (t_all, groups)
    return out
