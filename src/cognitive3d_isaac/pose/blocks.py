"""One object's samples -> pose blocks (Cognitive3D's pose stream spec, §2-3). Written from the spec.

    track = ObjectTrack(object_id, joint_count, t_us, groups, events, reset_at)
    blocks = encode_object(track)            # [Block] in seq order, split pieces included

`groups` maps (joint index, "p" | "r" | "s") to an (N, channels) array of float32 values (positions in metres,
rotations as x, y, z, w). Every sample carries every group (rule 3). `events` are (sample index, 0 | 1) for the object's
enabled state, which starts at 1; `reset_at` are the sample indices where a manifest is sent (0 is always one).
"""
import struct
from dataclasses import dataclass, field

import numpy as np
import zstandard

from . import spec


@dataclass
class ObjectTrack:
    object_id: str
    joint_count: int
    t_us: np.ndarray  # int64 epoch microseconds, sorted
    groups: dict  # (j, g) -> float32 (N, channels)
    events: list = field(default_factory=list)  # [(sample index, 0 | 1)]
    reset_at: tuple = (0,)  # sample indices where a manifest is sent
    steps: dict = field(default_factory=lambda: dict(spec.DEFAULT_STEPS))
    interval_us: int = spec.DEFAULT_INTERVAL_US
    repairs: int = 0  # set by encode_object: zero rotations replaced (rule 5), for c3d.stream.pose.repairedRotations


@dataclass
class Block:
    object_id: str
    seq: int
    start_us: int  # first sample
    end_us: int  # last sample, inclusive
    n: int
    keyframe: bool
    reset_before: bool  # a manifest was sent right before this block (its seq is that send's firstSeq)
    blob: bytes  # prefix + compressed body


class EncodeError(ValueError):
    pass


@dataclass
class _State:
    """Everything a block depends on from the blocks before it (rule 9: changed only once a block is complete)."""
    last: dict = field(default_factory=dict)  # (j, g) -> int64 vector last written (rule 6)
    last_rot: dict = field(default_factory=dict)  # j -> int64 quaternion of the joint's previous sample (rule 5)
    period: int | None = None  # keyframe period of the previous block (rule 11)
    enabled: int = 1  # value in effect (rule 8)
    repairs: int = 0  # zero rotations replaced (rule 5)

    def copy(self):
        return _State(dict(self.last), dict(self.last_rot), self.period, self.enabled, self.repairs)


def _quantize(values, step_field):
    """Rule 4: q = floor(x / step + 0.5) with x the float32 input widened to double and step = step_field x 1e-9."""
    step = step_field * 1e-9
    q = np.floor(np.asarray(values, dtype=np.float32).astype(np.float64) / step + 0.5)
    if not np.all(np.isfinite(q)) or q.min(initial=0) < spec.INT32_MIN or q.max(initial=0) > spec.INT32_MAX:
        raise EncodeError("a value does not fit int32 at this step")
    return q.astype(np.int64)


def _rotations(q, state, j, rot_step):
    """Rule 5 on one rotation group's quantized samples (N, 4): repair zero rotations, then choose signs."""
    q = q.copy()
    prev = state.last_rot.get(j)
    identity = np.array([0, 0, 0, round(1 / (rot_step * 1e-9))], dtype=np.int64)
    repaired = 0
    for i in range(len(q)):
        if not q[i].any():
            q[i] = prev if prev is not None else identity
            repaired += 1
        prev = q[i]
    # sample 0: w > 0; quantized w == 0: the first non-zero of x, y, z positive; all zero keeps the captured sign
    w = q[0, 3]
    if w < 0 or (w == 0 and next((v for v in q[0, :3] if v != 0), 0) < 0):
        q[0] = -q[0]
    rows = q.tolist()
    for i in range(1, len(rows)):  # later samples: negate when the integer dot with the previous chosen one is < 0
        a, b = rows[i - 1], rows[i]
        if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0:
            rows[i] = [-v for v in b]
    return np.array(rows, dtype=np.int64), repaired


def _body(t, n_joints, steps, written, events):
    """§2 body: header, times, masks, each written group channel by channel (first absolute, then deltas), events."""
    times = np.diff(t, prepend=t[0])
    if times.min() < 0 or times.max() > spec.INT32_MAX:
        raise EncodeError("sample times must not decrease, and a gap must fit int32 microseconds")
    masks = np.zeros(n_joints, dtype=np.uint8)
    out = [struct.pack("<iiqiii", len(t), n_joints, int(t[0]), steps["pos"], steps["rot"], steps["scale"]),
           times.astype("<i4").tobytes()]
    chans = []
    for (j, g), ints in sorted(written.items(), key=lambda kv: (kv[0][0], spec.GROUP_ORDER.index(kv[0][1]))):
        masks[j] |= spec.GROUP_BIT[g]
        d = np.diff(ints, axis=0, prepend=ints[:1] * 0)  # first value absolute, then N-1 deltas
        if d.min(initial=0) < spec.INT32_MIN or d.max(initial=0) > spec.INT32_MAX:
            raise EncodeError(f"joint {j} {g}: a delta does not fit int32")
        chans.append(d.T.astype("<i4").tobytes())  # channel-major
    out.insert(2, masks.tobytes())
    out += chans
    out.append(struct.pack("<i", len(events)) + b"".join(struct.pack("<ii", i, v) for i, v in events))
    return b"".join(out)


def _compress(body, keyframe):
    c = zstandard.ZstdCompressor(level=spec.ZSTD_LEVEL, write_checksum=True, write_content_size=True)
    flags = spec.FLAG_KEYFRAME if keyframe else 0
    return bytes([spec.MAGIC, spec.VERSION, spec.CODEC_ZSTD, flags]) + c.compress(body)


def _encode_block(track, ints, lo, hi, state, after_send, seq):
    """Encode samples [lo, hi) from `state`. Returns (Block, the state after it); `state` itself is not changed."""
    st = state.copy()
    t = track.t_us[lo:hi]
    period = int(t[0]) // spec.KEYFRAME_PERIOD_US
    keyframe = after_send or st.period is None or period > st.period
    if after_send:
        st.last.clear()  # rule 6: reset on every manifest send
    chosen = {}
    for (j, g), q in ints.items():
        q = q[lo:hi]
        if g == "r":
            q, rep = _rotations(q, st, j, track.steps["rot"])
            st.repairs += rep
            st.last_rot[j] = q[-1]
        chosen[(j, g)] = q
    if keyframe:
        written = chosen  # rule 11: every group, the table replaced rather than consulted
    else:
        written = {k: q for k, q in chosen.items() if k not in st.last or (q != st.last[k]).any()}
    by_index = dict(track.events)
    events = []
    for i in range(lo, hi):  # rule 8: on change; re-stated after a manifest send and at a keyframe's sample 0
        v = by_index.get(i)
        changed = v is not None and v != st.enabled
        if changed:
            st.enabled = v
        if changed or (i == lo and (after_send or keyframe)):
            events.append((i - lo, st.enabled))
    body = _body(t, track.joint_count, track.steps, written, events)
    if keyframe:
        st.last = {k: q[-1] for k, q in written.items()}
    else:
        st.last.update({k: q[-1] for k, q in written.items()})
    st.period = period
    blob = _compress(body, keyframe)
    return Block(track.object_id, seq, int(t[0]), int(t[-1]), hi - lo, keyframe, after_send, blob), st


def _windows(t, interval_us, nmax, resets):
    """Rule 1: a sample joins the open block while it is less than the interval after the block's first sample and the
    block holds fewer than N_max; a manifest send also closes it. -> [(lo, hi, after_send)]"""
    out, lo = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or i in resets or t[i] - t[lo] >= interval_us or i - lo >= nmax:
            out.append((lo, i, lo in resets))
            lo = i
    return out


def encode_object(track):
    """Every block of one object, in order (rule 9 undo and the midpoint split of rule 1 included)."""
    t = np.asarray(track.t_us, dtype=np.int64)
    if len(t) == 0:
        return []
    if np.any(np.diff(t) < 0):
        raise EncodeError("samples must be sorted by time")
    track.t_us = t
    channels = sum(spec.GROUP_CHANNELS[g] for _, g in track.groups)
    nmax = spec.n_max(track.joint_count, channels)
    step_of = {"p": track.steps["pos"], "r": track.steps["rot"], "s": track.steps["scale"]}
    ints = {k: _quantize(v, step_of[k[1]]) for k, v in track.groups.items()}
    for (j, g), q in ints.items():
        if not 0 <= j < track.joint_count or q.shape != (len(t), spec.GROUP_CHANNELS[g]):
            raise EncodeError(f"group {j},{g}: shape {q.shape} for {len(t)} samples")
    resets = set(track.reset_at) | {0}
    blocks, state = [], _State()

    def emit(lo, hi, after_send):
        nonlocal state
        block, after = _encode_block(track, ints, lo, hi, state, after_send, len(blocks))
        if len(block.blob) > spec.STORED_BLOCK_LIMIT and hi - lo > 1:
            mid = lo + (hi - lo) // 2  # rule 1: split at the midpoint; rule 9: nothing of the attempt is kept
            emit(lo, mid, after_send)
            emit(mid, hi, False)
            return
        if len(block.blob) > spec.STORED_BLOCK_LIMIT:
            raise EncodeError(f"one sample of {track.object_id} compresses past the stored block limit")
        blocks.append(block)
        state = after

    for lo, hi, after_send in _windows(t, track.interval_us, nmax, resets):
        emit(lo, hi, after_send)
    track.repairs = state.repairs
    return blocks
