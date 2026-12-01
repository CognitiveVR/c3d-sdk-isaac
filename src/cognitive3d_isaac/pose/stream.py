"""C3D's pose blocks read stream (Cognitive3D's read stream spec, version 1): what
`POST /v0/projects/<project>/multiplayerPoseBlocks` answers, the stored blocks as they are, framed per session.

    stream : "C3PS" · u8 version 1 · 3 bytes 0, then records of u8 type · u32 length · payload (little-endian)
    1 SESSION      json: sessionId, timestamp, manifest, sends
    2 OBJECT       u32 object · i64 versionId · manifestId
    3 BLOCK        u32 object · i32 send · i64 block_start · i32 seq · i32 sample_count · u8 reset · the stored block
    4 SESSION_END  u32 blocks · i64 samples (counts of the BLOCK records before it)
    5 STREAM_END   u32 sessions

Only the framing is read here, not the blocks (pose/blocks.py writes them). A body without STREAM_END, or whose counts
disagree with its records, is incomplete: C3D can't change the status once the stream has begun, so it just ends.
"""
import json
import struct
from dataclasses import dataclass, field

MAGIC = b"C3PS"
VERSION = 1
SESSION, OBJECT, BLOCK, SESSION_END, STREAM_END = 1, 2, 3, 4, 5
BLOCK_HEAD = struct.Struct("<IiqiiB")  # 25 bytes
OBJECT_HEAD = struct.Struct("<Iq")
MAX_BLOCK = 25 + 983_616  # read-stream.md §3: the gateway's per-block limit
MAX_SESSION_JSON = 64 * 1024 * 1024


class StreamError(ValueError):
    pass


@dataclass
class Block:
    object: str  # manifest id
    version_id: int
    send: int
    start_us: int
    seq: int
    samples: int
    reset: bool
    data: bytes  # the stored block: 4-byte prefix + compressed body (pose/spec.py)


@dataclass
class Session:
    id: str
    manifest: dict
    sends: list
    blocks: list = field(default_factory=list)

    def counts(self):
        """{manifest id: pose samples C3D holds}: the BLOCK records' sample counts, summed per object."""
        out = {}
        for b in self.blocks:
            out[b.object] = out.get(b.object, 0) + b.samples
        return out


def read(raw):
    """The whole response body -> [Session]. Raises StreamError when it is malformed or incomplete."""
    raw = memoryview(raw)
    if len(raw) < 8 or bytes(raw[:4]) != MAGIC:
        raise StreamError("not a pose blocks stream (no C3PS header)")
    if raw[4] != VERSION:
        raise StreamError(f"pose blocks stream version {raw[4]}; this reads version {VERSION}")
    sessions, cur, objects, p = [], None, {}, 8
    while True:
        if p + 5 > len(raw):
            raise StreamError("the pose blocks stream ends early (no STREAM_END)")
        kind, n = raw[p], struct.unpack_from("<I", raw, p + 1)[0]
        p += 5
        if (kind == BLOCK and not 25 <= n <= MAX_BLOCK) or (kind == SESSION and n > MAX_SESSION_JSON) \
                or (kind == OBJECT and n < 12) or (kind == SESSION_END and n != 12) or (kind == STREAM_END and n != 4):
            raise StreamError(f"record type {kind}: length {n} is out of bounds")
        if p + n > len(raw):
            raise StreamError("the pose blocks stream ends early (a record is cut off)")
        payload, p = raw[p:p + n], p + n
        if kind == SESSION:
            doc = json.loads(bytes(payload))
            cur, objects = Session(doc["sessionId"], doc.get("manifest") or {}, doc.get("sends") or []), {}
            sessions.append(cur)
        elif kind == OBJECT:
            num, version_id = OBJECT_HEAD.unpack_from(payload)
            objects[num] = (bytes(payload[12:]).decode(), version_id)
        elif kind == BLOCK:
            if cur is None:
                raise StreamError("a BLOCK record before any SESSION")
            num, send, start, seq, samples, reset = BLOCK_HEAD.unpack_from(payload)
            if num not in objects:
                raise StreamError(f"a BLOCK record for object {num} before its OBJECT record")
            mid, version_id = objects[num]
            cur.blocks.append(Block(mid, version_id, send, start, seq, samples, bool(reset), bytes(payload[25:])))
        elif kind == SESSION_END:
            blocks, samples = struct.unpack_from("<Iq", payload)
            if cur is None or blocks != len(cur.blocks) or samples != sum(b.samples for b in cur.blocks):
                raise StreamError("a session's SESSION_END counts disagree with its records (incomplete)")
            cur = None
        elif kind == STREAM_END:
            if cur is not None or struct.unpack_from("<I", payload)[0] != len(sessions):
                raise StreamError("STREAM_END disagrees with the sessions read (incomplete)")
            return sessions
        # any other type: skipped (read-stream.md §6)


def counts(raw, session_id):
    """{manifest id: pose samples C3D holds} for one session of a response. Raises StreamError as read() does."""
    return next((s.counts() for s in read(raw) if s.id == session_id), {})
