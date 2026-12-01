"""pose/stream.py: C3D's pose blocks read stream, as Cognitive3D's pose stream spec frames it."""
import json
import struct

import pytest

from cognitive3d_isaac.pose.stream import StreamError, counts, read


def record(kind, payload):
    return struct.pack("<BI", kind, len(payload)) + payload


def stream(blocks, sid="1794000000_isaac-ab-0", extra=b"", end=True, n_sessions=1, totals=None):
    """blocks: [(object, version id, manifest id, start, seq, samples)]."""
    out = b"C3PS\x01\x00\x00\x00" + record(1, json.dumps({"sessionId": sid, "manifest": {}, "sends": []}).encode())
    seen = set()
    for num, vid, mid, start, seq, n in blocks:
        if num not in seen:
            seen.add(num)
            out += record(2, struct.pack("<Iq", num, vid) + mid.encode())
        out += record(3, struct.pack("<IiqiiB", num, 0, start, seq, n, 0) + b"\x01\x02\x03\x04body")
    out += extra
    out += record(4, struct.pack("<Iq", *(totals or (len(blocks), sum(b[5] for b in blocks)))))
    return out + (record(5, struct.pack("<I", n_sessions)) if end else b"")


BLOCKS = [(0, 7, "go2", 10, 0, 50), (1, 7, "box", 10, 0, 50), (0, 7, "go2", 20, 1, 30)]


def test_samples_are_summed_per_object():
    [s] = read(stream(BLOCKS))
    assert s.id == "1794000000_isaac-ab-0" and s.counts() == {"go2": 80, "box": 50}
    assert [(b.object, b.version_id, b.start_us, b.seq, b.data[4:]) for b in s.blocks][2] == ("go2", 7, 20, 1, b"body")
    assert counts(stream(BLOCKS), "1794000000_isaac-ab-0") == {"go2": 80, "box": 50}
    assert counts(stream([]), "1794000000_isaac-ab-0") == {}  # a session with no pose data
    assert counts(stream(BLOCKS), "another") == {}


def test_a_record_of_an_unknown_type_is_skipped():
    assert read(stream(BLOCKS, extra=record(9, b"later")))[0].counts() == {"go2": 80, "box": 50}


@pytest.mark.parametrize("raw", [
    stream(BLOCKS, end=False),  # no STREAM_END: it broke off
    stream(BLOCKS)[:-7],  # a record cut off
    stream(BLOCKS, totals=(3, 79)),  # SESSION_END disagrees
    stream(BLOCKS, n_sessions=2),
    b"NOPE\x01\x00\x00\x00",
    b"C3PS\x02\x00\x00\x00",  # version 2
    b"C3PS\x01\x00\x00\x00" + record(3, b"short"),  # a BLOCK under 25 bytes
])
def test_a_broken_or_incomplete_stream_is_refused(raw):
    with pytest.raises(StreamError):
        read(raw)
