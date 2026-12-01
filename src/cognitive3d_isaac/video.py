"""Camera frames to H.264 chunks for C3D's camera format 2.0, as C3D's ROS 2 SDK makes them (its H.264
encoder and "Camera chunks" in its data format docs).

The encoder is NVIDIA's, the one Isaac Sim comes with (the omni.videoencoding extension), so the plugin carries no
encoder of its own and nothing else is ever installed. It runs only inside Isaac Sim and holds one encoding at a time
per process, so a file's cameras are encoded in an Isaac Sim of their own with no window (video_kit.py), as models are
converted: never in the window someone is working in.

A chunk is one closed group of pictures: an IDR, then the frames up to the next one, so it decodes on its own. The SDK
starts one every 3 s of wall time; a recording's frames are evenly spaced, so here it is every round(3 s x fps)
frames, counted. Each chunk is an encoding of its own, an MP4 that starts on an IDR, and its H.264 is taken out and
written as the SDK writes it: Annex-B, an access unit delimiter before every frame and the SPS and PPS before every IDR.
A chunk whose file passes 8 MiB (the gateway refuses an object over 10 MiB) is encoded again as two halves, down to
single frames; a single frame over 9 MiB can't go in any chunk and is left out, as the SDK leaves it out.

A camera smaller than the encoder takes is scaled up by a whole number first (video_kit.py); scale(result) says by how
much, and the chunks are that size.

    results = encode(jobs, cache, kit_python, log)     # every camera of a file, in one Isaac Sim run
    for chunk in chunks(results[episode, camera]):      # one camera in one episode
        chunk.first, chunk.units, chunk.frames, chunk.codec_params, chunk.dropped
"""
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

CHUNK_S = 3.0
DATA_CAP = 8 * 1024 * 1024  # a chunk's file over this is encoded again as two (the SDK's 8 MiB)
FRAME_CAP = 9 * 1024 * 1024  # a frame over this goes in no chunk (the SDK's 9 MiB)
BITS_PER_PIXEL = 0.1  # per frame: the bitrate is width x height x fps x this, between the two below
MIN_BITRATE = 1_000_000
MAX_BITRATE = 16_777_216  # the encoder's own default
EXTENSION = "omni.videoencoding"
NAL_IDR, NAL_SPS, NAL_PPS, NAL_AUD = 5, 7, 8, 9
START = b"\x00\x00\x00\x01"
AUD = START + bytes([NAL_AUD, 0xF0])  # primary_pic_type 7: any slice type may follow


class EncoderError(RuntimeError):
    """The encoder can't run or failed: the camera's frames can't be sent."""


def gop(fps):
    """Frames in one chunk: 3 s of them, at least 1."""
    return max(1, int(round(CHUNK_S * float(fps))))


def plan(n, fps):
    """[(first, end)] of n frames' chunks."""
    g = gop(fps)
    return [(a, min(a + g, n)) for a in range(0, n, g)]


def even(width, height):
    """4:2:0 video needs even sizes: an odd width or height loses its last column or row, as in the SDK."""
    return int(width) - int(width) % 2, int(height) - int(height) % 2


def bitrate(width, height, fps):
    return int(min(MAX_BITRATE, max(MIN_BITRATE, width * height * float(fps) * BITS_PER_PIXEL)))


def settings_text(width, height, fps):
    """What the encoder runs with, as the SDK's encoderSettings says it."""
    return f"{EXTENSION} h264 bitrate={bitrate(width, height, fps)} gop={gop(fps) / float(fps):g}s"


# -- Annex-B


def nal_units(stream):
    """[(offset, type, length)] of an Annex-B stream: each unit from its start code (3 or 4 bytes) to the next one, as
    the SDK's SplitNalUnits reads them."""
    out = []
    n, i = len(stream), 0
    while i + 2 < n:
        i = stream.find(b"\x00\x00\x01", i)
        if i < 0:
            break
        start = i - 1 if i > 0 and stream[i - 1] == 0 else i
        kind = stream[i + 3] & 0x1F if i + 3 < n else 0
        if out:
            out[-1][2] = start - out[-1][0]
        out.append([start, kind, 0])
        i += 3
    if out:
        out[-1][2] = n - out[-1][0]
    return [tuple(u) for u in out]


def is_keyframe(unit):
    return any(kind == NAL_IDR for _, kind, _ in nal_units(unit))


# -- MP4 (ISO 14496-12), as far as the encoder's files need


def _u(data, at, size):
    return int.from_bytes(data[at:at + size], "big")


def _boxes(data, start, end):
    """(type, payload start, payload end) of each box in data[start:end]."""
    i = start
    while i + 8 <= end:
        size, kind, head = _u(data, i, 4), data[i + 4:i + 8].decode("latin-1"), 8
        if size == 1:
            size, head = _u(data, i + 8, 8), 16
        elif size == 0:
            size = end - i
        if size < head or i + size > end:
            raise EncoderError(f"the encoder's MP4 is broken: its {kind} box runs past its parent")
        yield kind, i + head, i + size
        i += size


def _child(data, start, end, kind):
    for k, a, b in _boxes(data, start, end):
        if k == kind:
            return a, b
    return None


def _need(data, start, end, path):
    for kind in path.split("/"):
        found = _child(data, start, end, kind)
        if found is None:
            raise EncoderError(f"the encoder's MP4 has no {path}")
        start, end = found
    return start, end


def _table(data, box, row):
    """The rows of a full box with an entry count: [(field, ...)] of `row` 4-byte fields each."""
    if box is None:
        return None
    a, _ = box
    return [tuple(_u(data, a + 8 + (k * row + j) * 4, 4) for j in range(row)) for k in range(_u(data, a + 4, 4))]


def _video_track(data, moov):
    for kind, a, b in _boxes(data, *moov):
        if kind == "trak":
            hdlr = _need(data, a, b, "mdia/hdlr")
            if data[hdlr[0] + 8:hdlr[0] + 12] == b"vide":
                return a, b
    raise EncoderError("the encoder's MP4 has no video track")


def _avcc(data, stsd):
    """The avcC record of the first sample entry (an avc1 or avc3 box)."""
    a, b = stsd
    for kind, ea, eb in _boxes(data, a + 8, b):
        if kind in ("avc1", "avc3"):
            found = _child(data, ea + 78, eb, "avcC")  # after the visual sample entry's fixed fields
            if found:
                return bytes(data[found[0]:found[1]])
    raise EncoderError("the encoder's MP4 isn't H.264 (no avcC record)")


def parameter_sets(avcc):
    """(NAL length size, [SPS], [PPS]) of an avcC record."""
    if len(avcc) < 7 or avcc[0] != 1:
        raise EncoderError("the encoder's avcC record is broken")
    size, i, sets = (avcc[4] & 3) + 1, 6, ([], [])
    count = avcc[5] & 0x1F
    for which in (0, 1):
        for _ in range(count):
            n = _u(avcc, i, 2)
            sets[which].append(bytes(avcc[i + 2:i + 2 + n]))
            i += 2 + n
        if which == 0:
            count, i = avcc[i], i + 1
    return size, sets[0], sets[1]


def _has_idr(sample, size):
    """Whether a length-prefixed sample (NAL lengths of `size` bytes) holds an IDR slice."""
    i = 0
    while i + size < len(sample):
        n = _u(sample, i, size)
        if sample[i + size] & 0x1F == NAL_IDR:
            return True
        i += size + n
    return False


def _track_id(data, track):
    """The track's ID from its tkhd, or None when it has none."""
    tkhd = _child(data, *track, "tkhd")
    if tkhd is None:
        return None
    a, _ = tkhd
    return _u(data, a + (20 if data[a] == 1 else 12), 4)


def _top(data):
    """(type, box start, payload start, end) of each top-level box."""
    for kind, a, b in _boxes(data, 0, len(data)):
        yield kind, a - 8 if data[a - 4:a] == kind.encode("latin-1") else a - 16, a, b  # 16: a 64-bit size


def _fragments(data, moov, track):
    """A fragmented MP4's samples for the track: [(sample bytes, decode time, composition offset)] in decode order,
    from each moof's tfhd (defaults, and where offsets count from), tfdt (decode time) and truns, with the movie's
    trex for anything the fragment leaves out. Isaac Sim's encoder writes these: an empty sample table, then a moof and
    an mdat per frame, offsets counted from the moof."""
    tid = _track_id(data, track)
    defaults = {"duration": 0, "size": 0}
    for kind, a, b in _boxes(data, *_need(data, *moov, "mvex")):
        if kind == "trex" and (tid is None or _u(data, a + 4, 4) == tid):
            defaults = {"duration": _u(data, a + 12, 4), "size": _u(data, a + 16, 4)}
    out, t = [], 0
    for kind, start, a, b in _top(data):
        if kind != "moof":
            continue
        for k, fa, fb in _boxes(data, a, b):
            if k != "traf":
                continue
            tfhd = _need(data, fa, fb, "tfhd")[0]
            flags, at = _u(data, tfhd + 1, 3), tfhd + 8
            if tid is not None and _u(data, tfhd + 4, 4) != tid:
                continue
            base = start
            if flags & 0x1:  # base-data-offset-present
                base, at = _u(data, at, 8), at + 8
            if flags & 0x2:  # sample-description-index-present
                at += 4
            duration, size = defaults["duration"], defaults["size"]
            if flags & 0x8:
                duration, at = _u(data, at, 4), at + 4
            if flags & 0x10:
                size, at = _u(data, at, 4), at + 4
            tfdt = _child(data, fa, fb, "tfdt")
            if tfdt is not None:
                t = _u(data, tfdt[0] + 4, 8 if data[tfdt[0]] == 1 else 4)
            pos = base
            for rk, ra, _ in _boxes(data, fa, fb):
                if rk != "trun":
                    continue
                version, rflags, count, at = data[ra], _u(data, ra + 1, 3), _u(data, ra + 4, 4), ra + 8
                if rflags & 0x1:  # data-offset-present: signed, from the base
                    off = _u(data, at, 4)
                    pos, at = base + (off - (1 << 32) if off >= 1 << 31 else off), at + 4
                if rflags & 0x4:  # first-sample-flags-present
                    at += 4
                for _ in range(count):
                    d, s, cto = duration, size, 0
                    if rflags & 0x100:
                        d, at = _u(data, at, 4), at + 4
                    if rflags & 0x200:
                        s, at = _u(data, at, 4), at + 4
                    if rflags & 0x400:
                        at += 4
                    if rflags & 0x800:
                        cto, at = _u(data, at, 4), at + 4
                        if version == 1 and cto >= 1 << 31:
                            cto -= 1 << 32
                    if pos + s > len(data):
                        raise EncoderError("the encoder's MP4 is broken: a fragment's frame runs past the file")
                    out.append((bytes(data[pos:pos + s]), t, cto))
                    pos, t = pos + s, t + d
    return out


def samples(data):
    """An MP4's H.264 samples -> (avcC, [(sample bytes, keyframe, presentation time)]) in decode order: from the
    movie's sample tables, or, when those are empty and the movie is fragmented (as Isaac Sim's encoder writes it),
    from its fragments. A fragmented file's key frames are the samples that hold an IDR: Isaac Sim's encoder flags
    every frame as a sync sample."""
    moov = _need(data, 0, len(data), "moov")
    track = _video_track(data, moov)
    stbl = _need(data, *track, "mdia/minf/stbl")
    box = lambda kind: _child(data, *stbl, kind)  # noqa: E731
    avcc = _avcc(data, _need(data, *stbl, "stsd"))
    a = box("stsz")[0]
    fixed, n = _u(data, a + 4, 4), _u(data, a + 8, 4)
    if n == 0 and _child(data, *moov, "mvex") is not None:
        size = parameter_sets(avcc)[0]
        return avcc, [(s, _has_idr(s, size), dts + cto) for s, dts, cto in _fragments(data, moov, track)]
    sizes = [fixed] * n if fixed else [_u(data, a + 12 + 4 * k, 4) for k in range(n)]
    if box("co64"):
        a = box("co64")[0]
        offsets = [_u(data, a + 8 + 8 * k, 8) for k in range(_u(data, a + 4, 4))]
    else:
        offsets = [o for (o,) in _table(data, box("stco"), 1)]
    runs = _table(data, box("stsc"), 3)
    at = []
    for c, off in enumerate(offsets, start=1):
        per = next(spc for first, spc, _ in reversed(runs) if first <= c)
        for _ in range(per):
            if len(at) < n:
                at.append(off)
                off += sizes[len(at) - 1]
    if len(at) != n:
        raise EncoderError(f"the encoder's MP4 places {len(at)} of its {n} frames")
    dts, t = [], 0
    for count, delta in _table(data, box("stts"), 2):
        for _ in range(count):
            dts.append(t)
            t += delta
    offs = []
    for count, off in _table(data, box("ctts"), 2) or [(n, 0)]:
        offs += [off - (1 << 32) if off >= 1 << 31 else off] * count  # version 1 offsets are signed
    sync = _table(data, box("stss"), 1)
    keys = {k - 1 for (k,) in sync} if sync is not None else set(range(n))
    if len(dts) != n or len(offs) != n:
        raise EncoderError("the encoder's MP4 times don't cover its frames")
    return avcc, [(bytes(data[at[k]:at[k] + sizes[k]]), k in keys, dts[k] + offs[k]) for k in range(n)]


def annex_b(sample, keyframe, size, sps, pps):
    """One length-prefixed sample as the SDK writes an access unit: a delimiter, the SPS and PPS before an IDR, then the
    sample's own units (any delimiter or parameter set in it dropped, so each comes once)."""
    out = [AUD] + ([START + s for s in sps] + [START + p for p in pps] if keyframe else [])
    i = 0
    while i + size <= len(sample):
        n = _u(sample, i, size)
        unit = sample[i + size:i + size + n]
        if unit and unit[0] & 0x1F not in (NAL_AUD, NAL_SPS, NAL_PPS):
            out.append(START + unit)
        i += size + n
    return b"".join(out)


# -- chunks


@dataclass
class Chunk:
    first: int  # the index of its first frame
    units: list  # access units in decode order; the first is an IDR
    frames: list  # the frame index of each unit, in the same order
    codec_params: bytes  # avcC
    dropped: list = field(default_factory=list)  # frames left out just before this chunk (over 9 MiB alone)

    @property
    def data(self):
        return b"".join(self.units)


def read_chunk(path, first, end):
    """The chunk an MP4 of frames first..end-1 holds. Raises EncoderError when it doesn't hold them all."""
    avcc, got = samples(Path(path).read_bytes())
    if len(got) != end - first:
        raise EncoderError(f"the encoder returned {len(got)} frames for {end - first}")
    if not got[0][1]:
        raise EncoderError("the encoder's chunk didn't start on a keyframe")
    size, sps, pps = parameter_sets(avcc)
    rank = {k: r for r, k in enumerate(sorted(range(len(got)), key=lambda k: got[k][2]))}
    units = [annex_b(s, key, size, sps, pps) for s, key, _ in got]
    return Chunk(first, units, [first + rank[k] for k in range(len(got))], avcc)


def scale(result):
    """How much the encoding scaled a camera's frames up (video_kit: the encoder's smallest frame): 1 when it didn't."""
    return int((result or {}).get("scale") or 1)


def chunks(result):
    """Yields the Chunks of one camera's encoding (a result of encode()). Frames left out because they fit no chunk are
    on the next chunk's `dropped`; ones after the last chunk come as a Chunk with no units. Raises EncoderError when the
    encoding failed or its files are broken."""
    if result is None:
        raise EncoderError("its frames weren't encoded")
    if result.get("error"):
        raise EncoderError(result["error"])
    out, dropped = Path(result["out"]), sorted(result.get("dropped") or [])
    for first, end, name in sorted(result["chunks"]):
        c = read_chunk(out / name, first, end)
        c.dropped = [d for d in dropped if d < first]
        dropped = [d for d in dropped if d >= first]
        yield c
    if dropped:
        yield Chunk(result["frames"], [], [], b"", dropped)


# -- encoding


def jobs_for(rec, keys):
    """The encoding jobs for these episodes' cameras: one per camera per episode, from the file alone."""
    sources = rec.camera_sources(keys)
    if not sources:
        return []
    fps = 1.0 / float(rec.facts["step_s"])
    out = []
    for cam in sources:
        w, h = even(cam["width"], cam["height"])
        out.append({**cam, "width": w, "height": h, "fps": fps, "bitrate": bitrate(w, h, fps)})
    return out


def encode(jobs, cache, kit_python=None, log=print, progress=None):
    """Encodes every job's chunks in one Isaac Sim with no window (video_kit.py) and keeps them in `cache`, where a
    later run finds them. progress(k) as jobs end; it may raise to stop. -> {(episode, camera): result}, a result being
    {"out", "frames", "chunks": [[first, end, file]], "dropped": [frames], "error"}."""
    from .models.build import _convert

    results, todo = {}, []
    for job in jobs:
        digest = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
        out = Path(cache) / "cameras" / digest
        done = out / "result.json"
        if done.is_file():
            results[job["episode"], job["camera"]] = json.loads(done.read_text())
        else:
            todo.append({**job, "out": str(out)})
    if todo:
        ran = _convert(todo, Path(cache), kit_python, log, progress, module="cognitive3d_isaac.video_kit",
                       what=f"cameras: starting Isaac Sim to encode {len(todo)} camera(s)")
        for job, res in zip(todo, ran):
            results[job["episode"], job["camera"]] = {"out": job["out"], "frames": job["frames"], **res}
    return results
