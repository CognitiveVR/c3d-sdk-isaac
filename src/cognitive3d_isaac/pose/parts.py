"""A finished file's pose uploads: packed PosePayload parts for POST /v0/pose (spec §10, the gateway's pose_payload.capnp).

A file is uploaded after the fact, so the SDK's live send timer (§10.1 rule 3) has no clock to run on. Parts follow the
gateway's rules and keep to what an SDK's uploads look like, so the formatter's upload check passes them:
  * part `start` holds every object's manifest (firstSeq 0) and no blocks (rule 6);
  * then block parts, cut by sample time: a part takes blocks that start within `window_us` of its first block, so
    one object never spans much more than window + one block interval in a part (the check fails a part over 30 s);
  * at most 5 MiB of block data per part (rule 4); startUs / endUs per rule 7.
"""
from pathlib import Path

import capnp

from . import spec

SCHEMAS = Path(__file__).resolve().parent.parent / "schemas"
FORMAT_VERSION = "1.0"
DEFAULT_WINDOW_US = 10_000_000
_schema = None


def schema():
    """pose_payload.capnp, in a parser of its own: the events schema imports a java.capnp with the same id, and one
    parser refuses a second file with an id it has seen."""
    global _schema
    if _schema is None:
        _schema = capnp.SchemaParser().load(str(SCHEMAS / "pose_payload.capnp"),
                                            imports=[str(SCHEMAS), str(Path(capnp.__file__).parent.parent)])
    return _schema


def _props(builder, field, props):
    if not props:
        return
    for slot, (key, value) in zip(builder.init(field, len(props)), props.items()):
        slot.key = key
        if isinstance(value, bool):
            slot.bool = value
        elif isinstance(value, (int, float)):
            slot.num = float(value)
        else:
            slot.str = str(value)


def payload(header, part, manifests=(), blocks=()):
    """One packed PosePayload. header: userId, sessionId, sceneId, sceneVersion, sessionStartMs, sdkVersion.
    manifests: [{manifestId, name, mesh, fileType, riggingMappingType, joints: [{j, meshName, properties?}],
    properties?}], each sent with firstSeq 0."""
    msg = schema().PosePayload.new_message(formatVersion=FORMAT_VERSION, part=part, userId=header["userId"],
                                           sessionId=header["sessionId"], sceneId=header["sceneId"],
                                           sceneVersion=int(header["sceneVersion"]),
                                           sessionStartMs=int(header["sessionStartMs"]), sdkVersion=header["sdkVersion"])
    if blocks:
        msg.startUs = min(b.start_us for b in blocks)
        msg.endUs = max(b.end_us for b in blocks)
    for m, e in zip(msg.init("manifests", len(manifests)), manifests):
        m.manifestId, m.name, m.mesh, m.fileType = e["manifestId"], e["name"], e["mesh"], e["fileType"]
        m.riggingMappingType = e.get("riggingMappingType", "")
        m.firstSeq = 0
        joints = sorted(e["joints"], key=lambda j: j["j"])
        for js, j in zip(m.init("joints", len(joints)), joints):
            js.j, js.meshName = j["j"], j["meshName"]
            _props(js, "properties", j.get("properties"))
        _props(m, "properties", e.get("properties"))
    for bs, b in zip(msg.init("blocks", len(blocks)), blocks):
        bs.manifestId, bs.startUs, bs.sampleCount = b.object_id, b.start_us, b.n
        bs.resetBefore, bs.data, bs.seq = b.reset_before, b.blob, b.seq
    return msg.to_bytes_packed()


def cut(blocks, window_us=DEFAULT_WINDOW_US, cap=spec.PART_BYTE_CAP):
    """Blocks of every object -> lists of blocks, one per part, by sample time and the byte cap."""
    runs, run, first, size = [], [], None, 0
    for b in sorted(blocks, key=lambda b: (b.start_us, b.object_id, b.seq)):
        if run and (b.start_us - first >= window_us or size + len(b.blob) > cap):
            runs.append(run)
            run, size = [], 0
        if not run:
            first = b.start_us
        run.append(b)
        size += len(b.blob)
    if run:
        runs.append(run)
    return runs


def build(header, manifests, blocks, start=1, window_us=DEFAULT_WINDOW_US):
    """Every part of one session's pose stream, numbered from `start`: the manifests, then the block parts."""
    bodies = [payload(header, start, manifests=manifests)]
    bodies += [payload(header, start + k, blocks=run) for k, run in enumerate(cut(blocks, window_us), start=1)]
    return bodies
