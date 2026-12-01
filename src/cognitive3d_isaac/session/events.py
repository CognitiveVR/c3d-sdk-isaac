"""The events part: one packed Cap'n Proto EventsPayload for `POST /v0/capnp/events/{sceneId}?version=`, with the
session properties in its header.

`check(body)` applies the gateway's rules for the header, the properties and the events, and raises Rejected with the
gateway's own message, so a part that would get a 400 is never sent. tests/test_session.py holds it to the gateway's
conformance fixtures. Not copied: the lobby id rule (these parts never set one) and the UTF-8 rule (Python writes only
valid UTF-8).
"""
import math
from pathlib import Path

import capnp
import numpy as np

SCHEMAS = Path(__file__).resolve().parent.parent / "schemas"
FORMAT_VERSION = "1.0"
EARLIEST_MS = 1_500_000_000_000  # 2017-07-14 UTC
MAX_EVENTS = 100_000
INT_EXACT = 2 ** 24  # the largest integer a float32 holds exactly, with every one below it
_schema = None


class Rejected(ValueError):
    """What the gateway would answer with a 400: `{field path}: {reason}`."""


def schema():
    """session_payload.capnp, in a parser of its own (the pose schema imports a java.capnp with the same id)."""
    global _schema
    if _schema is None:
        _schema = capnp.SchemaParser().load(str(SCHEMAS / "session_payload.capnp"),
                                            imports=[str(SCHEMAS), str(Path(capnp.__file__).parent.parent)])
    return _schema


def value(v):
    """A property value as the wire carries it: ("bool" | "num" | "str", value). Integers a float32 can't hold exactly
    (seeds, counts above 2^24) go as text so they stay exact; other numbers go as float32."""
    if isinstance(v, (bool, np.bool_)):
        return "bool", bool(v)
    if isinstance(v, (int, np.integer)):
        return ("num", float(v)) if abs(int(v)) <= INT_EXACT else ("str", str(int(v)))
    if isinstance(v, (float, np.floating)):
        return ("num", float(v)) if math.isfinite(v) and abs(v) < 3.4e38 else ("str", repr(float(v)))
    return "str", str(v)


def _props(builder, field, props):
    items = [(k, v) for k, v in props.items() if v is not None]
    for slot, (k, v) in zip(builder.init(field, len(items)), items):
        slot.key = k
        kind, val = value(v)
        setattr(slot, kind, val)


def part(header, properties, events):
    """header: sessionId, userId, sessionStartMs (and part, default 1). properties: {key: value}. events:
    [{name, timeMs, point (x, y, z, wire frame), properties?, dynamicId?}]. -> packed bytes, checked."""
    msg = schema().EventsPayload.new_message()
    h = msg.init("header")
    h.formatVersion, h.sessionId, h.userId = FORMAT_VERSION, header["sessionId"], header["userId"]
    h.sessionStartMs, h.part = int(header["sessionStartMs"]), int(header.get("part", 1))
    _props(h, "properties", properties)
    for slot, e in zip(msg.init("events", len(events)), events):
        slot.name, slot.timeMs = e["name"], int(e["timeMs"])
        p = slot.init("point")
        p.x, p.y, p.z = (float(c) for c in e["point"])
        if e.get("dynamicId"):
            slot.dynamicId = e["dynamicId"]
        if e.get("properties"):
            _props(slot, "properties", e["properties"])
    body = msg.to_bytes_packed()
    check(body)
    return body


# -- the gateway's rules


def _java_float(f):
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Infinity" if f > 0 else "-Infinity"
    return repr(f)


def _describe(s):
    return f"'{s}'" if len(s) <= 32 else f"a {len(s)}-character value"


def _required_text(reader, field, path):
    s = getattr(reader, field)
    if len(s) == 0:
        return f"{path}: must not be empty"
    return None


def _optional_text(reader, field, path):
    if not reader._has(field):
        return None
    if len(getattr(reader, field)) == 0:
        return f"{path}: must not be empty; leave it unset when there is none"
    return None


def _time(ms, path):
    if ms < EARLIEST_MS:
        return f"{path}: {ms} is before 2017-07-14 UTC in epoch milliseconds (an unset field, seconds instead of " \
               "milliseconds, or a clock that is not the wall clock)"
    return None


def _float(f, path):
    return None if math.isfinite(f) else f"{path}: {_java_float(f)} must be finite"


def _properties(props, path):
    for i, p in enumerate(props):
        at = f"{path}[{i}]"
        err = _required_text(p, "key", f"{at}.key")
        if err:
            return err
        kind = p.which()
        if kind == "str" and not p._has("str"):  # the union defaults to str: a writer that set only the key
            return f"{at}: {_describe(p.key)} has no value set"
        if kind == "num" and not math.isfinite(p.num):
            return f"{at}.num: {_java_float(p.num)} must be finite"
    return None


def _header(msg):
    if not msg._has("header"):
        return "header: must be set"
    h = msg.header
    if h.formatVersion != FORMAT_VERSION:
        return f"header.formatVersion: unsupported value {_describe(h.formatVersion)}, this gateway accepts '{FORMAT_VERSION}'"
    for field in ("sessionId", "userId"):
        err = _required_text(h, field, f"header.{field}")
        if err:
            return err
    err = _time(h.sessionStartMs, "header.sessionStartMs")
    if err:
        return err
    if not 1 <= h.part <= 2 ** 31 - 1:
        return f"header.part: {h.part} is outside 1..{2 ** 31 - 1}"
    for field in ("hmdType", "lobbyId"):
        err = _optional_text(h, field, f"header.{field}")
        if err:
            return err
    return _properties(h.properties, "header.properties")


def problem(body):
    """None when the gateway would take the part, otherwise its 400 body."""
    try:
        msg = schema().EventsPayload.from_bytes_packed(body)
        return _events(msg)
    except Exception:  # noqa: BLE001 - anything unreadable is the gateway's "malformed payload"
        return "malformed payload: the request body is not a readable packed Cap'n Proto EventsPayload"


def _events(msg):
    err = _header(msg)
    if err:
        return err
    events = msg.events
    if len(events) > MAX_EVENTS:
        return f"events: {len(events)} events, at most {MAX_EVENTS} per part (an event's key is part * " \
               f"{MAX_EVENTS} + its index)"
    for i, e in enumerate(events):
        path = f"events[{i}]"
        err = _required_text(e, "name", f"{path}.name") or _time(e.timeMs, f"{path}.timeMs")
        if err:
            return err
        if not e._has("point"):
            return f"{path}.point: must be set"
        for c in "xyz":
            err = _float(getattr(e.point, c), f"{path}.point.{c}")
            if err:
                return err
        err = _optional_text(e, "dynamicId", f"{path}.dynamicId") or _properties(e.properties, f"{path}.properties")
        if err:
            return err
    return None


def check(body):
    err = problem(body)
    if err:
        raise Rejected(err)
