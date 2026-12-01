"""What Cognitive3D already holds of a file, found by its recording and its content hash, so a file's sessions are
never made twice: not from another computer, not after the local record is lost, and not when an Episode Recorder
file changes after its episodes went up.

    hashes, recordings = Hashes(c3d), Hashes(c3d, RECORDING)   # the project's values of each: one query each
    if hashes.maybe(file_hash) or recordings.maybe(key):
        held = holds(c3d, file_hash, key)      # None, or the file's sessions, times and scene version in C3D

A session carries both: `c3d.isaac.file_hash`, the content it was sent from, and `c3d.isaac.recording`, what its id is
built from (session.build.recording_key: an Episode Recorder file's own identity, which its changes keep, else the
content hash). A file is looked for by its recording first, then by its hash, which is all that sessions sent by
earlier versions carry.

C3D has no check of its own, so the plugin asks before it sends. One `slicerFieldValuesQueries` gives every
value of the property the project has (commonest first, at most MAX_TERMS: an answer that full may be cut off, and then
each file is looked for in the listing instead). For a file C3D has, the session listing filtered on its hash gives
its sessions, and `multiProjectSessionQueries` their scene versions. All three need the organization key.

The times a file's sessions got come back from their properties: `c3d.isaac.anchor_us` (an Isaac Lab file's anchor) and
`c3d.isaac.shift_us`, as text, since C3D keeps numeric properties as 32-bit floats. Sessions sent by an earlier
version carry neither.

C3D lists a session only once it has processed it, about 1-2 minutes after it was sent; a file two computers start
within that window goes up from both. The uploader asks again after the models upload, which narrows it.

A session C3D lists is whole: its events part, which carries the properties C3D needs to list it, goes after its pose
and recipe parts. One cut off before then isn't listed, and goes again from whichever computer uploads next.
"""
import time
from dataclasses import dataclass, field

MAX_TERMS = 10_000
HASH = "c3d.isaac.file_hash"
RECORDING = "c3d.isaac.recording"
ANCHOR = "c3d.isaac.anchor_us"
SHIFT = "c3d.isaac.shift_us"


@dataclass
class Held:
    sessions: dict = field(default_factory=dict)  # episode key -> {"id", "name", "episode", "samples": {}}
    scene: dict | None = None  # {"scene_id", "version", "version_id"}: the newest version the file's sessions are in
    anchor_us: int | None = None
    shift_us: int | None = None


class Hashes:
    """The project's values of a session property (the file hashes, or the recordings), asked again once older than
    ttl_s (or when asked fresh)."""

    def __init__(self, c3d, prop=HASH, ttl_s=30, clock=time.monotonic):
        self.c3d, self.prop, self.ttl_s, self.clock = c3d, prop, ttl_s, clock
        self._at, self._known = None, None

    def maybe(self, value, fresh=False):
        """False when C3D surely has no session with this value; True when it may (listed, or the answer was full)."""
        now = self.clock()
        if fresh or self._at is None or now - self._at >= self.ttl_s:
            values = self.c3d.field_values(self.prop, MAX_TERMS)
            self._at, self._known = now, None if len(values) >= MAX_TERMS else set(values)
        return self._known is None or value in self._known


def _int(text):
    try:
        return int(str(text))
    except (TypeError, ValueError):
        return None


def holds(c3d, file_hash, recording=None):
    """-> Held for the sessions C3D lists of the file's recording, else of the file's content, or None when it lists
    none."""
    rows = (c3d.sessions_where(RECORDING, recording) if recording else None) or c3d.sessions_where(HASH, file_hash)
    if not rows:
        return None
    held = Held()
    for r in rows:
        props = r.get("properties") or {}
        key = props.get("c3d.isaac.episode")
        if key is None:
            continue
        held.sessions[str(key)] = {"id": r["sessionId"], "name": r.get("friendlyName") or props.get("c3d.sessionname"),
                                   "episode": str(key), "samples": {}}
        if held.anchor_us is None:
            held.anchor_us = _int(props.get(ANCHOR))
        if held.shift_us is None:
            held.shift_us = _int(props.get(SHIFT))
    if not held.sessions:
        return None
    full = c3d.project_sessions([s["id"] for s in held.sessions.values()])
    versions = {int(v["versionId"]) for s in full.values() for v in s.get("sceneVisits") or [] if v.get("versionId")}
    if versions:
        newest = max(versions)
        for s in c3d.scenes():
            for v in s.get("versions") or []:
                if str(v["id"]) == str(newest):
                    held.scene = {"scene_id": s["id"], "version": int(v["versionNumber"]), "version_id": v["id"]}
    # a version no scene of the project has any more (a deleted scene): nothing to send into, so the file goes as new
    return held if held.scene else None
