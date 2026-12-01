"""One finished file to C3D: `c3d-isaac upload <file>`.

    1. Wait until the file is finished: its size and mtime hold still and no recorder holds its HDF5 lock.
    2. Ask C3D what it holds of the file, by its recording and its content hash (known.py). Every episode listed: nothing is sent and the
       file is uploaded. Some: only the others go, at the times and into the scene version C3D's have.
    3. Its models: the scene version first, then each robot and object model into it (models.upload); none when the
       file's sessions are in C3D already, since their version holds them. C3D is asked again after this.
    4. Each episode's session: the pose parts, the camera chunks, the replay recipe, then the events part last. C3D lists a session only
       once its events part, which carries its properties, is in, so a session listed in C3D has every part, from
       whichever computer sent it. One episode is one session, named the name given (session_name),
       otherwise its id, as C3D's ROS SDK names sessions. Each is recorded once C3D has accepted its last part, so a
       restart sends only the rest.
    5. Hashed again once every session is sent. The same file changed in place meanwhile (not replaced or deleted,
       which leave the open file to be read whole) may have been read as two versions: it isn't marked uploaded, and
       its new content goes up as a file of its own.
    6. Readback: the file is uploaded only when C3D lists every session and holds every pose sample sent, counted in
       the stored pose blocks Session Replay reads (this upload's scene version only).

Reading C3D takes the organization key (account.py): no upload goes without it. The local record (state.py) keeps
each file's times by content, and C3D keeps them on each session (c3d.isaac.anchor_us, c3d.isaac.shift_us), so a
re-send makes the same session ids and sample times into the same scene version and overwrites. A file sent but not
listed yet is only read back on the next try, unless resend is asked.
Outcomes: uploaded, failed (with the reason), skipped (not a recorder's file) or later (still writing, C3D or the
network still failing after the retry budget, or not listed yet).
"""
import time
from dataclasses import dataclass, field
from pathlib import Path

from .c3d import C3DRefused, NotSignedIn, TryLater, UploadError
from .known import RECORDING, Hashes, holds
from .pose.stream import StreamError, counts as block_counts
from .recording import NoEpisodes, NotRecorderFile, Refused, StillWriting
from .state import TargetError, file_sha256

EXIT = {"uploaded": 0, "failed": 1, "skipped": 2, "later": 75}


@dataclass
class Result:
    path: Path
    status: str  # uploaded | failed | skipped | later
    reason: str = ""
    sessions: list = field(default_factory=list)  # session ids
    notes: list = field(default_factory=list)

    @property
    def exit_code(self):
        return EXIT[self.status]

    def as_dict(self):
        return {"file": str(self.path), "status": self.status, "reason": self.reason, "sessions": self.sessions,
                "notes": self.notes}


class Stopped(Exception):
    """The uploader was told to stop (the extension turned off or reloaded): the file goes back in the queue,
    and what was sent stays recorded."""


STOPPED = "stopped part way (the extension was turned off or reloaded); it goes on from where it was"


class Changed(Exception):
    """The file changed in place while it was being sent."""


def _identity(path):
    s = Path(path).stat()
    return s.st_dev, s.st_ino


def _stat(path):
    s = Path(path).stat()
    return s.st_size, s.st_mtime_ns


def _key(rec, file_hash):
    from .session.build import recording_key

    return recording_key(rec, file_hash)


def times_for(rec, path, row, now_us, held=None):
    """-> (anchor µs or None, {episode key: start µs}, shift µs): the ones C3D's sessions of the file carry, else the
    record's, else decided now."""
    from .session.build import layout

    row = row or {}
    anchor = held.anchor_us if held and held.anchor_us is not None else row.get("anchor_us")
    if rec.recorder == "isaaclab" and anchor is None:
        anchor = Path(path).stat().st_mtime_ns // 1000
    starts, shift = layout(rec, anchor_us=anchor, now_us=now_us)
    if held and held.shift_us is not None:
        shift = held.shift_us
    elif row.get("shift_us") is not None:
        shift = row["shift_us"]
    return anchor, starts, shift


class Uploader:
    def __init__(self, c3d, record, *, models="full", recipe="full", session_name=None, wait_s=900, poll_s=15, quiet_s=5,
                 settle_s=120, task_packages=(), cache=None, kit_python=None, lab=None, log=print, sleep=time.sleep,
                 clock=time.monotonic, now_us=None, hashes_s=30, should_stop=None):
        if not c3d.can_read:
            raise NotSignedIn("no organization key: uploads look in Cognitive3D for each file first, so a file's "
                              "sessions are never made twice")
        self.c3d, self.record = c3d, record
        self.hashes = Hashes(c3d, ttl_s=hashes_s, clock=clock)
        self._staged_at = 0.0
        self.recordings = Hashes(c3d, RECORDING, ttl_s=hashes_s, clock=clock)
        from .session.build import session_name as clean

        self.models, self.recipe, self.session_name = models, recipe, clean(session_name)
        self.wait_s, self.poll_s, self.quiet_s, self.settle_s = wait_s, poll_s, quiet_s, settle_s
        self.task_packages, self.cache, self.kit_python, self.lab = tuple(task_packages), cache, kit_python, lab
        self.log, self.sleep, self.clock, self.now_us = log, sleep, clock, now_us
        self.should_stop = should_stop or (lambda: False)  # asked between steps: True stops the upload
        self.target = {"api": c3d.api, "project": c3d.project}
        waiting = record.switch_to(c3d.api, c3d.project)  # the record's upload state becomes this one's
        if waiting:
            back = self._found_again(waiting)
            log(f"switched to project {c3d.project} at {c3d.api}: {back} of {len(waiting)} file(s) sent before are "
                "in it and go again, sending only what's missing; the rest wait for confirmation")

    def _found_again(self, hashes):
        """After a switch: a file this server and project hold already goes again without asking (its upload takes what
        C3D has, and sends only what's missing); the rest stay held. -> how many went."""
        n = 0
        for h in hashes:
            try:
                held = self._held(h)
                if held and held.sessions:
                    self.record.queue(h)
                    n += 1
            except Exception as e:  # noqa: BLE001 - a file not looked at waits for confirmation, which is safe
                self.log(f"switch: couldn't look for the files sent before ({e}); they wait for confirmation")
                break
        return n

    def _mine(self):
        """Raises TargetError when another process switched the record to another server or project since."""
        if self.record.target() != self.target:
            raise TargetError("the record was switched to another server or project by another process: start this "
                              "one again to upload there")

    # -- 1. finished?

    def _settled(self, path, deadline):
        """True once the size and mtime hold still for quiet_s; False if they're still changing at the deadline."""
        while True:
            before = _stat(path)
            if time.time() - before[1] / 1e9 >= self.quiet_s:
                return True
            self.sleep(self.quiet_s)
            if _stat(path) == before:
                return True
            if self.clock() >= deadline:
                return False

    def _open(self, path, deadline):
        from .readers import open_recording

        while True:
            try:
                return open_recording(path, task_packages=self.task_packages, lab=self.lab)
            except StillWriting:
                if self.clock() >= deadline:
                    raise
                self.sleep(self.quiet_s)

    # -- the file

    def upload(self, path, resend=False, folder=None, picked=False):
        """One file. The record is kept up to date throughout: its status, the stage of its upload and why. picked:
        the worker took it from the queue, so a hold put on it since (taken off the list) stops it; asked for
        by name, the upload is the confirmation."""
        from .session.build import SessionError
        from .session.events import Rejected

        path = Path(path)
        self._mine()
        deadline = self.clock() + self.settle_s
        try:
            if not self._settled(path, deadline):
                return Result(path, "later", f"{path.name}: still changing")
            file_hash = self.record.see(path, folder)
            identity = _identity(path)  # which file this is: a rename over it is another
        except FileNotFoundError:
            return Result(path, "failed", f"{path.name}: no such file")
        row = self.record.file(file_hash) or {}
        ids = [s["id"] for s in row.get("sessions") or []]
        if row.get("status") == "uploaded" and not resend:
            return Result(path, "uploaded", "already uploaded", ids)
        if not self.record.claim(file_hash):
            return Result(path, "later", f"another uploader has it ({self.record.claimed_by(file_hash)})", ids)
        try:
            if picked and (self.record.file(file_hash) or {}).get("hold"):
                return Result(path, "later", "removed from the list")
            if row.get("hold"):  # an upload asked for by name is the confirmation
                self.record.put_file(file_hash, hold=None)
            try:
                rec = self._open(path, deadline)
            except StillWriting as e:
                self.record.later(file_hash, str(e))
                return Result(path, "later", str(e))
            except NotRecorderFile as e:
                self.record.put_file(file_hash, path=str(path), status="skipped", stage=None, reason=str(e))
                return Result(path, "skipped", str(e))
            except NoEpisodes as e:  # nothing to upload: listed, held so it isn't queued again
                self.record.put_file(file_hash, path=str(path), status="new", hold="empty", stage=None, reason=str(e))
                return Result(path, "skipped", str(e))
            except Refused as e:
                self.record.put_file(file_hash, path=str(path), status="failed", stage=None, reason=str(e))
                return Result(path, "failed", str(e))
            with rec:
                notes = list(rec.notes)
                try:
                    if row.get("stage") == "sent" and row.get("scene") and not resend:
                        self.log(f"{path.name}: sent before; reading back")
                        self.record.put_file(file_hash, status="uploading")
                        scene, sent = row["scene"], row["sessions"]
                    else:
                        held = self._held(file_hash, _key(rec, file_hash))
                        begun = self._begun(file_hash, held)
                        if held and not resend and all(k in held.sessions and k not in begun for k in rec.keys):
                            return self._already(rec, path, file_hash, held, notes)
                        scene, sent = self._send(rec, path, file_hash, row, notes, held, resend)
                        self._unchanged(path, file_hash, identity)
                    return self._readback(path, file_hash, scene, sent, notes)
                except TryLater as e:
                    self.record.later(file_hash, str(e))
                    return Result(path, "later", str(e), ids, notes)
                except Stopped:
                    self.record.requeue(file_hash)
                    self.log(f"{path.name}: {STOPPED}")
                    return Result(path, "later", STOPPED, ids, notes)
                except Changed as e:  # the new content is another file: the next look at the path finds it
                    self.record.put_file(file_hash, status="failed", stage=None, reason=str(e))
                    self.record.doubt(file_hash)
                    return Result(path, "later", str(e), ids, notes)
                except (C3DRefused, UploadError, Refused, SessionError, Rejected) as e:
                    self.record.put_file(file_hash, path=str(path), status="failed", stage=None, reason=str(e))
                    return Result(path, "failed", str(e), ids, notes)
        except Stopped:
            self.record.requeue(file_hash)
            return Result(path, "later", STOPPED, ids)
        except Exception as e:  # noqa: BLE001 - a fault of ours with this file: it fails with the error, rather than
            why = f"{type(e).__name__}: {e}"  # staying queued and tried again every few seconds
            self.record.put_file(file_hash, path=str(path), status="failed", stage=None, reason=why)
            self.log(f"{path.name}: failed: {why}")
            return Result(path, "failed", why, ids)
        finally:
            self.record.release(file_hash)

    def read_back(self, file_hash):
        """A file whose sessions were all sent, gone from where it was (moved, deleted or replaced): only the readback
        is left, and it needs no file."""
        self._mine()
        row = self.record.file(file_hash) or {}
        path = Path(row.get("path") or file_hash)
        ids = [s["id"] for s in row.get("sessions") or []]
        if not self.record.claim(file_hash):
            return Result(path, "later", f"another uploader has it ({self.record.claimed_by(file_hash)})", ids)
        try:
            self.log(f"{path.name}: sent before, and gone from where it was; reading back")
            self.record.put_file(file_hash, status="uploading")
            try:
                return self._readback(path, file_hash, row["scene"], row["sessions"], [])
            except TryLater as e:
                self.record.later(file_hash, str(e))
                return Result(path, "later", str(e), ids)
            except Stopped:
                self.record.requeue(file_hash)
                return Result(path, "later", STOPPED, ids)
            except (C3DRefused, UploadError) as e:
                self.record.put_file(file_hash, status="failed", stage=None, reason=str(e))
                return Result(path, "failed", str(e), ids)
        finally:
            self.record.release(file_hash)

    def _unchanged(self, path, file_hash, identity):
        """Raises Changed when the file the upload read is still at its path with other content: changed in place, so
        what was read may mix two versions. Another file there (renamed over it) or none (deleted) leaves the open file
        read whole, as it was."""
        try:
            if _identity(path) != identity:
                return
        except FileNotFoundError:
            return
        if file_sha256(path) != file_hash:
            raise Changed(f"{path.name} changed while it was uploading, so its sessions may mix two versions; it isn't "
                          "marked uploaded, and its new content goes up as a file of its own")

    # -- 2. what C3D holds of the file

    def _held(self, file_hash, key=None, fresh=False):
        """-> known.Held for the sessions C3D lists of the file's recording (key: session.build.recording_key), else of
        its content, or None."""
        recorded = key is not None and self.recordings.maybe(key, fresh=fresh)
        if not (self.hashes.maybe(file_hash, fresh=fresh) or recorded):
            return None
        return holds(self.c3d, file_hash, key if recorded else None)

    def _begun(self, file_hash, held):
        """-> the episode keys whose sessions may be cut off or mixed, so C3D's copy isn't taken as sent: begun from this
        file and not finished, or sent from another version of its recording that changed in place as they went."""
        keys = self.record.begun(file_hash)
        if held:
            doubt = self.record.begun_ids(s["id"] for s in held.sessions.values())
            keys |= {k for k, s in held.sessions.items() if s["id"] in doubt}
        return keys

    def _already(self, rec, path, file_hash, held, notes):
        """Every episode is in C3D already: the record takes C3D's sessions and times, and nothing is sent."""
        from .models.upload import scene_of
        from .session.build import _title

        sessions = [held.sessions[k] for k in rec.keys]
        times = {k: v for k, v in (("anchor_us", held.anchor_us), ("shift_us", held.shift_us)) if v is not None}
        name, snapshot = scene_of(rec)
        self.record.put_file(file_hash, path=str(path), recorder=rec.recorder, title=_title(rec),
                             episodes=len(rec.keys), size=path.stat().st_size, scene=held.scene, scene_name=name,
                             snapshot=snapshot, **times)
        self.record.put_sessions(file_hash, held.scene, sessions)
        why = f"already in Cognitive3D ({len(sessions)} session{'' if len(sessions) == 1 else 's'}): nothing sent"
        self.log(f"{path.name}: {why}")
        return self._uploaded(path, file_hash, [s["id"] for s in sessions], notes, why)

    # -- 3, 4. models, then sessions

    def _send(self, rec, path, file_hash, row, notes, held=None, resend=False):
        from .models.build import build_all
        from .models.upload import scene_key, scene_of, upload
        from .session.build import _title, session

        now_us = self.now_us if self.now_us is not None else time.time_ns() // 1000
        anchor, starts, shift = times_for(rec, path, row, now_us, held)
        name, snapshot = scene_of(rec)
        self.record.put_file(file_hash, path=str(path), recorder=rec.recorder, title=_title(rec),
                             episodes=len(rec.keys), size=path.stat().st_size, anchor_us=anchor, shift_us=shift,
                             status="uploading", stage="building", progress=None, reason=None, scene_name=name,
                             snapshot=snapshot, episode_keys=list(rec.keys))
        # the stage and how far it is, for the panel: building the models, sending them, then the sessions
        models = build_all([rec], self.models, self.cache, self.task_packages, self.kit_python, self.log,
                           progress=lambda step, k, n: self._stage(file_hash, "building", f"{step} {k}/{n}", k == n))[0]
        for m in models:
            notes += [f"{m.name}: {n}" for n in m.notes]
        self._stage(file_hash, "models", None, True)
        scene = upload(models, self.c3d, self.record, scene_key(rec), self.log, into=held.scene if held else None,
                       progress=lambda k, n: self._stage(file_hash, "models", f"{k}/{n}", k == n))
        scene = {k: scene[k] for k in ("scene_id", "version", "version_id")}
        if held is None:  # asked again: another computer may have sent the file meanwhile
            held = self._held(file_hash, _key(rec, file_hash), fresh=True)
            if held:
                self.log(f"{path.name}: Cognitive3D lists {len(held.sessions)} of its sessions now")
                scene = held.scene
                anchor, starts, shift = times_for(rec, path, row, now_us, held)
                self.record.put_file(file_hash, anchor_us=anchor, shift_us=shift)
        self.record.put_file(file_hash, scene=scene)
        sid, version = scene["scene_id"], scene["version"]
        done = {} if resend else self.record.sent_in(file_hash, sid, version)  # a restart sends only the rest
        if held and not resend:  # those C3D lists, but not one this record began and didn't finish: it may be cut off
            begun = self._begun(file_hash, held)
            done.update({k: v for k, v in held.sessions.items() if k not in begun})
        total = len(rec.keys)
        encoded = self._encode(rec, [k for k in rec.keys if k not in done], file_hash)
        self.record.put_file(file_hash, stage="sending", progress=f"{sum(k in done for k in rec.keys)}/{total}")
        for ep in rec.episodes(skip=set(done)):
            self._check()
            s = session(rec, ep, models, scene, file_hash, starts[ep.key], shift_us=shift, anchor_us=anchor,
                        recipe=self.recipe, name=self.session_name, encoded=encoded)
            self.record.begin_session(file_hash, scene, {"id": s.id, "name": s.name, "episode": s.episode})
            for body in s.pose_parts:
                self._check()
                self.c3d.send_pose(body)
            chunks = self._cameras(s)
            for doc in s.recipe_parts:
                self.c3d.send_freeform(sid, version, doc)
            # last, as a commit: C3D lists the session once this part is in, so it lists only whole sessions
            self.c3d.send_events(sid, version, s.events_part)
            notes += [f"{s.id}: {n}" for n in s.notes]
            done[s.episode] = {"id": s.id, "name": s.name, "episode": s.episode, "samples": s.counts}
            self.record.add_session(file_hash, scene, done[s.episode])
            self.record.heartbeat(file_hash)
            self.log(f"{path.name}: sent {s.id} ({s.name}; {s.samples} pose samples, "
                     f"{len(s.pose_parts)} pose parts, " + (f"{chunks} camera chunks, " if s.cameras else "")
                     + f"{len(s.recipe_parts)} recipe parts)")
            self.record.put_file(file_hash, progress=f"{sum(k in done for k in rec.keys)}/{total}")
        sent = [done[k] for k in rec.keys if k in done]
        self.record.put_sessions(file_hash, scene, sent)
        self.record.put_file(file_hash, stage="sent", scene=scene)
        return scene, sent

    def _check(self):
        if self.should_stop():
            raise Stopped()

    def _encode(self, rec, keys, file_hash):
        """These episodes' cameras, encoded in one Isaac Sim before their sessions go (video.encode). -> its results;
        {} when there are none. A run that fails leaves every camera out with a note, and the sessions still go up."""
        from .models.build import default_cache
        from .video import encode, jobs_for

        jobs = jobs_for(rec, keys)
        if not jobs:
            return {}
        self._stage(file_hash, "encoding", f"0/{len(jobs)}", True)
        return encode(jobs, self.cache or default_cache(), self.kit_python, self.log,
                      progress=lambda k: self._stage(file_hash, "encoding", f"{k}/{len(jobs)}", k == len(jobs)))

    def _cameras(self, s):
        """A session's camera chunks, each sent as it's read from its encoding. -> how many went. A camera whose
        encoding failed is left out from there, with a note: the poses and the rest still go up."""
        from .video import EncoderError

        sent = 0
        chunks = s.camera_chunks()
        try:
            while True:
                self._check()
                try:
                    body = next(chunks)
                except StopIteration:
                    return sent
                except EncoderError as e:
                    s.notes.append(f"camera images not sent: {e}")
                    self.log(f"{s.id}: camera images not sent: {e}")
                    return sent
                self.c3d.send_camera(body)
                sent += 1
        finally:
            chunks.close()  # a stop or a failure part way ends the encoder too

    def _stage(self, file_hash, stage, progress, now=False):
        """The file's upload stage and how far it is, written at most twice a second unless now; the claim kept fresh
        with it (a long model build counts as alive), and a stop asked for honoured."""
        self._check()
        t = time.monotonic()
        if now or t - self._staged_at >= 0.5:
            self.record.put_file(file_hash, stage=stage, progress=progress)
            self.record.heartbeat(file_hash)
            self._staged_at = t

    # -- 5. readback

    def _readback(self, path, file_hash, scene, sent, notes):
        """Each session, as soon as C3D lists it, is read back for its pose samples, and marked listed once C3D holds
        them all: its episode shows as uploaded on its own. The file is uploaded when every session is."""
        ids = [s["id"] for s in sent]
        deadline = self.clock() + self.wait_s
        listed = set()
        done = self.record.listed_ids(file_hash) & set(ids)  # checked before a restart
        short = {}  # session id -> {object: (samples C3D holds, samples sent)}, for the ones listed but short
        while True:
            unlisted = [i for i in ids if i not in listed and i not in done]
            if unlisted:
                rows = self.c3d.sessions_by_id(scene["scene_id"], scene["version_id"], unlisted)
                listed |= {i for i, r in rows.items() if r}
            for s in sent:
                if s["id"] in done or s["id"] not in listed:
                    continue
                try:
                    got = block_counts(self.c3d.pose_blocks(s["id"], scene["version_id"]), s["id"])
                except StreamError as e:  # the stream broke off after C3D began it: read it again
                    self.log(f"{path.name}: {s['id']}: {e}")
                    got = {}
                short[s["id"]] = {o: (got.get(o, 0), n) for o, n in s["samples"].items() if got.get(o, 0) < n}
                if short[s["id"]]:
                    continue
                del short[s["id"]]
                extra = {o: got[o] - n for o, n in s["samples"].items() if got.get(o, 0) > n}
                if extra:
                    notes.append(f"{s['id']}: C3D holds more pose samples than were sent ("
                                 + ", ".join(f"{o} +{k}" for o, k in extra.items())
                                 + "); the session id already had samples at other times")
                self.record.mark_listed(file_hash, s["id"])
                done.add(s["id"])
            if len(done) == len(ids):
                break
            if self.clock() + self.poll_s > deadline:
                n = len(listed | done)
                if n < len(ids):
                    why = f"sent; C3D lists {n} of {len(ids)} sessions so far"
                else:
                    sid = next(i for i in ids if i in short)
                    why = f"sent; {sid} has " + ", ".join(f"{o} {a} of {k}" for o, (a, k) in short[sid].items()) + \
                          " pose samples so far"
                self.record.later(file_hash, why)
                return Result(path, "later", why, ids, notes)
            self.sleep(self.poll_s)
            self._check()
        self.log(f"{path.name}: C3D lists all {len(ids)} sessions")
        return self._uploaded(path, file_hash, ids, notes)

    def _uploaded(self, path, file_hash, ids, notes, why=None):
        self.record.put_file(file_hash, status="uploaded", stage=None, reason=why, attempts=0, next_try=None,
                             progress=None)
        return Result(path, "uploaded", why or "", ids, notes)
