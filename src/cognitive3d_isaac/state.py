"""The local record: one SQLite file the command and the extension share.

Files are kept by content (sha256), so a copied, renamed or moved file is the same file: its session ids and sample
times stay, and nothing is sent twice.

    files      one row per content: status, the reason, the stage of an upload, its times (anchor_us: an Isaac Lab
               file's last change when first seen, its episodes end there; shift_us: the move to "now" for a file
               older than 62 days, decided once), what it holds, and who is uploading it
    paths      every place a content was seen, with the size and mtime it had, which also spares re-hashing; a
               file still being written has no hash yet, only a note saying so; removed: when it was taken off the
               list
    sessions   one row per session sent, by id: its file, episode, piece, name, pose samples per object and scene
               version, each as soon as C3D has accepted its last part (or found in C3D, with no samples). While its
               parts go, a session's state is 'sending': C3D may list one cut off there, and it is sent again
    folders    the watched folders; settings: project and hosts; keys never go here
    scenes, scene_versions, scene_models: which C3D scene a task or snapshot folder has, which content each version
               holds and which models went into it, so a model goes up once per version

The upload state (files' statuses, sessions, scenes) is one server's and project's: the `target` setting.
An uploader for another one switches the record first (switch_to): what was sent, queued or failed for the old one
waits for one confirmation, and its sessions and scenes are forgotten, since Cognitive3D says again what the new one
holds of each file. Folders, settings and keys stay.

Statuses, as the plan names them (STATUS_LABEL): new = Not uploaded (skipped: Not uploaded, and not a recorder's
file), queued, uploading (stage: sending, or sent and waiting for C3D to list it), uploaded, failed. A Not uploaded
file may be held: one that was already in a folder when it was added waits for one confirmation (hold = confirm); one
taken off the list isn't uploaded unless asked for by name (hold = removed).

Two processes may share the file (the extension and `c3d-isaac watch`): a file is claimed by one atomic update before
it is sent, and a claim whose process is gone can be taken over. The rollback journal is kept rather than WAL, which
SQLite doesn't support on network filesystems, where a cluster's home folder often is.
"""
import hashlib
import json
import os
import secrets
import socket
import sqlite3
import time
from pathlib import Path

SCHEMA = 8
REMOVED = "removed from the list"
STATUS_LABEL = {"new": "Not uploaded", "skipped": "Not uploaded", "queued": "Queued", "uploading": "Uploading",
                "uploaded": "Uploaded", "failed": "Failed"}
FILE_FIELDS = ("path", "recorder", "title", "episodes", "size", "anchor_us", "shift_us", "status", "stage", "reason",
               "scene", "attempts", "next_try", "queued_at", "claimed_by", "claimed_at", "hold", "progress", "scene_name",
               "snapshot", "episode_keys")
JSON_FIELDS = ("scene", "episode_keys")
RETRY_AFTER_S = (60, 300, 900, 1800)  # a "try later" file waits this long before its next try, the last repeating
STALE_CLAIM_S = 1800  # a claim from another host with no word for this long is taken over
SWITCHED = ("went to another server or project before; waiting for confirmation to go to this one "
            "(c3d-isaac upload --folder)")
LEFT = "went to another server or project before; Upload sends it to this one"
UPLOAD_STATE = ("sessions", "scenes", "scene_versions", "scene_models")


class TargetError(Exception):
    """The record's upload state is another server's or project's, or can't become this one's yet."""


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_record():
    root = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return Path(root) / "cognitive3d-isaac" / "state.sqlite3"


_OPEN = set()  # the owners (Record.owner) of this process's records that are open: their claims are live


def _me():
    return f"{socket.gethostname()}:{os.getpid()}"


def _parts(claim):
    """ "host:pid:owner" (or an older "host:pid") -> (host, pid, owner or None)."""
    bits = claim.split(":")
    if len(bits) >= 3 and not bits[-1].isdigit():
        return ":".join(bits[:-2]), bits[-2], bits[-1]
    return ":".join(bits[:-1]), bits[-1], None


def _alive(claim, claimed_at, now):
    """Whether the uploader that made this claim may still be at it. In this process, while its record is open and
    it keeps in touch: two uploaders in one Isaac Sim (the extension reloaded mid-upload) then don't both take a file."""
    if not claim:
        return False
    host, pid, owner = _parts(claim)
    if host != socket.gethostname():
        return now - (claimed_at or 0) < STALE_CLAIM_S
    if pid == str(os.getpid()):
        return owner is not None and f"{host}:{pid}:{owner}" in _OPEN and now - (claimed_at or 0) < STALE_CLAIM_S
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError):
        return True
    return True


_V1 = """
    create table if not exists scenes (key text primary key, scene_id text not null, name text);
    create table if not exists scene_versions (scene_id text, content text, version integer, version_id text,
                                               primary key (scene_id, content));
    create table if not exists scene_models (scene_id text, version integer, mesh text,
                                             primary key (scene_id, version, mesh));
    create table if not exists files (hash text primary key, path text, recorder text, anchor_us integer,
                                      shift_us integer, status text, reason text, scene text, sessions text,
                                      updated_at real);
"""

_V2_COLUMNS = (("title", "text"), ("episodes", "integer"), ("size", "integer"), ("stage", "text"),
               ("attempts", "integer default 0"), ("next_try", "real"), ("queued_at", "real"), ("claimed_by", "text"),
               ("claimed_at", "real"))

_V2 = """
    create table if not exists paths (path text primary key, hash text not null, size integer, mtime_ns integer,
                                      folder text, first_seen real, last_seen real);
    create index if not exists paths_by_hash on paths (hash);
    create table if not exists sessions (id text primary key, hash text not null, episode text, piece integer,
                                         name text, samples text, scene_id text, version integer);
    create index if not exists sessions_by_hash on sessions (hash);
    create table if not exists folders (path text primary key, pattern text not null, mode text not null,
                                        added_at real);
    create table if not exists settings (key text primary key, value text);
"""


class Record:
    def __init__(self, path=None, timeout_s=30):
        path = Path(path or default_record())
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        # transactions are explicit; the extension may call from more than one thread, one call at a time
        self.db = sqlite3.connect(path, timeout=timeout_s, isolation_level=None, check_same_thread=False)
        self.db.execute(f"pragma busy_timeout = {int(timeout_s * 1000)}")
        self.owner = f"{_me()}:{secrets.token_hex(4)}"  # what this record's claims say: its process and itself
        _OPEN.add(self.owner)
        self._migrate()

    # -- schema

    def _migrate(self):
        with self._write():
            version = self.db.execute("pragma user_version").fetchone()[0]
            if version > SCHEMA:
                raise RuntimeError(f"{self.path} was written by a newer cognitive3d-isaac (schema {version})")
            if version < 1:
                self._script(_V1)
            if version < 2:
                have = {r[1] for r in self.db.execute("pragma table_info(files)")}
                for name, kind in _V2_COLUMNS:
                    if name not in have:
                        self.db.execute(f"alter table files add column {name} {kind}")
                self._script(_V2)
            if version < 3:
                self.db.execute("alter table paths add column note text")
                self.db.execute("alter table files add column hold text")
            if version < 4:
                self.db.execute("alter table files add column progress text")  # "2/3": episodes sent of all
            if version < 5:
                self.db.execute("alter table sessions add column state text")  # 'sending' until its last part
            if version < 6:  # the scene the panel lists a file under, from its header ("" when it has none)
                self.db.execute("alter table files add column scene_name text")
                self.db.execute("alter table files add column snapshot text")  # an Episode Recorder file's stage
            if version < 7:  # each episode's own status in the panel
                self.db.execute("alter table files add column episode_keys text")  # JSON, from the header
                self.db.execute("alter table sessions add column listed real")  # C3D listed it, with all its samples
            if version < 8:  # a file taken off the panel's list
                self.db.execute("alter table paths add column removed real")
            if version < 2:
                self._v1_rows()  # once every column is there
            self.db.execute(f"pragma user_version = {SCHEMA}")

    def _script(self, sql):
        """Each statement in turn: executescript would commit the migration's transaction first."""
        for statement in sql.split(";"):
            if statement.strip():
                self.db.execute(statement)

    def _v1_rows(self):
        """The first layout's rows: sending/sent become uploading at that stage, the sessions move to their table, and each
        file's path becomes a path row."""
        self.db.execute("update files set stage = status, status = 'uploading' where status in ('sending', 'sent')")
        for h, path, scene, sessions in self.db.execute(
                "select hash, path, scene, sessions from files").fetchall():
            if sessions:
                self._put_sessions(h, json.loads(scene) if scene else None, json.loads(sessions))
            if path:
                self.db.execute("insert or ignore into paths (path, hash, first_seen, last_seen) values (?, ?, ?, ?)",
                                (path, h, time.time(), time.time()))
        self.db.execute("update files set sessions = null")

    class _Tx:
        def __init__(self, db):
            self.db = db

        def __enter__(self):
            self.db.execute("begin immediate")
            return self.db

        def __exit__(self, kind, *a):
            self.db.execute("rollback" if kind else "commit")

    def _write(self):
        return self._Tx(self.db)

    # -- scenes and models

    def scene_id(self, key):
        r = self.db.execute("select scene_id from scenes where key = ?", (key,)).fetchone()
        return r[0] if r else None

    def version(self, scene_id, content):
        return self.db.execute("select version, version_id from scene_versions where scene_id = ? and content = ?",
                               (scene_id, content)).fetchone()

    def sent(self, scene_id, version, mesh):
        return self.db.execute("select 1 from scene_models where scene_id = ? and version = ? and mesh = ?",
                               (scene_id, version, mesh)).fetchone() is not None

    def fill_scene_names(self):
        """Files uploaded before files knew their scene take the name of the C3D scene they went into, from
        the scenes table. -> how many were filled."""
        names = dict(self.db.execute("select scene_id, name from scenes where name is not null").fetchall())
        filled = []
        for h, scene in self.db.execute("select hash, scene from files where scene_name is null and scene is not null"
                                        ).fetchall():
            name = names.get((json.loads(scene) or {}).get("scene_id"))
            if name:
                filled.append((name, h))
        if filled:
            with self._write():
                self.db.executemany("update files set scene_name = ? where hash = ? and scene_name is null", filled)
        return len(filled)

    def unread(self):
        """-> [(hash, a path it was seen at)] for files whose header hasn't been read for their scene, or (not uploaded
        yet) for their episodes."""
        return self.db.execute("select f.hash, min(p.path) from files f join paths p on p.hash = f.hash "
                               "where f.scene_name is null or (f.episode_keys is null and f.status not in "
                               "('uploaded', 'skipped')) group by f.hash").fetchall()

    def models_in(self, scene_id, version):
        """The model meshes recorded as sent into this scene version."""
        return [m for (m,) in self.db.execute("select mesh from scene_models where scene_id = ? and version = ? "
                                               "order by mesh", (scene_id, version))]

    def put_scene(self, key, scene_id, name):
        with self._write():
            self.db.execute("insert or replace into scenes values (?, ?, ?)", (key, scene_id, name))

    def put_version(self, scene_id, content, version, version_id):
        with self._write():
            self.db.execute("insert or replace into scene_versions values (?, ?, ?, ?)",
                            (scene_id, content, version, version_id))

    def put_sent(self, scene_id, version, mesh):
        with self._write():
            self.db.execute("insert or ignore into scene_models values (?, ?, ?)", (scene_id, version, mesh))

    # -- paths

    def see(self, path, folder=None):
        """The content hash of the file at `path`, hashed only when its size or mtime changed since it was last
        seen there; the path is recorded either way. A path taken off the list is listed again once it holds other
        content: a new recording written there."""
        path = Path(path)
        st = path.stat()
        key = str(path.absolute())
        row = self.db.execute("select hash, size, mtime_ns, last_seen, folder from paths where path = ?",
                              (key,)).fetchone()
        now = time.time()
        if row and row[0] and row[1] == st.st_size and row[2] == st.st_mtime_ns:
            if now - (row[3] or 0) > 600 or (folder and folder != row[4]):
                with self._write():
                    self.db.execute("update paths set last_seen = ?, folder = coalesce(?, folder) where path = ?",
                                    (now, folder, key))
            return row[0]
        h = file_sha256(path)
        with self._write():
            self.db.execute("""insert into paths (path, hash, size, mtime_ns, folder, first_seen, last_seen)
                               values (?, ?, ?, ?, ?, ?, ?)
                               on conflict (path) do update set hash = excluded.hash, size = excluded.size,
                                 mtime_ns = excluded.mtime_ns, folder = coalesce(excluded.folder, folder),
                                 last_seen = excluded.last_seen, note = null,
                                 removed = case when hash = excluded.hash then removed end""",
                            (key, h, st.st_size, st.st_mtime_ns, folder, now, now))
        return h

    def pending(self, path, folder=None, note="still writing"):
        """A file found but not finished: listed with this note, hashed once it is."""
        path = Path(path)
        st = path.stat()
        now = time.time()
        with self._write():
            self.db.execute("""insert into paths (path, hash, size, mtime_ns, folder, first_seen, last_seen, note)
                               values (?, '', ?, ?, ?, ?, ?, ?)
                               on conflict (path) do update set hash = '', size = excluded.size,
                                 mtime_ns = excluded.mtime_ns, folder = coalesce(excluded.folder, folder),
                                 last_seen = excluded.last_seen, note = excluded.note""",
                            (str(path.absolute()), st.st_size, st.st_mtime_ns, folder, now, now, note))

    def remove(self, path):
        """Takes the file at `path` off the list. One that isn't uploaded is held, so it isn't uploaded
        unless asked for by name. The file itself and what Cognitive3D holds of it stay. A file being uploaded, or
        claimed by an uploader about to send it, is refused (ValueError)."""
        key, now = str(Path(path).absolute()), time.time()
        with self._write():
            row = self.db.execute("""select p.hash, f.status, f.claimed_by, f.claimed_at from paths p
                                     left join files f on f.hash = p.hash and p.hash != '' where p.path = ?""",
                                  (key,)).fetchone()
            if row is None:
                raise KeyError(f"{key} isn't on the list")
            h, status, claim, at = row
            if status == "uploading" or (claim and _alive(claim, at, now)):
                raise ValueError(f"{Path(key).name} is being uploaded: remove it once it's done")
            self.db.execute("update paths set removed = ? where path = ?", (now, key))
            if h and status != "uploaded":
                self._upsert(h, {"status": "new", "hold": "removed", "reason": REMOVED, "next_try": None})

    def paths_of(self, file_hash):
        return [r[0] for r in self.db.execute("select path from paths where hash = ? order by first_seen",
                                              (file_hash,))]

    def listing(self, folder=None):
        """[{path, hash, status, label, reason, episodes, title, size, sessions, folder, recorder, scene_name, snapshot,
        scene, updated_at}], one per known path not taken off the list, newest first; under `folder` when given.
        scene_name is None until the file's header has been read, "" when it names no scene."""
        q = """select p.path, p.hash, f.status, coalesce(f.reason, p.note), f.episodes, f.title,
                      coalesce(f.size, p.size), (select count(*) from sessions s where s.hash = p.hash and s.state is null),
                      p.folder, f.recorder, f.scene_name, f.snapshot, f.scene, f.updated_at
               from paths p left join files f on f.hash = p.hash and p.hash != ''
               where p.removed is null"""
        args = ()
        if folder is not None:
            root = str(Path(folder).absolute()).rstrip("/")
            q += " and (p.path = ? or p.path like ? escape '\\')"
            args = (root, root.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%")
        out = []
        for (path, h, status, reason, episodes, title, size, n, folder, recorder, scene_name, snapshot, scene,
             updated_at) in self.db.execute(q + " order by p.last_seen desc", args):
            status = status or "new"
            out.append({"path": path, "hash": h, "status": status, "label": STATUS_LABEL[status], "reason": reason,
                        "episodes": episodes, "title": title, "size": size, "sessions": n, "folder": folder,
                        "recorder": recorder, "scene_name": scene_name, "snapshot": snapshot,
                        "scene": json.loads(scene) if scene else None, "updated_at": updated_at})
        return out

    # -- files

    def file(self, file_hash):
        """-> the file's row as a dict (scene decoded, its sessions from their table), or None."""
        r = self.db.execute(f"select {', '.join(FILE_FIELDS)} from files where hash = ?", (file_hash,)).fetchone()
        if r is None:
            return None
        row = dict(zip(FILE_FIELDS, r))
        for k in JSON_FIELDS:
            row[k] = json.loads(row[k]) if row[k] else None
        row["sessions"] = self.sessions_of(file_hash)
        return row

    def put_file(self, file_hash, **fields):
        """Sets these fields on the file's row, making it if needed."""
        bad = set(fields) - set(FILE_FIELDS)
        if bad:
            raise KeyError(f"no such file fields: {sorted(bad)}")
        if "status" in fields and fields["status"] not in STATUS_LABEL:
            raise ValueError(f"no such status: {fields['status']}")
        fields = {k: json.dumps(v) if k in JSON_FIELDS and v is not None else v for k, v in fields.items()}
        with self._write():
            self._upsert(file_hash, fields)

    def _upsert(self, file_hash, fields):
        self.db.execute("insert or ignore into files (hash, status) values (?, 'new')", (file_hash,))
        sets = "".join(f"{k} = ?, " for k in fields) + "updated_at = ?"
        self.db.execute(f"update files set {sets} where hash = ?", (*fields.values(), time.time(), file_hash))

    def claim(self, file_hash):
        """Takes the file for this process: True, unless another live process is uploading it."""
        now = time.time()
        with self._write():
            r = self.db.execute("select status, claimed_by, claimed_at from files where hash = ?",
                                (file_hash,)).fetchone()
            if r and r[0] == "uploading" and r[1] != self.owner and _alive(r[1], r[2], now):
                return False
            self._upsert(file_hash, {"claimed_by": self.owner, "claimed_at": now})
            return True

    def claimed_by(self, file_hash):
        r = self.db.execute("select claimed_by from files where hash = ?", (file_hash,)).fetchone()
        return r[0] if r else None

    def release(self, file_hash):
        with self._write():
            self.db.execute("update files set claimed_by = null, claimed_at = null where hash = ? and claimed_by = ?",
                            (file_hash, self.owner))

    def heartbeat(self, file_hash):
        with self._write():
            self.db.execute("update files set claimed_at = ? where hash = ? and claimed_by = ?",
                            (time.time(), file_hash, self.owner))

    def later(self, file_hash, reason):
        """A try that should come again: back in the queue, after the next wait in RETRY_AFTER_S."""
        with self._write():
            r = self.db.execute("select attempts from files where hash = ?", (file_hash,)).fetchone()
            attempts = (r[0] or 0) + 1 if r else 1
            wait = RETRY_AFTER_S[min(attempts, len(RETRY_AFTER_S)) - 1]
            self._upsert(file_hash, {"status": "queued", "reason": reason, "attempts": attempts,
                                     "next_try": time.time() + wait, "queued_at": time.time()})

    def queue(self, file_hash):
        with self._write():
            self._upsert(file_hash, {"status": "queued", "queued_at": time.time(), "next_try": None, "attempts": 0,
                                     "hold": None, "reason": None})

    def hold(self, file_hash, reason):
        """A Not uploaded file that waits for one confirmation before it goes up."""
        with self._write():
            self._upsert(file_hash, {"status": "new", "hold": "confirm", "reason": reason})

    def path_row(self, path):
        r = self.db.execute("select hash, size, mtime_ns, folder, note from paths where path = ?",
                            (str(Path(path).absolute()),)).fetchone()
        return dict(zip(("hash", "size", "mtime_ns", "folder", "note"), r)) if r else None

    def due(self, now=None):
        """Queued files whose wait is over, oldest first."""
        now = time.time() if now is None else now
        return [r[0] for r in self.db.execute(
            "select hash from files where status = 'queued' and (next_try is null or next_try <= ?) "
            "order by queued_at, hash", (now,))]

    def resume(self):
        """After a restart: uploads no live process holds go back to the queue. A file whose sessions were all sent
        keeps its stage, so its next try only reads back. -> how many went back."""
        now, n = time.time(), 0
        with self._write():
            for h, claim, at in self.db.execute(
                    "select hash, claimed_by, claimed_at from files where status = 'uploading'").fetchall():
                if claim and _alive(claim, at, now) and claim != self.owner:
                    continue
                self.db.execute("update files set status = 'queued', claimed_by = null, claimed_at = null, "
                                "queued_at = coalesce(queued_at, ?), next_try = null, "
                                "stage = case when stage = 'sent' then 'sent' else null end where hash = ?", (now, h))
                n += 1
        return n

    # -- sessions

    def _put_sessions(self, file_hash, scene, sessions):
        self.db.execute("delete from sessions where hash = ?", (file_hash,))
        for s in sessions:
            self._put_session(file_hash, scene, s)

    def _put_session(self, file_hash, scene, s, state=None):
        self.db.execute("insert or replace into sessions (id, hash, episode, piece, name, samples, scene_id, version, "
                        "state) values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (s["id"], file_hash, s.get("episode"), s.get("piece", 1), s.get("name"),
                         json.dumps(s.get("samples") or {}), (scene or {}).get("scene_id"),
                         (scene or {}).get("version"), state))

    def put_sessions(self, file_hash, scene, sessions):
        """The file's sessions as sent: [{id, name, episode, piece, samples}], replacing any before."""
        with self._write():
            self._put_sessions(file_hash, scene, sessions)

    def begin_session(self, file_hash, scene, s):
        """A session whose parts start to go: C3D may list it cut off, so it's not taken as sent until add_session."""
        with self._write():
            self._put_session(file_hash, scene, s, "sending")

    def add_session(self, file_hash, scene, s):
        """One session, once C3D has accepted its last part, so a restart sends only the rest."""
        with self._write():
            self._put_session(file_hash, scene, s)

    def sent_in(self, file_hash, scene_id, version):
        """-> {episode key: session} for the file's sessions recorded as sent into this scene version."""
        return {e: {"id": i, "episode": e, "piece": p, "name": n, "samples": json.loads(s or "{}")}
                for i, e, p, n, s in self.db.execute(
                    "select id, episode, piece, name, samples from sessions where hash = ? and scene_id = ? and "
                    "version = ? and state is null order by rowid", (file_hash, scene_id, version))}

    def begun(self, file_hash):
        """-> the episode keys of the file's sessions whose parts started to go but not all were accepted."""
        return {e for (e,) in self.db.execute("select episode from sessions where hash = ? and state = 'sending'",
                                              (file_hash,))}

    def doubt(self, file_hash):
        """The file's sessions may mix two versions of it (it changed in place while they went): taken as begun, not
        sent, so the next upload of its content sends them again under the same ids, over C3D's copy."""
        with self._write():
            self.db.execute("update sessions set state = 'sending', listed = null where hash = ?", (file_hash,))

    def begun_ids(self, ids):
        """-> those of these session ids that started to go, from any file, and weren't all accepted."""
        ids = list(ids)
        return {i for (i,) in self.db.execute(
            f"select id from sessions where state = 'sending' and id in ({', '.join('?' * len(ids))})", ids)}

    def sessions_of(self, file_hash):
        """The file's sessions sent whole, each with listed: whether C3D listed it with all its samples."""
        return [{"id": i, "episode": e, "piece": p, "name": n, "samples": json.loads(s or "{}"), "listed": bool(l)}
                for i, e, p, n, s, l in self.db.execute(
                    "select id, episode, piece, name, samples, listed from sessions where hash = ? and state is null "
                    "order by rowid",
                    (file_hash,))]

    def mark_listed(self, file_hash, session_id):
        """C3D lists this session with all its samples: its episode shows as uploaded."""
        with self._write():
            self.db.execute("update sessions set listed = ? where hash = ? and id = ?", (time.time(), file_hash,
                                                                                         session_id))

    def listed_ids(self, file_hash):
        return {i for (i,) in self.db.execute("select id from sessions where hash = ? and listed is not null",
                                              (file_hash,))}

    def session(self, session_id):
        """-> {id, hash, episode, piece, name, scene_id, version, paths} for a session sent from here, or None."""
        r = self.db.execute("select id, hash, episode, piece, name, scene_id, version from sessions where id = ?",
                            (session_id,)).fetchone()
        if r is None:
            return None
        out = dict(zip(("id", "hash", "episode", "piece", "name", "scene_id", "version"), r))
        out["paths"] = self.paths_of(out["hash"])
        return out

    # -- the server and project the upload state is for

    def target(self):
        """-> {"api", "project"} the upload state belongs to, or None before the first upload."""
        return self.setting("target")

    def switch_to(self, api, project):
        """Makes the upload state this server's and project's. The first one takes the record as it stands. Another
        one: files sent, queued or failed wait for one confirmation (status new, held, SWITCHED), and the sessions and
        scenes known for the old one are forgotten. -> the hashes now waiting. Raises TargetError while another live
        process is uploading, so no upload is cut in half."""
        new = {"api": str(api).rstrip("/"), "project": int(project)}
        now, held = time.time(), []
        with self._write():
            r = self.db.execute("select value from settings where key = 'target'").fetchone()
            old = json.loads(r[0]) if r else None
            if old == new:
                return []
            if old is not None:
                for claim, at in self.db.execute(
                        "select claimed_by, claimed_at from files where status = 'uploading'").fetchall():
                    if claim and claim != self.owner and _alive(claim, at, now):
                        raise TargetError(f"another process ({claim}) is uploading to the other server or project; "
                                          "this one takes over once it's done")
                gone = "status in ('uploaded', 'failed', 'queued', 'uploading')"
                held =[h for (h,) in self.db.execute(f"select hash from files where {gone}")]
                # a file taken off the list stays out of the question
                off = ("exists (select 1 from paths p where p.hash = files.hash) and not exists "
                       "(select 1 from paths p where p.hash = files.hash and p.removed is null)")
                self.db.execute(f"""update files set status = 'new', hold = case when {off} then 'removed'
                                      else 'confirm' end, reason = case when {off} then ? else ? end, stage = null,
                                      scene = null, sessions = null, attempts = 0, next_try = null, queued_at = null,
                                      claimed_by = null, claimed_at = null, progress = null, updated_at = ?
                                    where {gone}""", (REMOVED, SWITCHED, now))
                for table in UPLOAD_STATE:
                    self.db.execute(f"delete from {table}")
            self.db.execute("insert or replace into settings values ('target', ?)", (json.dumps(new),))
        return held

    def switched(self):
        """-> hashes of files waiting to go to this server and project after a switch, oldest first."""
        return [h for (h,) in self.db.execute("select hash from files where status = 'new' and hold = 'confirm' "
                                              "and reason = ? order by updated_at, hash", (SWITCHED,))]

    def leave_switched(self):
        """Leave them: they stay held, out of the question, and Upload still sends each."""
        with self._write():
            self.db.execute("update files set reason = ? where status = 'new' and hold = 'confirm' and reason = ?",
                            (LEFT, SWITCHED))

    # -- folders and settings

    def put_folder(self, path, pattern="**/*.hdf5", mode="auto"):
        with self._write():
            self.db.execute("""insert into folders values (?, ?, ?, ?)
                               on conflict (path) do update set pattern = excluded.pattern, mode = excluded.mode""",
                            (str(Path(path).absolute()), pattern, mode, time.time()))

    def remove_folder(self, path):
        with self._write():
            self.db.execute("delete from folders where path = ?", (str(Path(path).absolute()),))

    def folders(self):
        return [dict(zip(("path", "pattern", "mode", "added_at"), r))
                for r in self.db.execute("select path, pattern, mode, added_at from folders order by added_at")]

    def setting(self, key, default=None):
        r = self.db.execute("select value from settings where key = ?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    def put_setting(self, key, value):
        with self._write():
            self.db.execute("insert or replace into settings values (?, ?)", (key, json.dumps(value)))

    def requeue(self, file_hash):
        """An upload this record's uploader stopped part way (the extension turned off or reloaded): back in
        the queue, as resume() puts one back after a restart; what was sent stays recorded, so only the rest goes."""
        with self._write():
            self.db.execute("update files set status = 'queued', claimed_by = null, claimed_at = null, next_try = null, "
                            "progress = null, stage = case when stage = 'sent' then 'sent' else null end "
                            "where hash = ? and claimed_by = ?", (file_hash, self.owner))

    def close(self):
        _OPEN.discard(self.owner)
        self.db.close()
