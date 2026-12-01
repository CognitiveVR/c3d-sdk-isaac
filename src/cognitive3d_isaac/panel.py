"""The extension panel's logic, without Kit: what the Uploads, Import and Settings tabs show and what their buttons do
(the window hides Import for now), and the worker that uploads in the background. The window
(exts/cognitive3d.isaac) only draws this; CI tests drive it.

    panel = Panel()                  # the UI thread's own connection to the record
    worker = Worker(); worker.start()  # the folder watcher and the uploads, in a thread of their own
    panel.rows(); panel.act(row); worker.poke()
    target, report = Panel().import_sessions(tag="good", out="~/imports")  # in a thread, with its own Panel
"""
import collections
import re
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import account as A
from .state import Record, TargetError
from .watcher import DEFAULT_PATTERN, Watcher, read_unread

RECORDER = {"isaaclab": "Isaac Lab", "episode_recorder": "Episode Recorder"}
COLOR = {"uploaded": "good", "uploading": "busy", "queued": "idle", "new": "idle", "skipped": "idle", "failed": "bad"}
MODELS = ("full", "boxes", "off")
MODES = ("auto", "manual")
IMPORT_COLOR = {"copied": "good", "rebuilt": "good", "skipped": "idle", "failed": "bad"}
IMPORT_STAMP = "%Y%m%d-%H%M%S"
# an episode's or a file's status icon, as Dropbox's file icons; a file shows the first of its episodes' in
# this order, as a Dropbox folder shows the state of what's in it
STATES = ("failed", "uploading", "processing", "queued", "held", "uploaded")
MODELS_WAIT = "Queued: waiting for its scene's models"
PROCESSING = "Processing in Cognitive3D: it lists a session 1 to 2 minutes after it's sent"
BUILDING = ("building", "models")  # a file's stages while its scene's models are built, then sent


@dataclass(frozen=True)
class Episode:
    name: str
    session_id: str | None  # None until it's sent
    link: str | None
    episode: str | None = None  # the recorder's key for it (demo_0, ...)
    state: str = "uploaded"  # one of STATES
    why: str = ""  # its status icon's tooltip


@dataclass(frozen=True)
class Row:
    path: str
    hash: str
    name: str
    recorder: str
    episodes: int | None
    status: str
    label: str  # "Uploading 2/3" while it goes up
    color: str  # good | busy | idle | bad
    reason: str | None
    action: str | None  # "Upload", "Retry", "Open in C3D" or None
    sessions: tuple = ()
    shown: str = ""  # the path under its watched folder
    scene_name: str | None = None  # None until its header is read, "" when it names no scene
    snapshot: str | None = None  # an Episode Recorder file's stage
    scene: dict | None = None  # the C3D scene version its sessions are in
    updated_at: float | None = None
    waiting: tuple = ()  # Episodes not sent yet, after `sessions`
    state: str = ""  # its status icon: one of STATES, its episodes' summed up
    why: str = ""  # the icon's tooltip
    stage: str | None = None  # building, models, sending or sent, while it uploads
    progress: str | None = None  # how far that stage is: "preparing 3/10", "1/2"


@dataclass(frozen=True)
class Scene:
    """An Uploads group: one C3D scene (an Isaac Lab task, or an Episode Recorder stage folder by name), or with name ""
    the files not read yet."""
    name: str
    recorder: str  # "Isaac Lab task", "Episode Recorder" or ""
    version: int | None  # in C3D; None before the first upload
    models: tuple  # "franka (full)", ...
    files: tuple  # Rows, newest first
    sessions: int
    last_upload: float | None
    link: str | None  # the dashboard's page for the scene version
    snapshot: str | None  # the stage Open in Isaac Sim opens (Episode Recorder)
    state: str = ""  # "building" (its models) or "uploading" (them), else ""
    why: str = ""  # that state's tooltip


@dataclass(frozen=True)
class ImportRow:
    session: str
    name: str
    status: str  # copied | rebuilt | skipped | failed
    label: str
    color: str
    why: str | None
    output: str | None


def _count(text):
    """ "preparing 1876/2180" -> "preparing 1,876 of 2,180"; "3/5" -> "3 of 5"."""
    m = re.fullmatch(r"(?:(\w+) )?(\d+)/(\d+)", text or "")
    if not m:
        return text or ""
    words, done, total = m.groups()
    return (f"{words} " if words else "") + f"{int(done):,} of {int(total):,}"


def _models_state(files):
    """(state, why) of a scene's models while a file of it builds them or sends them, else ("", "")."""
    for f in files:
        if f.stage == "building":
            return "building", "Building models" + (f": {_count(f.progress)}" if f.progress else "")
        if f.stage == "models":
            return "uploading", "Uploading models" + (f": {_count(f.progress)}" if f.progress else "")
    return "", ""


def plain(reason):
    """A reason as the panel shows it: without the command a terminal user would run, "(c3d-isaac ...)"."""
    return re.sub(r"\s*\(c3d-isaac [^)]*\)", "", reason or "").strip()


def _file_state(r):
    """A file's status icon when it lists no episodes: still being written, or not read yet."""
    return {"uploaded": "uploaded", "uploading": "uploading", "queued": "queued", "failed": "failed"}.get(
        r["status"], "queued" if not r["hash"] else "held")


def search(scenes, text):
    """The Uploads list narrowed to what matches text, case aside: a scene whose name has it, with all its
    files; else its files whose path in their folder has it, with all their episodes; else a file's episodes whose
    name has it (the recorder's key its row shows, or its session's name or id), under their file. Copies, narrowed,
    so the counts in the headers count what's shown. Blank text keeps everything."""
    q = (text or "").strip().casefold()
    if not q:
        return list(scenes)

    def hit(e):
        return any(q in (n or "").casefold() for n in (e.episode, e.name, e.session_id))

    out = []
    for s in scenes:
        if s.name and q in s.name.casefold():
            out.append(s)
            continue
        files = []
        for f in s.files:
            if q in (f.shown or f.name).casefold():
                files.append(f)
            elif any(hit(e) for e in f.sessions + f.waiting):
                files.append(replace(f, sessions=tuple(e for e in f.sessions if hit(e)),
                                     waiting=tuple(e for e in f.waiting if hit(e))))
        if files:
            out.append(replace(s, files=tuple(files)))
    return out


def model_label(mesh):
    """A model's mesh name as the panel shows it: ur10_instanceable_boxes_e5dfba97 -> ur10_instanceable (boxes),
    franka_3b0c9a1e -> franka (full). Boxes adds _boxes before the content hash (models/build.py); full adds nothing."""
    m = re.fullmatch(r"(.+?)(_boxes)?_[0-9a-f]{8}", mesh)
    return f"{m[1]} ({'boxes' if m[2] else 'full'})" if m else mesh


class Panel:
    ACCOUNT_TTL_S = 3  # the window asks every second; the OS keyring is read at most this often

    def __init__(self, record_path=None, *, env=None, kr=None, use_keyring=True):
        self.record = Record(record_path)
        self.env, self.kr, self.use_keyring = env, kr, use_keyring
        self._account = (0.0, None)
        self.record.fill_scene_names()  # files from before files knew their scene: their scene, as the record knows it

    def close(self):
        self.record.close()

    # -- account

    def account(self):
        """-> (Account or None, what to say about it)."""
        at, cached = self._account
        if cached is not None and time.monotonic() - at < self.ACCOUNT_TTL_S:
            return cached
        self._account = (time.monotonic(), self._load_account())
        return self._account[1]

    def _load_account(self):
        try:
            acct = A.load(self.record, env=self.env, kr=self.kr, use_keyring=self.use_keyring)
        except A.SignInError as e:
            return None, str(e)
        missing = acct.missing(plain=True)
        if missing:
            keys = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
            return acct, f"Uploads need {keys}: enter {'it' if len(missing) == 1 else 'them'} below"
        if acct.missing():
            return acct, "C3D didn't accept the keys: run Check below to see why"
        name = f"{acct.project_name} (project {acct.project_id})" if acct.project_name else f"project {acct.project_id}"
        where = "from environment variables" if acct.sources.get("developer") == "environment" else "saved"
        return acct, f"Uploading to {name}; keys {where}"

    def ready(self):
        """Whether the keys are all there: uploads can go."""
        acct, _ = self.account()
        return acct is not None and not acct.missing()

    def keys_note(self):
        """What the Uploads tab says while uploads can't go: which keys to enter."""
        acct, said = self.account()
        if acct is None:
            return said
        missing = acct.missing(plain=True)
        if not missing:
            return "Run Check in Settings: Cognitive3D didn't accept the keys."
        keys = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
        return f"Uploads need {keys}: enter {'it' if len(missing) == 1 else 'them'} in Settings > API keys below."

    def save_keys(self, dev_key, app_key):
        """Checks the Developer Key and the Application Key with C3D and keeps them. -> the Account; raises
        account.SignInError with what to say."""
        self._account = (0.0, None)
        return A.save_keys(self.record, dev_key, app_key, env=self.env, kr=self.kr, use_keyring=self.use_keyring)

    def key_states(self):
        """Settings > API keys' status icons: {"developer" | "application" | "org": (state, why)}, state one of missing,
        valid, invalid, unknown (Cognitive3D didn't answer). Asks Cognitive3D, as Check does: call it off the UI
        thread."""
        from . import doctor as D

        try:
            acct = A.load(self.record, env=self.env, kr=self.kr, use_keyring=self.use_keyring)
        except A.SignInError as e:
            return {k: ("invalid", str(e)) for k in ("developer", "application", "org")}
        out = {k: ("missing", "not saved, and no environment variable sets it")
               for k, v in (("developer", acct.dev_key), ("application", acct.app_key), ("org", acct.read_key)) if not v}
        if acct.dev_key and acct.project_id is None:
            try:
                A.project_for(A.base_url(acct.data_host), acct.dev_key)
            except A.SignInError as e:
                out["developer"] = ("invalid", str(e))
            except OSError as e:
                out["developer"] = ("unknown", f"Cognitive3D didn't answer: {e}")
        if acct.project_id is not None and acct.dev_key and acct.app_key:
            for c in D._data(acct, time.time, plain=True):
                kind = "developer" if c.name == "Developer Key" else "application" if c.name.startswith(
                    "Application Key") else None
                if c.name == "data host" and c.level == "fatal":
                    out.setdefault("developer", ("unknown", c.detail))
                    out.setdefault("application", ("unknown", c.detail))
                elif kind:
                    state = {"ok": "valid", "fatal": "invalid"}.get(c.level, "unknown")
                    out[kind] = (state, c.detail if state != "unknown" else f"not checked: {c.detail}")
        if acct.read_key and acct.project_id is not None:
            for c in D._reads(acct, plain=True):
                if c.name == "API host" and c.level == "fatal":
                    out["org"] = ("unknown", c.detail)
                elif c.name != "API host":
                    out["org"] = ({"ok": "valid", "fatal": "invalid"}.get(c.level, "unknown"), c.detail)
        elif acct.read_key:
            out["org"] = ("unknown", "checked once the Developer Key names the project")
        for k in ("developer", "application"):
            out.setdefault(k, ("unknown", "checked once both project keys are in"))
        return out

    def server(self):
        """Settings > Server: -> (API host, data host, "environment" | "default" | "settings")."""
        return A.server(self.record, self.env)

    def set_server(self, api_host):
        """-> (API host, data host); raises account.SignInError with what to say. Keys stay with their host."""
        self._account = (0.0, None)
        return A.save_host(self.record, api_host, env=self.env)

    def default_server(self):
        """Cognitive3D's own server again, and the keys saved for it."""
        return self.set_server(A.DEFAULT_HOSTS[1])

    # -- Uploads tab

    def watching(self):
        folders = self.record.folders()
        if not folders:
            return "No folders watched yet: add one in Settings"
        parts = [f"{Path(f['path']).name or f['path']} ({f['mode']})" for f in folders]
        return f"Watching {len(folders)} folder{'s' if len(folders) > 1 else ''}: " + ", ".join(parts)

    def rows(self):
        acct, _ = self.account()
        project = acct.project_id if acct and acct.project_id else None
        target = self.record.target()
        if project and target and target != {"api": A.base_url(acct.api_host).rstrip("/"), "project": project}:
            project = None  # the sessions listed are another server's or project's, until the worker switches
        out = []
        for r in self.record.listing():
            file = self.record.file(r["hash"]) if r["hash"] else None
            status = r["status"]
            label = r["label"]
            stage = (file or {}).get("stage") if status == "uploading" else None
            if stage in BUILDING:
                label = MODELS_WAIT
            elif stage == "encoding":  # its cameras, in an Isaac Sim of their own, before any session goes
                label = "Encoding camera images" + (f": {_count(file.get('progress'))}" if file.get("progress") else "")
            elif stage == "sent":
                label = "Processing in Cognitive3D"
            elif status == "uploading" and file and file.get("progress"):
                label = f"Uploading {file['progress']}"
            sessions, waiting = self._episodes(r, file, acct, project)
            if status == "uploaded":
                action = "Open in C3D" if sessions and sessions[0].link else None
            elif status == "failed":
                action = "Retry"
            elif status == "new" and r["hash"] and (file or {}).get("hold") != "empty":  # finished, with episodes
                action = "Upload"
            else:
                action = None
            try:
                shown = str(Path(r["path"]).relative_to(r["folder"])) if r.get("folder") else Path(r["path"]).name
            except ValueError:
                shown = Path(r["path"]).name
            reason = r["reason"] if status != "uploaded" and stage not in BUILDING else None
            eps = sessions + waiting
            state = next((x for x in STATES if any(e.state == x for e in eps)), None) or _file_state(r)
            why = label + (f": {plain(reason)}" if reason else "")
            out.append(Row(r["path"], r["hash"], Path(r["path"]).name, RECORDER.get((file or {}).get("recorder"), "-"),
                           r["episodes"], status, label, COLOR[status], reason, action, sessions, shown,
                           r.get("scene_name"), r.get("snapshot"), r.get("scene"), r.get("updated_at"), waiting, state,
                           why, stage, (file or {}).get("progress") if stage else None))
        return out

    def _episodes(self, r, file, acct, project):
        """-> (the file's sessions sent, its episodes not sent yet), each with its own status: uploaded once
        C3D lists it with all its samples; uploading while it goes, or sent and not listed yet; queued; held (waits for
        Upload); failed."""
        status, reason = r["status"], plain(r["reason"])
        file = file or {}
        sent = []
        for s in file.get("sessions") or []:
            link = A.replay_link(acct.api_host, project, s["id"]) if project else None
            if status == "uploaded" or s.get("listed"):
                state, why = "uploaded", "Uploaded: Cognitive3D lists it"
            elif status == "failed":
                state, why = "failed", f"Failed: {reason}" if reason else "Failed"
            else:  # sent: Cognitive3D lists it once it has merged it
                state, why = "processing", PROCESSING + (f" ({reason})" if reason and reason.startswith("sent;") else "")
            sent.append(Episode(s["name"] or s["id"], s["id"], link, s.get("episode"), state, why))
        done = {e.episode for e in sent}
        going = self.record.begun(r["hash"]) if r["hash"] and status == "uploading" else set()
        waiting = []
        for key in file.get("episode_keys") or []:
            if key in done:
                continue
            if key in going:
                state, why = "uploading", "Uploading"
            elif status == "uploading" and file.get("stage") in BUILDING:
                state, why = "queued", MODELS_WAIT
            elif status == "uploading":
                state, why = "queued", "Queued: goes up after the episodes before it"
            elif status == "queued":
                state, why = "queued", "Queued" + (f": {reason}" if reason else "")
            elif status == "failed":
                state, why = "failed", f"Failed: {reason}" if reason else "Failed"
            elif status == "uploaded":
                state, why = "uploaded", "Uploaded"
            else:
                state, why = "held", "Not uploading: " + (reason or "waiting for Upload")
            waiting.append(Episode(key, None, None, key, state, why))
        return tuple(sent), tuple(waiting)

    def scenes(self):
        """The Uploads tab: one Scene per C3D scene name, the scene with the newest file first, then the files not read
        yet. Skipped files (not a recorder's) aren't listed."""
        acct, _ = self.account()
        rows = [r for r in self.rows() if r.status != "skipped"]
        groups, loose = {}, []
        for r in rows:
            (groups.setdefault(r.scene_name, []) if r.scene_name else loose).append(r)
        out = []
        for name, files in groups.items():
            refs = [f.scene for f in files if f.scene and f.scene.get("scene_id")]
            ref = max(refs, key=lambda x: x.get("version") or 0) if refs else None
            models = tuple(model_label(m) for m in self.record.models_in(ref["scene_id"], ref["version"])) if ref else ()
            link = (A.dashboard_scene_link(acct.api_host, ref["scene_id"], ref["version"])
                    if ref and acct is not None and acct.project_id else None)
            kind = next((f.recorder for f in files if f.recorder != "-"), "")
            uploaded = [f.updated_at for f in files if f.status == "uploaded" and f.updated_at]
            out.append(Scene(name, {"Isaac Lab": "Isaac Lab task"}.get(kind, kind), ref["version"] if ref else None,
                             models, tuple(files), sum(len(f.sessions) for f in files), max(uploaded, default=None),
                             link, next((f.snapshot for f in files if f.snapshot), None), *_models_state(files)))
        if loose:
            out.append(Scene("", "", None, (), tuple(loose), sum(len(f.sessions) for f in loose), None, None, None))
        return out

    def status_line(self):
        """On top of the Uploads tab: the project, the server, the folders, and what's going up."""
        acct, _ = self.account()
        if acct is not None and acct.project_id:
            parts = [f"{acct.project_name} (project {acct.project_id})" if acct.project_name else
                     f"project {acct.project_id}"]
        else:
            parts = ["no project yet"]
        api_host, _, source = self.server()
        parts.append("Cognitive3D" if source == "default" else api_host)
        n = len(self.record.folders())
        parts.append(f"watching {n} folder{'s' if n != 1 else ''}" if n else "no folders yet")
        counts = dict(self.record.db.execute("select status, count(*) from files where status in ('uploading', "
                                             "'queued') group by status").fetchall())
        if counts.get("uploading"):
            parts.append(f"uploading {counts['uploading']}")
        if counts.get("queued"):
            parts.append(f"{counts['queued']} queued")
        return " · ".join(parts)

    def set_up(self):
        """Keys and a folder are in: Settings can start closed."""
        return self.ready() and bool(self.record.folders())

    def act(self, row):
        """The row's button. Upload and Retry queue the file for the worker (and are its one confirmation). -> the
        link to open for Open in C3D, else None."""
        if row.action == "Open in C3D":
            return row.sessions[0].link
        if row.action in ("Upload", "Retry") and row.hash:
            self.record.queue(row.hash)
        return None

    def remove(self, row):
        """The row's Remove from list: the file leaves the list and, if it isn't uploaded, isn't uploaded.
        ValueError while it's being uploaded."""
        self.record.remove(row.path)

    @staticmethod
    def remove_question(row):
        """What the confirmation says before a row is removed."""
        says = (f"Remove {row.name} from the list? The file stays in its folder, and its sessions stay in "
                "Cognitive3D.")
        return says if row.status == "uploaded" else says + " It won't be uploaded."

    # -- Settings tab

    def folders(self):
        return self.record.folders()

    def add_folder(self, path, mode="auto", pattern=DEFAULT_PATTERN):
        """-> the finished files already in it that aren't uploaded: they wait for confirm() (or leave them)."""
        if not str(path).strip():
            raise ValueError("Enter a folder first")  # never the current directory by accident
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        return Watcher(self.record, None).add(path, mode, pattern)

    def confirm(self, paths):
        Watcher(self.record, None).confirm(paths)

    def switched(self):
        """After a switch to another server or project: -> what to ask about the files sent to the old one
        that the new one doesn't hold, or None when none wait."""
        n = len(self.record.switched())
        if not n:
            return None
        acct, _ = self.account()
        where = (f"{acct.project_name} (project {acct.project_id})" if acct and acct.project_name else
                 f"project {acct.project_id}" if acct and acct.project_id else "this project")
        return (f"{n} file{'s' if n > 1 else ''} went to another server or project before. Upload "
                f"{'them' if n > 1 else 'it'} to {where} too?")

    def confirm_switched(self):
        for h in self.record.switched():
            self.record.queue(h)

    def leave_switched(self):
        self.record.leave_switched()

    def set_mode(self, path, mode):
        f = {x["path"]: x for x in self.record.folders()}[str(Path(path).absolute())]
        self.record.put_folder(f["path"], f["pattern"], mode)

    def remove_folder(self, path):
        self.record.remove_folder(path)

    def models(self):
        return self.record.setting("models", "full")

    def set_models(self, mode):
        if mode not in MODELS:
            raise ValueError(f"models must be one of {MODELS}")
        self.record.put_setting("models", mode)

    def session_name(self):
        """The name every uploaded session gets ("" when sessions take their ids), as the ROS SDK's session_name."""
        return self.record.setting("session_name") or ""

    def set_session_name(self, text):
        """Trimmed; empty clears it. Raises ValueError over the length C3D keeps."""
        from .session.build import session_name

        self.record.put_setting("session_name", session_name(text))

    def task_packages(self):
        """The modules imported before an Isaac Lab file is read, so the user's own tasks are registered (the CLI's
        --task-package)."""
        return list(self.record.setting("task_packages") or [])

    def set_task_packages(self, text):
        """Module names, separated by commas or spaces; empty clears them. Raises ValueError for a folder, a file or
        anything else that isn't a module name. Nothing is imported here: Check does that."""
        from .readers.isaac_lab_task import package_names

        self.record.put_setting("task_packages", package_names(text))

    def check(self):
        from . import doctor

        return doctor.run(self.record, env=self.env, kr=self.kr, use_keyring=self.use_keyring, plain=True)

    # -- Import tab

    def org_key(self):
        """-> (what to say about the organization key, whether it can be replaced here), or None when there's none."""
        acct, _ = self.account()
        if acct is None or acct.read_key is None:
            return None
        name = A.KEY_NAME[acct.read_kind].capitalize()
        if acct.sources.get("read") == "environment":
            return f"{name} {A.mask(acct.read_key)}, from an environment variable", False  # the panel names none
        return f"{name} {A.mask(acct.read_key)}, saved", True

    def save_org_key(self, key):
        """Checks the organization key reads the project and keeps it. -> the Account; raises account.SignInError."""
        self._account = (0.0, None)
        return A.save_org_key(self.record, key, env=self.env, kr=self.kr, use_keyring=self.use_keyring)

    def _load(self):
        return A.load(self.record, env=self.env, kr=self.kr, use_keyring=self.use_keyring)

    def tags(self):
        """The organization's session tags. Raises account.SignInError with what to say."""
        acct = self._load()
        if acct.read_key is None:
            raise A.SignInError("Enter the organization key first")
        return A.tag_titles(A.base_url(acct.api_host), acct.read_key)

    def import_folder(self):
        return self.record.setting("import_out") or ""

    def import_from(self):
        return self.record.setting("import_from") or ""

    def import_sessions(self, *, tag="", links="", out="", look_in="", log=None, now=None):
        """Imports the sessions with the tag, or the links or ids (whitespace between them), into a new folder
        `import-<date>-<time>` inside `out`. -> (that folder, importer.Report). Raises ValueError with what to say
        before anything is fetched, and the importer's and C3D's errors after."""
        from . import importer as I
        from .importer import find as F

        tag, out, look_in = (tag or "").strip(), (out or "").strip(), (look_in or "").strip()
        links = (links or "").split()
        if not tag and not links:
            raise ValueError("Pick a tag, or paste Session Replay links or session ids")
        if not out:
            raise ValueError("Choose a folder to save to")
        F.session_ids(links)  # a FindError (ValueError) for text that's neither
        acct = self._load()
        if acct.missing(reads=False):
            raise ValueError("Enter the Developer Key and the Application Key in Settings first: import reads their "
                             "project")
        if acct.read_key is None:
            raise ValueError("Enter the organization key in Settings first")
        self.record.put_setting("import_out", out)
        self.record.put_setting("import_from", look_in)
        target = Path(out).expanduser() / f"import-{time.strftime(IMPORT_STAMP, time.localtime(now))}"
        log = log or (lambda m: None)
        report = I.run(acct.c3d(log=log), self.record, target, tag=tag or None, links=links,
                       folders=[look_in] if look_in else [], log=log)
        return target, report

    @staticmethod
    def import_rows(report):
        out = []
        for e in report.episodes:
            why = e.why if e.how == "rebuilt" else f"from {e.source}" if e.source else ""
            why = "; ".join(x for x in [why, *e.notes] if x) or None
            out.append(ImportRow(e.session, e.name or e.session, e.how, e.how.capitalize(), IMPORT_COLOR[e.how], why,
                                 e.output))
        out += [ImportRow(s, s, "skipped", "Skipped", IMPORT_COLOR["skipped"], why, None) for s, why in report.skipped]
        out += [ImportRow(s, s, "failed", "Failed", IMPORT_COLOR["failed"], why, None) for s, why in report.failed]
        return out

    @staticmethod
    def import_summary(target, report):
        copied = sum(e.how == "copied" for e in report.episodes)
        rebuilt = len(report.episodes) - copied
        extra = [f"{n} {w}" for n, w in ((len(report.skipped), "skipped"), (len(report.failed), "failed")) if n]
        if not report.episodes:
            return "Nothing imported: " + (", ".join(extra) if extra else "no sessions found") + "."
        out = f"Imported {len(report.episodes)} ({copied} copied, {rebuilt} rebuilt) into {Path(target).name}"
        return out + (f"; {', '.join(extra)}" if extra else "") + "."


@dataclass
class _Setup:
    signature: tuple
    watcher: Watcher | None = None
    observer: object = None
    notes: list = field(default_factory=list)


class Worker:
    """The folder watcher and the uploads, in a thread of their own with their own record connection. Rebuilds itself
    when the account, the models, session name or task packages setting or the folders change; never dies of an error,
    only logs it."""

    LOOK_S = 5  # how often the account, the settings and the folders are read again (the OS keyring with them)

    def __init__(self, record_path=None, *, env=None, kr=None, use_keyring=True, scan_s=30, quiet_s=5, cache=None,
                 kit_python=None, log=None, notices=True):
        self.record_path, self.env, self.kr, self.use_keyring = record_path, env, kr, use_keyring
        self.scan_s, self.quiet_s, self.cache, self.kit_python, self.notices = scan_s, quiet_s, cache, kit_python, notices
        self.lines = collections.deque(maxlen=300)
        self._log = log
        self._stop, self._poke = threading.Event(), threading.Event()
        self._thread = None
        self.state = "stopped"

    def log(self, msg):
        self.lines.append(f"{time.strftime('%H:%M:%S')} {msg}")
        if self._log:
            self._log(msg)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="cognitive3d-uploads", daemon=True)
        self._thread.start()

    def stop(self, timeout=10):
        self._stop.set()
        self._poke.set()
        if self._thread:
            self._thread.join(timeout)
        self.state = "stopped"

    def poke(self):
        """Something changed (a button, a folder): look now rather than at the next scan."""
        self._poke.set()

    def _signature(self, record):
        acct = A.load(record, env=self.env, kr=self.kr, use_keyring=self.use_keyring)
        keys = (acct.api_host, acct.data_host, acct.project_id, acct.read_key, acct.app_key, acct.dev_key)
        folders = tuple((f["path"], f["pattern"], f["mode"]) for f in record.folders())
        packages = tuple(record.setting("task_packages") or ())
        return acct, (keys, record.setting("models", "full"), record.setting("session_name"), folders, packages)

    def _build(self, record, acct, signature):
        from .uploader import Uploader

        setup = _Setup(signature)
        if acct.missing():
            self.state = "waiting for API keys"
            return setup
        c3d = acct.c3d(log=self.log)
        up = Uploader(c3d, record, models=signature[1], session_name=signature[2], task_packages=signature[4],
                      settle_s=0, cache=self.cache, kit_python=self.kit_python, log=self.log,
                      should_stop=self._stop.is_set)  # stop() ends an upload part way, at its next step
        setup.watcher = Watcher(record, up, scan_s=self.scan_s, quiet_s=self.quiet_s, log=self.log)
        setup.watcher.poke = self._poke  # the panel's buttons and the filesystem notices share one wake-up
        if self.notices:
            setup.observer = setup.watcher._observe()
        self.state = "watching"
        return setup

    def _run(self):
        record = Record(self.record_path)
        setup, looked, tried = None, 0.0, set()
        try:
            back = record.resume()
            if back:
                self.log(f"{back} upload(s) interrupted before: back in the queue")
            while not self._stop.is_set():
                try:
                    if setup is None or self._poke.is_set() or time.monotonic() - looked >= self.LOOK_S:
                        acct, signature = self._signature(record)
                        looked = time.monotonic()
                        read_unread(record, tried)  # files from before files knew their scene, or outside the folders: their scene
                    if setup is None or setup.signature != signature:
                        if setup and setup.observer is not None:
                            setup.observer.stop()
                        setup = self._build(record, acct, signature)
                    if setup.watcher is None:
                        self._poke.wait(2)
                        self._poke.clear()
                        continue
                    self.state = "uploading" if setup.watcher.next_upload() else "watching"
                    if setup.watcher.step() is not None:
                        continue
                    self._poke.wait(min(2.0, setup.watcher._wait_s()))
                except TargetError as e:  # another process has the record for another server or project
                    self.log(str(e))
                    self.state = "waiting: another process is uploading with this computer's record"
                    if setup and setup.observer is not None:
                        setup.observer.stop()
                    setup = None  # built again in a while: the record comes back to this account then
                    self._stop.wait(30)
                except Exception as e:  # noqa: BLE001 - the worker logs and carries on
                    self.log(f"error: {e}")
                    self.log(traceback.format_exc().splitlines()[-1])
                    self._stop.wait(5)
        finally:
            if setup and setup.observer is not None:
                setup.observer.stop()
            record.close()
            self.state = "stopped"

