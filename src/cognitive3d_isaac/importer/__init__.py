"""Sessions in C3D back to the files they came from: `c3d-isaac import` and the panel's Import tab call `run`.

    report = run(c3d, record, out, tag="good", links=[...], where=["outcome=aborted"], folders=[...])

For each session found (find.py): copy the original episode when its file can be found here (copy.py), otherwise
rebuild it from the replay recipe and the pose stream (rebuild.py), and write it in the format it came from
(write.py), with a manifest beside the output (`<out>.import.json`) saying, per episode, where it came from and whether
it was copied or rebuilt, and why. A session that can't be imported is listed with the reason, and the rest go on.

Reading C3D takes an organization key (C3D's session listing, the recipe and the pose stream); every request goes
through c3d.py's retry rule, one session per pose request.
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..hdf5 import open_hdf5
from ..pose import decode as D, stream as S
from ..session import recipe as RC
from . import copy as CP, find as F, rebuild as RB, write as W


@dataclass
class Episode:
    session: str
    name: str | None
    recorder: str
    file: str  # the source file's name, as uploaded
    file_hash: str
    key: str  # the episode's key in the source file
    how: str = ""  # copied | rebuilt
    why: str = ""  # why it was rebuilt
    source: str | None = None  # the source path, when copied
    output: str | None = None
    written_as: str | None = None
    notes: list = field(default_factory=list)
    task: str | None = None


@dataclass
class Report:
    outputs: list = field(default_factory=list)
    episodes: list = field(default_factory=list)
    skipped: list = field(default_factory=list)  # (session id, why)
    failed: list = field(default_factory=list)  # (session id, why)
    manifest: str | None = None

    def as_dict(self):
        return {"outputs": self.outputs, "episodes": [e.__dict__ for e in self.episodes],
                "skipped": [{"session": s, "why": w} for s, w in self.skipped],
                "failed": [{"session": s, "why": w} for s, w in self.failed]}


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _episodes(found):
    out = []
    for f in found:
        p = f.properties
        out.append(Episode(f.id, f.name, p.get("c3d.isaac.recorder"), p.get("c3d.isaac.file") or "",
                           p["c3d.isaac.file_hash"], p.get("c3d.isaac.episode") or "", task=p.get("c3d.isaac.task")))
    out.sort(key=lambda e: (e.recorder or "", e.task or "", e.file_hash, _int(e.key.rsplit("_", 1)[-1]) or 0, e.session))
    return out


def fetch(c3d, session_id):
    """-> (recipe values, decoded pose {manifest id: (t_us, groups)}) for one session, from C3D."""
    doc = c3d.json_request(session_id, "FREEFORM_JSON")
    if not doc:
        raise RB.RebuildError("C3D holds no replay recipe for it")
    merged = doc.get(session_id, doc) if isinstance(doc, dict) and session_id in doc else doc
    values = RC.read(merged)
    if not isinstance(values.get("kinematics"), dict) or values.get("t0_us") is None:
        raise RB.RebuildError(RB.NEEDS_V2)
    robots = values["kinematics"]["robots"]
    counts = {o["manifest_id"]: len(robots[o["id"]]["rig"]["links"]) if o["id"] in robots else 1
              for o in values["kinematics"]["objects"] if o.get("manifest_id")}  # J per object, as sent
    vid = values["kinematics"].get("scene_version_id")  # the version this recipe's rigs encoded the pose for
    sessions = [s for s in S.read(c3d.pose_blocks(session_id, vid)) if s.id == session_id]
    return values, (D.objects(sessions[0], counts, vid) if sessions else {})


def run(c3d, record, out, *, tag=None, links=(), where=(), folders=(), rebuild=False, log=print):
    """Imports the sessions found into `out`: a .hdf5 path names the Isaac Lab dataset, and Episode Recorder files go
    in the folder `<out stem>_episode_recorder/` beside it; any other path is a folder, holding `isaac_lab.hdf5` and
    the Episode Recorder files. rebuild: rebuild every episode even when its file is found here. -> Report."""
    report = Report()
    found, report.skipped = F.find(c3d, tag=tag, links=links, where=where, log=log)
    eps = _episodes(found)
    if not eps:
        log("nothing to import")
        return report
    out = Path(out).expanduser()
    if out.suffix.lower() in (".hdf5", ".h5"):
        lab_out, er_out = out, out.with_name(out.stem + "_episode_recorder")
    else:
        lab_out, er_out = out / "isaac_lab.hdf5", out
    lab = [e for e in eps if e.recorder == "isaaclab"]
    er = [e for e in eps if e.recorder == "episode_recorder"]
    lab_paths = W.lab_targets(lab_out, [e.task or "task" for e in lab]) if lab else {}
    er_paths = W.er_targets(er_out, {e.file_hash: e.file or f"{e.file_hash[:12]}.hdf5" for e in er}) if er else {}
    manifest = lab_out.with_suffix(".import.json") if lab else er_out / "import.json"
    W.refuse_existing(list(lab_paths.values()) + list(er_paths.values()) + [manifest])  # before anything is fetched
    sources, items = {}, {}  # file hash -> path or None; session -> item
    for e in eps:
        if e.file_hash not in sources:
            sources[e.file_hash] = None if rebuild else CP.locate(record, e.file_hash, folders, log)
        src = sources[e.file_hash]
        if src is not None:
            e.how, e.source = "copied", str(src)
            continue
        e.why = "asked to rebuild" if rebuild else "its file wasn't found here" + (
            " or in " + ", ".join(str(f) for f in folders) if folders else "")
        try:
            values, poses = fetch(c3d, e.session)
            r = RB.rebuild(values, poses)
        except (RB.RebuildError, D.StreamDecodeError, S.StreamError, KeyError, ValueError) as err:
            report.failed.append((e.session, str(err)))
            log(f"{e.session}: can't rebuild it: {err}")
            continue
        e.how, e.notes = "rebuilt", r.notes
        items[e.session] = r
    eps = [e for e in eps if e.how]  # a session that failed is in report.failed
    lab = [e for e in eps if e.recorder == "isaaclab"]
    er = [e for e in eps if e.recorder == "episode_recorder"]
    lab_paths = {t: p for t, p in lab_paths.items() if any((e.task or "task") == t for e in lab)}
    er_paths = {h: p for h, p in er_paths.items() if any(e.file_hash == h for e in er)}
    opened = {}

    def src_h5(e):
        if e.source not in opened:
            opened[e.source] = open_hdf5(e.source, "r")
        return opened[e.source]

    try:
        for task, path in lab_paths.items():
            group = [e for e in lab if (e.task or "task") == task]
            path.parent.mkdir(parents=True, exist_ok=True)
            names = W.write_lab(path, [{"how": "copied", "src": src_h5(e), "key": e.key} if e.how == "copied" else
                                       {"how": "rebuilt", "rebuilt": items[e.session]} for e in group])
            for e, n in zip(group, names):
                e.output, e.written_as = str(path), n
            report.outputs.append(str(path))
            log(f"wrote {path} ({len(names)} episodes)")
        for h, path in er_paths.items():
            group = [e for e in er if e.file_hash == h]
            path.parent.mkdir(parents=True, exist_ok=True)
            snap = None
            if group[0].source:
                with open_hdf5(group[0].source, "r") as f:
                    name = f.attrs.get("stage_snapshot")
                name = name.decode() if isinstance(name, bytes) else name
                cand = Path(group[0].source).parent / name if name else None
                snap = cand if cand is not None and cand.is_file() else None
            keys = W.write_er(path, [{"how": "copied", "src": src_h5(e), "key": e.key} if e.how == "copied" else
                                     {"how": "rebuilt", "rebuilt": items[e.session], "key": e.key} for e in group],
                              snapshot=snap)
            for e, k in zip(group, keys):
                e.output, e.written_as = str(path), k
                if snap is None:
                    e.notes.append("the stage snapshot wasn't found here: put the scene's stage_snapshot.usd (Export "
                                   "Scene in the Episode Recorder window) beside the file to open it")
            report.outputs.append(str(path))
            log(f"wrote {path} ({len(keys)} episodes)")
    finally:
        for f in opened.values():
            f.close()
    report.episodes = eps
    if eps or report.failed:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        doc = {"imported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **report.as_dict()}
        with open(manifest, "x") as fh:
            json.dump(doc, fh, indent=1)
        report.manifest = str(manifest)
    return report
