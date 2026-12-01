"""Which sessions to import: by a session tag, by Session Replay links or session ids, or by session properties, in the
project the Developer Key names, read with an organization key (C3D's session listing).

    tag      the dashboard's tag filter: session property c3d.session_tag.<tag> is true
    links    Session Replay links (project and scene routes carry `sessionIds=[...]`) or bare session ids
    where    key=value on session properties: outcome, task, recorder, physics, episode, file, models, recipe stand for
             c3d.isaac.<key>; any other key is taken as it is. true/false match booleans, numbers numbers, the rest text

A session that isn't one of this plugin's (no c3d.isaac.file_hash) is listed as skipped, with why.
"""
import json
import re
import urllib.parse
from dataclasses import dataclass, field

SHORT = ("outcome", "task", "recorder", "physics", "episode", "episode_index", "file", "file_hash", "models", "recipe",
         "seed", "step_s")
PAGE = 100
_ID = re.compile(r"\d{9,}_[A-Za-z0-9._:-]+")


class FindError(ValueError):
    pass


@dataclass
class Found:
    id: str
    name: str | None
    properties: dict
    version_ids: list = field(default_factory=list)  # scene versions the session visited, in order


def session_ids(texts):
    """Session Replay links and bare ids -> session ids, each once, in order. FindError for text that is neither."""
    out = []
    for text in texts:
        text = text.strip()
        if not text:
            continue
        if "://" in text:
            u = urllib.parse.urlparse(text)
            raw = urllib.parse.parse_qs(u.query).get("sessionIds")
            ids = []
            if raw:
                try:
                    ids = json.loads(raw[0])
                except ValueError:
                    raise FindError(f"{text}: its sessionIds isn't a list of session ids") from None
                if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                    raise FindError(f"{text}: its sessionIds isn't a list of session ids")
            else:
                ids = [seg for seg in u.path.split("/") if _ID.fullmatch(seg)][-1:]
            if not ids:
                raise FindError(f"{text}: no session id in this link (a Session Replay link has sessionIds=[...])")
        elif _ID.fullmatch(text):
            ids = [text]
        else:
            raise FindError(f"{text!r} is neither a Session Replay link nor a session id")
        out += [i for i in ids if i not in out]
    return out


def prop_name(key):
    key = key.strip()
    return f"c3d.isaac.{key}" if key in SHORT else key


def _filter(path, value):
    """A session property filter as the dashboard writes one."""
    if isinstance(value, bool):
        kind = "booleanSessionProp"
    elif isinstance(value, (int, float)):
        kind = "numericalSessionProp"
    else:
        kind = "textualSessionProp"
    return {"field": {"fieldParent": "session", "nestedFieldName": kind, "path": path}, "op": "eq", "value": value}


def _value(text):
    t = text.strip()
    if t.lower() in ("true", "false"):
        return t.lower() == "true"
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def filters(tag=None, where=()):
    """The session filters for a tag and key=value pairs (all must hold)."""
    out = []
    if tag:
        out.append(_filter(f"c3d.session_tag.{tag.strip()}", True))
    for pair in where:
        if "=" not in pair:
            raise FindError(f"{pair!r}: a filter is key=value, e.g. outcome=aborted")
        k, v = pair.split("=", 1)
        if not k.strip():
            raise FindError(f"{pair!r}: a filter is key=value, e.g. outcome=aborted")
        out.append(_filter(prop_name(k), _value(v)))
    return out


def _found(row):
    visits = sorted(row.get("sceneVisits") or [], key=lambda v: v.get("order", 0))
    return Found(row.get("sessionId") or row.get("sdkSessionId"), row.get("friendlyName"), row.get("properties") or {},
                 [int(v["versionId"]) for v in visits if v.get("versionId")])


def find(c3d, *, tag=None, links=(), where=(), log=lambda m: None):
    """-> ([Found], [(session id, why skipped)]). Links pick the sessions; a tag or filters list them from C3D and,
    with links, narrow them."""
    picked, skipped = [], []
    ids = session_ids(links)
    if ids:
        for sid in ids:
            row = c3d.project_session(sid)
            if row is None:
                skipped.append((sid, "C3D has no such session in this project"))
                continue
            picked.append(_found({**row, "sessionId": row.get("sessionId") or sid}))
        if tag or where:
            want = filters(tag, where)
            picked, more = _narrow(picked, want)
            skipped += more
    elif tag or where:
        page, pages = 0, 1
        while page < pages:
            got = c3d.listing(filters(tag, where), page=page, limit=PAGE)
            pages = int(got.get("pages") or 0)
            picked += [_found(r) for r in got.get("results") or []]
            page += 1
        log(f"C3D lists {len(picked)} sessions")
    else:
        raise FindError("say which sessions: a tag, Session Replay links or session ids, or key=value filters")
    out = []
    for f in picked:
        if not f.properties.get("c3d.isaac.file_hash"):
            skipped.append((f.id, "no c3d.isaac.file_hash in its properties: not uploaded by this plugin, or sent again "
                                  "just now and C3D doesn't list its properties yet"))
        elif f.id not in {o.id for o in out}:
            out.append(f)
    return out, skipped


def _narrow(found, want):
    keep, skipped = [], []
    for f in found:
        miss = next((w for w in want if f.properties.get(w["field"]["path"]) != w["value"]), None)
        if miss is None:
            keep.append(f)
        else:
            skipped.append((f.id, f"{miss['field']['path']} isn't {miss['value']!r}"))
    return keep, skipped
