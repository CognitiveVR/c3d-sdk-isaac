"""`c3d-isaac doctor`: the checks that tell in seconds what an upload would otherwise show only after it went wrong.

Each check has a name, a level (ok, advisory or fatal), what it found and, unless ok, what to do about it, as in the
ROS 2 SDK's doctor. The command exits 1 when any check is fatal. Keys are only ever shown masked.
"""
import email.utils
import os
import time
from dataclasses import dataclass
from pathlib import Path

from . import account as A

CLOCK_ADVISORY_S = 60


@dataclass
class Check:
    name: str
    level: str  # ok | advisory | fatal
    detail: str
    remedy: str = ""


def isaac_versions():
    from . import versions

    release, package = versions.isaac_lab()
    return {"isaacsim": versions.isaac_sim(), "isaaclab": release, "isaaclab_package": package,
            "videoencoding": versions.video_encoder()}


def _ms(seconds):
    return f"{seconds * 1000:.0f} ms"


def run(record, *, env=None, kr=None, use_keyring=True, isaac=None, now=time.time, plain=False):
    """plain: for the panel, where keys have C3D's names (\"the Developer Key\") rather than variables."""
    checks = []
    if kr is None and use_keyring:
        kr, why = A.keyring_backend()
    else:
        why = "turned off"
    checks.append(Check("keyring", "ok", f"available ({type(getattr(kr, 'get_keyring', lambda: kr)()).__name__})")
                  if kr is not None else
                  Check("keyring", "advisory", f"none: {why}",
                        "Without one, keys entered in Settings can't be kept on this computer. They can still come "
                        "from environment variables (see the docs)." if plain else
                        "Keys then come from the environment: C3D_DEVELOPER_API_KEY and C3D_APPLICATION_API_KEY."))
    try:
        acct = A.load(record, env=env, kr=kr, use_keyring=use_keyring)
    except A.SignInError as e:
        return checks + [Check("keys", "fatal", str(e), "Fix the variable named, or unset it and run "
                                                        "c3d-isaac login.")] \
            + _isaac(isaac) + _encoder(isaac) + _packages(record, plain) + _folders(record)
    src = acct.sources
    checks.append(Check("hosts", "ok", f"data {acct.data_host}, API {acct.api_host} ({src.get('hosts')})"))
    keys_ok = True
    enter = "Enter it in Settings > API keys." if plain else None
    rows = (
        ("Developer Key", acct.dev_key, "developer", enter or "Run c3d-isaac login, or set C3D_DEVELOPER_API_KEY."),
        ("Application Key", acct.app_key, "application",
         enter or "Run c3d-isaac login, or set C3D_APPLICATION_API_KEY."),
        ("project", acct.project_id, "project",
         ("Check the Developer Key in Settings > API keys: it says which project it is." if plain else
          "Check C3D_DEVELOPER_API_KEY (it says which project it is), or set C3D_PROJECT_ID.")))
    for what, value, src_key, remedy in rows:
        if value is None:
            if what == "project" and not keys_ok:
                continue  # follows from a key that's already reported missing
            keys_ok = False
            detail = "not set" if what.endswith("Key") else "unknown"
            if what == "project":
                try:
                    A.project_for(A.base_url(acct.data_host), acct.dev_key)
                except A.SignInError as e:
                    detail += f": {e}"
            checks.append(Check(what, "fatal", detail, remedy))
        else:
            shown = (f"{value}" + (f" ({acct.project_name})" if acct.project_name else "")) if what == "project" \
                else A.mask(value)
            checks.append(Check(what, "ok", f"{shown}, from the {src.get(src_key)}"))
    if keys_ok:
        checks += _data(acct, now, plain) + _reads(acct, plain)
    return checks + _isaac(isaac) + _encoder(isaac) + _packages(record, plain) + _folders(record)


def _say(plain, panel, command):
    return panel if plain else command


def _data(acct, now, plain=False):
    """The data host, the clock, the Developer Key for the project, and the Application Key being the project's."""
    data, pid = A.base_url(acct.data_host), acct.project_id
    status, words, headers, took = A.call("GET", f"{data}/v0/apiKeys/verify?projectId={pid}",
                                          f"APIKEY:DEVELOPER {acct.dev_key}", timeout=15)
    if status == 0:
        return [Check("data host", "fatal", f"{acct.data_host}: no answer ({words})",
                      _say(plain, "Check the network or a proxy. Nothing can be uploaded until it answers.",
                           "Check the network, a proxy, or C3D_DATA_HOST. Nothing can be uploaded until it "
                           "answers."))]
    out = [Check("data host", "ok", f"{acct.data_host} answered in {_ms(took)}")]
    date = headers.get("Date") or headers.get("date")
    if date:
        skew = now() - email.utils.parsedate_to_datetime(date).timestamp()
        out.append(Check("clock", "ok", f"within {abs(skew):.0f} s of C3D's") if abs(skew) <= CLOCK_ADVISORY_S else
                   Check("clock", "advisory", f"{abs(skew):.0f} s {'ahead of' if skew > 0 else 'behind'} C3D's",
                         "Set the clock from the network (timedatectl shows whether it is synchronized). Files older "
                         "than 62 days are moved to now by this clock."))
    if status != 200:
        out.append(Check("Developer Key", "fatal", f"refused for project {pid}: {words or f'HTTP {status}'}",
                         _say(plain, "Make a new Developer Key in the dashboard, then enter it in Settings > API keys.",
                              "Make a new Developer Key in the dashboard, then run c3d-isaac login.")))
        return out
    out.append(Check("Developer Key", "ok", f"valid for project {pid} (C3D doesn't say until when)"))
    try:
        theirs = A.application_key_for(data, acct.dev_key)
    except A.SignInError as e:
        out.append(Check("Application Key belongs to the project (NOT CHECKED)", "advisory", str(e),
                         "Not a verdict on the key. A key from another project uploads into that project without any "
                         "error, so check it in the dashboard if in doubt."))
        return out
    if theirs == acct.app_key:
        out.append(Check("Application Key belongs to the project", "ok", f"project {pid}"))
    else:
        out.append(Check("Application Key", "fatal", f"is NOT the one C3D gives for project {pid}",
                         "Sessions would go into whichever project this key belongs to, with no error. "
                         + _say(plain, "Enter both keys from the same project in Settings > API keys.",
                                f"Run c3d-isaac login, or use project {pid}'s key in C3D_APPLICATION_API_KEY.")))
    return out


def _reads(acct, plain=False):
    """The organization key: each upload asks C3D with it what C3D holds of the file, and is read back with it;
    import reads with it too. No upload goes without it."""
    name = "Organization key"
    if acct.read_key is None:
        how = "Enter it in Settings > API keys" if plain else "Run c3d-isaac login --org-key, or set C3D_ORG_API_KEY"
        return [Check(name, "fatal", "not set: nothing is uploaded without it (each upload first asks Cognitive3D "
                                     "what it holds of the file, so no session is made twice)",
                      f"{how}: {A.ORG_KEY_HELP}.")]
    api, pid = A.base_url(acct.api_host), acct.project_id
    what = f"{A.KEY_NAME[acct.read_kind]} {A.mask(acct.read_key)}, from the {acct.sources.get('read')}"
    if acct.sources.get("read") == "environment":
        fix = f"Set a current key in {A.READ_ENV[acct.read_kind]}, or unset it."
    else:
        fix = ("Enter a current key in Settings > API keys." if plain
               else "Run c3d-isaac login --org-key with a current key.")
    route = "organizations" if acct.read_kind == "org" else "projects"
    status, text, _, took = A.call("GET", f"{api}/v0/{route}/apiKeys/whoami", A.read_header(acct.read_key),
                                   timeout=15)
    if status == 0:
        return [Check("API host", "fatal", f"{acct.api_host}: no answer ({text})",
                      "Check the network or a proxy" + ("" if plain else ", or C3D_API_HOST") +
                      ". Nothing can be uploaded or imported until it answers.")]
    out = [Check("API host", "ok", f"{acct.api_host} answered in {_ms(took)}")]
    if status in (401, 403):
        return out + [Check(name, "fatal", f"{what}: refused by Cognitive3D (HTTP {status})", fix)]
    body = A._json(text) if status == 200 else None
    if acct.read_kind == "project" and isinstance(body, dict) and int(body.get("projectId", -1)) != pid:
        return out + [Check(name, "fatal", f"{what}: is for project {body.get('projectId')}, not {pid}", fix)]
    status, words = A.can_list(api, acct.read_key, pid)
    if status != 200:
        return out + [Check(name, "fatal", f"{what}: can't read project {pid}'s sessions (HTTP {status})",
                            f"{fix} It must be {A.ORG_KEY_HELP}, in the organization that holds project {pid}.")]
    project = f"{acct.project_name} ({pid})" if acct.project_name else f"project {pid}"
    return out + [Check(name, "ok", f"{what}: reads {project}, for uploads and import")]


def _isaac(versions):
    v = isaac_versions() if versions is None else versions
    out = []
    if not v.get("isaacsim"):
        out.append(Check("Isaac Sim", "fatal", "not found in this Python",
                         "Run c3d-isaac with Isaac Sim's Python (or Isaac Lab's): it builds the models there."))
    elif not v["isaacsim"].startswith("6."):
        out.append(Check("Isaac Sim", "advisory", f"{v['isaacsim']}; the plugin is made for 6.x",
                         "Use Isaac Sim 6.x, or expect differences."))
    else:
        out.append(Check("Isaac Sim", "ok", v["isaacsim"]))
    if not v.get("isaaclab") and v.get("isaaclab_package"):
        out.append(Check("Isaac Lab", "advisory", f"found (its isaaclab package is {v['isaaclab_package']}), but not "
                                                  "which release: no Isaac Lab VERSION file beside it",
                         "The plugin is made for Isaac Lab 3.0; check yours is that release."))
    elif not v.get("isaaclab"):
        out.append(Check("Isaac Lab", "advisory", "not found in this Python",
                         "Isaac Lab datasets need Isaac Lab to read their task; Episode Recorder files don't."))
    elif not v["isaaclab"].startswith("3.0"):
        out.append(Check("Isaac Lab", "advisory", f"{v['isaaclab']}; the plugin is made for 3.0",
                         "Use Isaac Lab 3.0, or expect differences."))
    else:
        out.append(Check("Isaac Lab", "ok", v["isaaclab"]))
    return out


def _encoder(versions):
    """The camera encoder: NVIDIA's, in Isaac Sim (video.py). It runs only in an Isaac Sim, which uploads start when a
    file has camera images, so here it's looked for among Isaac Sim's extensions rather than run."""
    v = isaac_versions() if versions is None else versions
    if v.get("videoencoding"):
        return [Check("camera encoder", "ok", f"NVIDIA's, in Isaac Sim ({v['videoencoding']})")]
    return [Check("camera encoder", "advisory", "Isaac Sim's video encoder (omni.videoencoding) wasn't found",
                  "Without it, camera images in Isaac Lab files aren't sent; everything else is. It comes with Isaac "
                  "Sim 6.2: run with an Isaac Sim that has it.")]


def _packages(record, plain=False):
    """Each saved task package: whether it imports here, as reading an Isaac Lab file from one of its tasks needs."""
    import importlib

    out = []
    for name in record.setting("task_packages") or []:
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001 - whatever the user's package raises on import
            out.append(Check(f"task package {name}", "advisory", f"can't be imported: {type(e).__name__}: {e}",
                             "Install it into the Python Isaac Sim runs (Isaac Lab's), e.g. pip install -e <its "
                             "folder>, or remove it from " + _say(plain, "Settings > Task packages.",
                                                                 "the panel's Task packages setting.")))
        else:
            out.append(Check(f"task package {name}", "ok", "imports"))
    return out


def _folders(record):
    folders = record.folders()
    if not folders:
        return [Check("folders", "ok", "none watched", "")]
    out = []
    for f in folders:
        path = Path(f["path"])
        name = f"folder {path}"
        if not path.is_dir():
            out.append(Check(name, "fatal", "missing", "Bring it back, or c3d-isaac watch --remove it."))
            continue
        if not os.access(path, os.R_OK | os.X_OK):
            out.append(Check(name, "fatal", "can't be read by this user", "Fix its permissions."))
            continue
        counts = {}
        writing = 0
        for r in record.listing(path):
            counts[r["label"]] = counts.get(r["label"], 0) + 1
            writing += bool(r["reason"] and r["reason"].startswith("still writing"))
        detail = f"{f['mode']}, {f['pattern']}: " + (", ".join(f"{n} {k.lower()}" for k, n in sorted(counts.items()))
                                                     or "no files yet")
        if writing:
            detail += f" ({writing} still writing)"
        if counts.get("Failed"):
            out.append(Check(name, "advisory", detail, "c3d-isaac list shows why each failed; upload it again once "
                                                       "fixed."))
        else:
            out.append(Check(name, "ok", detail))
    return out


def render(checks):
    tag = {"ok": "OK  ", "advisory": "WARN", "fatal": "FAIL"}
    lines = []
    for c in checks:
        lines.append(f"{tag[c.level]}  {c.name}: {c.detail}")
        if c.remedy and c.level != "ok":
            lines.append(f"      {c.remedy}")
    return "\n".join(lines)


def exit_code(checks):
    return 1 if any(c.level == "fatal" for c in checks) else 0
