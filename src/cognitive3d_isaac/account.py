"""API keys: which C3D project the uploads go to, and the keys they go with. `c3d-isaac login` and the panel's
Settings > API keys take C3D's two project keys, named as the dashboard and C3D's SDKs name them, and an
organization key:

    Developer Key     scene and model uploads; it also says which project it is (the data host's `GET /v0/subscriptions`)
                      and lists the project's scenes
    Application Key   session data (events, pose, freeform JSON); Save checks it's the one C3D gives for that project
    organization key  an organization API key with the Read role (Organization Settings > Manage API Keys in the
                      dashboard): reads C3D's session listing, which neither project key can. Each upload first asks
                      C3D what it holds of the file, so its sessions are never made twice (known.py), and is read back;
                      import reads with it too. No upload goes without it.

Keys go to the OS keyring; the project and hosts go to the local record's settings. There's no project to pick and no
hosts to set: the hosts are built in.

Environment variables override, one value at a time, named as in the ROS 2 SDK: C3D_DEVELOPER_API_KEY,
C3D_APPLICATION_API_KEY (else C3D gives it for the Developer Key), C3D_PROJECT_ID (else the Developer Key's project),
C3D_ORG_API_KEY or C3D_PROJECT_API_KEY (the reading key), and C3D_DATA_HOST with C3D_API_HOST for other hosts.
Keys are never printed: `mask` shows the last four characters of a long key, or only the length of a short one.
"""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

DEFAULT_HOSTS = ("data.cognitive3d.com", "api.cognitive3d.com")
SERVICE = "cognitive3d-isaac"
READ_ENV = {"org": "C3D_ORG_API_KEY", "project": "C3D_PROJECT_API_KEY"}
KEY_ENV = {"application": "C3D_APPLICATION_API_KEY", "developer": "C3D_DEVELOPER_API_KEY"}
KEY_NAME = {"org": "organization key", "project": "project key", "application": "Application Key",
            "developer": "Developer Key"}
ORG_KEY_HELP = ("an organization API key with the Read role: in the Cognitive3D dashboard, Organization Settings > "
                "Manage API Keys > Create API Key (an organization Admin can make one)")
_BARE_HOST = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?(?::[0-9]{1,5})?")
_LOOPBACK = re.compile(r"http://(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?")  # a local stand-in for C3D, in tests
SHORTEST_MASKABLE = 16


class SignInError(Exception):
    pass


def mask(key):
    if not key:
        return "<none>"
    if len(key) < SHORTEST_MASKABLE:
        return f"<{len(key)} characters>"
    return f"ending ...{key[-4:]}"


def read_header(key):
    """How Cognitive3D's API takes a read key: `orgkey-…` and `projectkey-…` as they are, an older organization key prefixed."""
    return key if key.startswith(("orgkey-", "projectkey-")) else f"APIKEY:ORGANIZATION {key}"


def check_host(variable, value):
    if _LOOPBACK.fullmatch(value) or (_BARE_HOST.fullmatch(value) and not (
            ":" in value and int(value.rsplit(":", 1)[1]) > 65535)):
        return value
    raise SignInError(f"{variable} must be a bare host name with an optional :port (no scheme, path or "
                      f"credentials), got {value!r}")


def base_url(host):
    return host if host.startswith("http://") else f"https://{host}"


def replay_link(api_host, project_id, session_id):
    """Session Replay's project route, which plays sessions with no gaze: replay.<domain> beside api.<domain>."""
    host = api_host
    if not host.startswith("http://"):
        host = "replay." + host.split(".", 1)[1] if host.startswith("api.") else host
    q = urllib.parse.quote(json.dumps([session_id], separators=(",", ":")))
    return f"{base_url(host)}/project/{int(project_id)}?sessionIds={q}"


def _app_host(api_host):
    return api_host if api_host.startswith("http://") or not api_host.startswith("api.") else \
        "app." + api_host.split(".", 1)[1]


def dashboard_home(api_host):
    """The Cognitive3D dashboard beside this API host: app.<domain>."""
    return base_url(_app_host(api_host))


def dashboard_scene_link(api_host, scene_id, version):
    """The dashboard's page for a scene version (/v3/scenes/<id>/v/<n>/viewer): app.<domain> beside
    api.<domain>."""
    host = api_host
    if not host.startswith("http://"):
        host = "app." + host.split(".", 1)[1] if host.startswith("api.") else host
    return f"{base_url(host)}/v3/scenes/{scene_id}/v/{int(version)}/viewer"


OS_BACKENDS = (("keyring.backends.SecretService", "Keyring"), ("keyring.backends.kwallet", "DBusKeyring"),
               ("keyring.backends.macOS", "Keyring"), ("keyring.backends.Windows", "WinVaultKeyring"))


def _os_backend(candidates=None):
    """The OS's own keyring, asked for by name: the usable one of the highest priority, or None. keyring finds its
    backends through package entry points, and inside Isaac Sim (Kit's extension paths) it sees none, so get_keyring()
    falls back to its fail backend although GNOME's, say, works."""
    import importlib

    usable = []
    for module, name in candidates or OS_BACKENDS:
        try:
            cls = getattr(importlib.import_module(module), name)
            if cls.priority > 0:  # raises, or is below 1, where the OS doesn't offer it
                usable.append(cls)
        except Exception:  # noqa: BLE001 - not this OS's, or not running
            continue
    return max(usable, key=lambda c: c.priority)() if usable else None


def keyring_backend():
    """-> (the keyring module, None) when there's a usable OS keyring, else (None, why not)."""
    try:
        import keyring
        from keyring.backends import fail, null
    except ImportError:
        return None, "the keyring package isn't installed"
    try:
        kr = keyring.get_keyring()
    except Exception as e:  # noqa: BLE001 - a broken backend says so in many ways
        return None, f"no usable OS keyring ({e})"
    if isinstance(kr, null.Keyring):  # keeps nothing: sign-in would seem to work, then forget the keys
        return None, "the keyring is turned off (PYTHON_KEYRING_BACKEND is the null backend)"
    if isinstance(kr, fail.Keyring) or type(kr).__name__ == "ChainerBackend" and not getattr(kr, "backends", True):
        own = _os_backend()
        if own is None:
            return None, "no OS keyring backend here (common on headless machines)"
        keyring.set_keyring(own)
    return keyring, None


_find_keyring = keyring_backend  # the real one, for its own test: the others turn keyring_backend off (conftest)


def _entry(api_host, kind):
    return f"{api_host}/{kind}"


@dataclass
class Account:
    data_host: str
    api_host: str
    project_id: int | None = None
    project_name: str | None = None
    read_kind: str | None = None  # "org" or "project": the key that reads C3D (each upload's lookup and readback, import)
    read_key: str | None = None
    app_key: str | None = None
    dev_key: str | None = None
    sources: dict = field(default_factory=dict)  # what -> "environment", "keyring", "settings", "Developer Key", ...

    def missing(self, plain=False, reads=True):
        """What's not set: the variables that would set it, or (plain) the keys' names as the panel shows them. The
        organization key counts unless reads is False (import asks for it itself)."""
        out = []
        if self.dev_key is None:
            out.append("the Developer Key" if plain else "C3D_DEVELOPER_API_KEY")
        if self.app_key is None:
            out.append("the Application Key" if plain else "C3D_APPLICATION_API_KEY")
        if not plain and self.project_id is None and self.dev_key is not None:
            out.append("C3D_PROJECT_ID (C3D didn't say whose Developer Key it is)")
        if reads and self.read_key is None:
            out.append("the organization key" if plain else "C3D_ORG_API_KEY")
        return out

    def c3d(self, **kw):
        from .c3d import C3D, NotSignedIn

        missing = self.missing()
        if missing:
            raise NotSignedIn(f"no API keys: run c3d-isaac login, or set {', '.join(missing)}")
        return C3D(base_url(self.data_host), base_url(self.api_host), self.project_id, self.dev_key, self.read_key,
                   self.app_key, **kw)


def load(record, env=None, kr=None, use_keyring=True):
    """The account as the environment, the keyring and the record's settings have it, in that order."""
    env = os.environ if env is None else env
    saved = record.setting("account") or {}
    if ("C3D_DATA_HOST" in env) != ("C3D_API_HOST" in env):
        set_name = "C3D_DATA_HOST" if "C3D_DATA_HOST" in env else "C3D_API_HOST"
        other = "C3D_API_HOST" if set_name == "C3D_DATA_HOST" else "C3D_DATA_HOST"
        raise SignInError(f"{set_name} is set but {other} is not: the two hosts are one decision, set both or neither")
    sources = {}
    if "C3D_DATA_HOST" in env:
        data_host, api_host = check_host("C3D_DATA_HOST", env["C3D_DATA_HOST"]), check_host("C3D_API_HOST",
                                                                                              env["C3D_API_HOST"])
        sources["hosts"] = "environment"
    elif saved.get("api_host"):
        data_host, api_host = saved["data_host"], saved["api_host"]
        sources["hosts"] = "settings"
    else:
        data_host, api_host = DEFAULT_HOSTS
        sources["hosts"] = "default"
    same = saved.get("api_host") == api_host  # the saved keys and project are for these hosts
    acct = Account(data_host, api_host, sources=sources)
    if kr is None and use_keyring:
        kr, _ = keyring_backend()
    for kind, var in KEY_ENV.items():
        attr = "app_key" if kind == "application" else "dev_key"
        if env.get(var):
            setattr(acct, attr, env[var])
            sources[kind] = "environment"
        elif kr is not None and same:
            key = _get(kr, api_host, kind)
            if key:
                setattr(acct, attr, key)
                sources[kind] = "keyring"
    both = [k for k, v in READ_ENV.items() if env.get(v)]
    if len(both) == 2:
        raise SignInError("C3D_ORG_API_KEY and C3D_PROJECT_API_KEY are both set: set one")
    if both:
        acct.read_kind, acct.read_key = both[0], env[READ_ENV[both[0]]]
        sources["read"] = "environment"
    elif kr is not None and _get(kr, api_host, "org"):  # per API host as the others, not tied to the saved project
        acct.read_kind, acct.read_key = "org", _get(kr, api_host, "org")
        sources["read"] = "keyring"
    if env.get("C3D_PROJECT_ID"):
        try:
            acct.project_id = int(env["C3D_PROJECT_ID"])
        except ValueError:
            raise SignInError(f"C3D_PROJECT_ID must be a number, got {env['C3D_PROJECT_ID']!r}") from None
        sources["project"] = "environment"
    elif sources.get("developer") == "keyring" and same and saved.get("project_id") is not None:
        acct.project_id, acct.project_name = int(saved["project_id"]), saved.get("project_name")
        sources["project"] = "settings"
    elif acct.dev_key:  # a Developer Key from the environment says whose it is (asked once per process)
        found = _derived(("project", data_host, acct.dev_key), lambda: project_for(base_url(data_host), acct.dev_key))
        if found is not None:
            acct.project_id, acct.project_name = found
            sources["project"] = "Developer Key"
    if acct.app_key is None and acct.dev_key:
        acct.app_key = _derived(("application", data_host, acct.dev_key),
                                lambda: application_key_for(base_url(data_host), acct.dev_key))
        if acct.app_key is not None:
            sources["application"] = "Developer Key"
    return acct


_DERIVED = {}


def _derived(key, ask, retry_s=60):
    """C3D's answer for these keys, asked once per process; None when it doesn't say (asked again after retry_s, so
    a window that reads the account every few seconds never waits on a network that's down)."""
    answer, at = _DERIVED.get(key, (None, None))
    if at is None or (answer is None and time.monotonic() - at > retry_s):
        try:
            answer = ask()
        except (SignInError, OSError, ValueError, KeyError):
            answer = None
        _DERIVED[key] = (answer, time.monotonic())
    return answer


def _get(kr, api_host, kind):
    try:
        return kr.get_password(SERVICE, _entry(api_host, kind))
    except Exception:  # noqa: BLE001 - a locked or broken keyring reads as no key
        return None


# -- talking to C3D (no retries: a person is waiting)

def call(method, url, header=None, timeout=30):
    """-> (status, body text, response headers, seconds); status 0 when nothing answered."""
    req = urllib.request.Request(url, method=method, headers={"Authorization": header} if header else {})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace"), dict(r.headers), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:400].decode(errors="replace").strip(), dict(e.headers), time.monotonic() - t0
    except (urllib.error.URLError, OSError) as e:
        return 0, str(getattr(e, "reason", e)), {}, time.monotonic() - t0


def _json(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


def whoami(api, key):
    """-> (kind, id, organization id or None): ("org", organization id, the same) or ("project", project id, its
    organization's id when C3D says) for a read key; raises SignInError."""
    order = ("project", "org") if key.startswith("projectkey-") else ("org", "project")
    statuses = []
    for kind in order:
        route = "organizations" if kind == "org" else "projects"
        status, text, _, _ = call("GET", f"{api}/v0/{route}/apiKeys/whoami", read_header(key))
        if status == 0:
            raise SignInError(f"no answer from Cognitive3D ({text})")
        body = _json(text) if status == 200 else None
        if isinstance(body, dict):
            org = body.get("organizationId")
            org = int(org) if org is not None else None
            return kind, (org if kind == "org" else int(body["projectId"])), org
        statuses.append(status)
    raise SignInError("Cognitive3D doesn't take this key as an organization API key: copy the whole key, as the "
                      f"dashboard showed it when it was made (HTTP {statuses[-1]})")


def project(api, key, project_id):
    status, text, _, _ = call("GET", f"{api}/v0/projects/{int(project_id)}?attachStats=false", read_header(key))
    body = _json(text) if status == 200 else None
    return status, body if isinstance(body, dict) else None


def can_list(api, key, project_id):
    """-> (status, C3D's words): one row of the project's session listing, which is what import reads (it needs the
    key's permission to view the project's aggregated data). 200: the key reads the project."""
    body = json.dumps({"entityFilters": {"projectId": int(project_id)}, "sessionType": "project", "page": 0,
                       "limit": 1, "sessionFilters": []}).encode()
    req = urllib.request.Request(f"{api}/v0/datasets/sessions/paginatedListQueries", data=body, method="POST",
                                 headers={"Authorization": read_header(key), "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, ""
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:400].decode(errors="replace").strip()
    except (urllib.error.URLError, OSError) as e:
        return 0, str(getattr(e, "reason", e))


def tag_titles(api, key):
    """The organization's session tags, as the dashboard lists them (`GET /v0/organizations/{org}/tags`, C3D's
    defaults included). Raises SignInError when they can't be listed (a project key whose organization C3D doesn't
    say, a refusal, no answer)."""
    kind, _, org = whoami(api, key)
    if org is None:
        raise SignInError("Cognitive3D doesn't say which organization this key is in, so its tags can't be listed: "
                          "type the tag")
    status, text, _, _ = call("GET", f"{api}/v0/organizations/{org}/tags", read_header(key))
    body = _json(text) if status == 200 else None
    if not isinstance(body, list):
        raise SignInError(f"Cognitive3D didn't list the organization's tags (HTTP {status}): type the tag")
    out = []
    for t in body:
        title = t.get("title") if isinstance(t, dict) else None
        if title and title not in out:
            out.append(title)
    return out


def verify_developer_key(data, key, project_id):
    """-> (status, C3D's words). 200: valid for the project; 401 says why not (expired, invalid, no access)."""
    status, text, _, _ = call("GET", f"{data}/v0/apiKeys/verify?projectId={int(project_id)}",
                              f"APIKEY:DEVELOPER {key}")
    return status, text


def project_for(data, dev_key):
    """-> (project id, project name or None): whose Developer Key it is (the data host's `GET /v0/subscriptions`).
    Raises SignInError with C3D's words."""
    status, text, _, _ = call("GET", f"{data}/v0/subscriptions", f"APIKEY:DEVELOPER {dev_key}")
    if status == 0:
        raise SignInError(f"no answer from Cognitive3D ({text})")
    body = _json(text) if status == 200 else None
    if not isinstance(body, dict) or body.get("projectId") is None:
        raise SignInError(f"Cognitive3D refused the Developer Key: {text}" if text else
                          f"Cognitive3D refused the Developer Key (HTTP {status}): check it's the project's Developer "
                          "Key, not its Application Key")
    return int(body["projectId"]), body.get("projectName") or None


def application_key_for(data, dev_key):
    """The project's Application Key, from its Developer Key (the data host's `GET /v0/applicationKey`)."""
    status, text, _, _ = call("GET", f"{data}/v0/applicationKey", f"APIKEY:DEVELOPER {dev_key}")
    body = _json(text) if status in (200, 201) else None
    key = body.get("apiKey") if isinstance(body, dict) else body if isinstance(body, str) else None
    if not key:
        raise SignInError(f"C3D didn't give the Application Key for this Developer Key (HTTP {status})")
    return key


# -- saving the keys

def hosts_now(record, env=None):
    """The hosts: the environment's (developers), else the ones the keys were saved for, else the built-in pair."""
    env = os.environ if env is None else env
    if env.get("C3D_DATA_HOST") and env.get("C3D_API_HOST"):
        return check_host("C3D_DATA_HOST", env["C3D_DATA_HOST"]), check_host("C3D_API_HOST", env["C3D_API_HOST"])
    saved = record.setting("account") or {}
    return (saved["data_host"], saved["api_host"]) if saved.get("api_host") else DEFAULT_HOSTS


def server(record, env=None):
    """Settings > Server. -> (API host, data host, where from: "environment" for developers, "default" for
    Cognitive3D's own, else "settings")."""
    env = os.environ if env is None else env
    data_host, api_host = hosts_now(record, env)
    if env.get("C3D_DATA_HOST") and env.get("C3D_API_HOST"):
        return api_host, data_host, "environment"
    return api_host, data_host, "default" if (data_host, api_host) == DEFAULT_HOSTS else "settings"


def data_host_for(api_host):
    """The data host beside an API host: data.<domain> for api.<domain>; a local stand-in serves both."""
    return api_host if _LOOPBACK.fullmatch(api_host) else "data." + api_host.split(".", 1)[1]


def hosts_for(api_host):
    """(API host, data host) for an API host as typed in Settings > Server. Raises SignInError with what to say."""
    api_host = (api_host or "").strip()
    if not api_host:
        raise SignInError(f"Enter the API host, e.g. {DEFAULT_HOSTS[1]}")
    check_host("The API host", api_host)
    if not (_LOOPBACK.fullmatch(api_host) or api_host.startswith("api.") and "." in api_host[4:]):
        raise SignInError(f"The API host starts with api., e.g. {DEFAULT_HOSTS[1]}: uploads go to data. and the rest")
    return api_host, data_host_for(api_host)


def save_host(record, api_host, *, env=None):
    """Settings > Server's Save: the API host uploads, reads and Session Replay links use, the data host beside it.
    -> (API host, data host). Keys stay with the host they were saved for (the keyring holds them per API host), so
    another host needs its own and switching back finds them. Raises SignInError with what to say."""
    env = os.environ if env is None else env
    if env.get("C3D_DATA_HOST") or env.get("C3D_API_HOST"):
        raise SignInError("C3D_DATA_HOST and C3D_API_HOST set the server for this run: unset them to change it here")
    api_host, data_host = hosts_for(api_host)
    saved = record.setting("account") or {}
    if (saved.get("data_host"), saved.get("api_host")) != (data_host, api_host):
        # the project was the old host's: load() asks this host's Developer Key for its own
        record.put_setting("account", {"data_host": data_host, "api_host": api_host})
    return api_host, data_host


def save_keys(record, dev_key, app_key, *, env=None, kr=None, use_keyring=True):
    """Checks the two keys with C3D and keeps them. -> the Account. Raises SignInError with what to say."""
    data_host, api_host = hosts_now(record, env)
    data = base_url(data_host)
    dev_key, app_key = (dev_key or "").strip(), (app_key or "").strip()
    if not dev_key or not app_key:
        raise SignInError("Enter both keys: the Developer Key and the Application Key")
    if dev_key == app_key:
        raise SignInError("The two keys are the same: enter the project's Developer Key and its Application Key")
    project_id, name = project_for(data, dev_key)
    name = name or f"project {project_id}"
    try:
        theirs = application_key_for(data, dev_key)
    except SignInError:
        theirs = None  # C3D didn't say: the Application Key is taken as typed
    if theirs is not None and theirs != app_key:
        raise SignInError(f"That Application Key isn't the one Cognitive3D has for {name}: copy both keys from the "
                          "same project in the Cognitive3D dashboard")
    record.put_setting("account", {"data_host": data_host, "api_host": api_host, "project_id": project_id,
                                   "project_name": name})
    acct = Account(data_host, api_host, project_id, name, app_key=app_key, dev_key=dev_key,
                   sources={"hosts": "settings", "project": "settings"})
    if kr is None and use_keyring:
        kr, why = keyring_backend()
    else:
        why = "the keyring was turned off"
    if kr is None:
        raise SignInError(f"The keys for {name} are right, but this computer can't keep them: {why}. Set them as "
                          "environment variables instead (C3D_DEVELOPER_API_KEY and C3D_APPLICATION_API_KEY)")
    # one project's keys at a time (and no project key an older version kept); the organization key stays
    for k in ("project", "application", "developer"):
        _delete(kr, api_host, k)
    for k, v in (("application", app_key), ("developer", dev_key)):
        kr.set_password(SERVICE, _entry(api_host, k), v)
    acct.sources.update({"application": "keyring", "developer": "keyring"})
    return acct


def _delete(kr, api_host, kind):
    try:
        kr.delete_password(SERVICE, _entry(api_host, kind))
    except Exception:  # noqa: BLE001 - nothing there
        pass


def save_org_key(record, key, *, env=None, kr=None, use_keyring=True):
    """Checks the key that reads C3D (an organization API key, Read role) and keeps it in the OS keyring beside the
    other two. It must read the project the Developer Key names; saved before that project is known, it's kept once
    C3D takes it as an organization key, and its reading the project is checked later (the panel's key icon, Check).
    -> the Account; raises SignInError."""
    key = (key or "").strip()
    if not key:
        raise SignInError(f"Enter the organization API key: {ORG_KEY_HELP}")
    acct = load(record, env=env, kr=kr, use_keyring=use_keyring)
    api = base_url(acct.api_host)
    kind, ident, _ = whoami(api, key)
    if kind == "project":
        raise SignInError("That's a project API key: the plugin keeps an organization API key. Set a project key in "
                          "C3D_PROJECT_API_KEY instead")
    name = None
    if acct.project_id is not None:
        name = f"{acct.project_name} (project {acct.project_id})" if acct.project_name else f"project {acct.project_id}"
        status, words = can_list(api, key, acct.project_id)
        if status == 0:
            raise SignInError(f"no answer from Cognitive3D ({words})")
        if status in (401, 403):
            raise SignInError(f"That key can't read {name}'s sessions (HTTP {status}): use {ORG_KEY_HELP}, in the "
                              "organization that holds the project")
        if status != 200:
            raise SignInError(f"Cognitive3D refused to list {name}'s sessions with that key (HTTP {status}): {words}")
    if kr is None and use_keyring:
        kr, why = keyring_backend()
    else:
        why = "the keyring was turned off"
    if kr is None:
        raise SignInError(f"The key {f'reads {name}' if name else 'is right'}, but this computer can't keep it: {why}. "
                          "Set it as an environment variable instead (C3D_ORG_API_KEY)")
    kr.set_password(SERVICE, _entry(acct.api_host, "org"), key)
    acct.read_kind, acct.read_key = "org", key
    acct.sources["read"] = "keyring"
    return acct


def login(record, *, ask_secret, env=None, kr=None, use_keyring=True):
    """The command's `login`: asks for the three keys, checks them with C3D and keeps them. -> the Account."""
    save_keys(record, ask_secret("Developer Key: "), ask_secret("Application Key: "), env=env, kr=kr,
              use_keyring=use_keyring)
    return save_org_key(record, ask_secret("Organization API key: "), env=env, kr=kr, use_keyring=use_keyring)
