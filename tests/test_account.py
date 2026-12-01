"""The keys, status and doctor (CI), against the local stand-in for C3D and a keyring of the test's own: the Developer
Key and the Application Key, the project from the Developer Key, the environment over the keyring, an optional read key
for the readback, no keyring, every doctor verdict, and keys never shown."""
import email.utils
import shutil
import time
from pathlib import Path

import pytest

import cognitive3d_isaac.account as A
import cognitive3d_isaac.doctor as D
from cognitive3d_isaac import cli
from cognitive3d_isaac.c3d import NotSignedIn
from cognitive3d_isaac.state import Record
from conftest import er_folder
from fake_c3d import FakeC3D

FIX = Path(__file__).parent / "fixtures"
ORG_KEY = "orgkey-0123456789abcdefWXYZ"
PROJECT_KEY = "projectkey-0123456789abcdPQRS"
APP_KEY = "app-0123456789abcdefghKLMN"
DEV_KEY = "dev-0123456789abcdefghDEVK"
ISAAC = {"isaacsim": "6.2.0", "isaaclab": "3.0.0", "videoencoding": "omni.videoencoding-0.1.2"}


class Keyring:
    def __init__(self):
        self.store = {}

    def get_password(self, service, user):
        return self.store.get((service, user))

    def set_password(self, service, user, value):
        self.store[(service, user)] = value

    def delete_password(self, service, user):
        del self.store[(service, user)]


@pytest.fixture
def fake():
    f = FakeC3D()
    f.read_keys = {ORG_KEY: ("org", 5), PROJECT_KEY: ("project", 719)}
    f.orgs = {5: [{"id": 718, "name": "Arms"}, {"id": 719, "name": "Robots"}]}
    f.data_keys = {719: [{"id": 1, "apiKey": "old-0123456789abcdefOLDK", "valid": False, "createdAt": 1},
                         {"id": 2, "apiKey": APP_KEY, "valid": True, "createdAt": 2}],
                   718: [{"id": 3, "apiKey": "arms-0123456789abcdeARMS", "valid": True, "createdAt": 1}]}
    f.dev_keys = {DEV_KEY: (719, None), "expired-0123456789abcEXPD": (719, "Key expired.")}
    yield f
    f.close()


@pytest.fixture
def record(tmp_path):
    r = Record(tmp_path / "state.sqlite3")
    yield r
    r.close()


def answers(*values):
    it = iter(values)
    return lambda prompt="": next(it)


def hosts(fake):
    return {"C3D_DATA_HOST": fake.url, "C3D_API_HOST": fake.url}


def sign_in(fake, record, kr, dev=DEV_KEY, app=APP_KEY, **kw):
    """Settings > API keys' Save: the two project keys typed in."""
    return A.save_keys(record, dev, app, env=hosts(fake), kr=kr, **kw)


def test_masks_and_hosts():
    assert A.mask(ORG_KEY) == "ending ...WXYZ" and A.mask("short") == "<5 characters>" and A.mask(None) == "<none>"
    assert A.read_header(ORG_KEY) == ORG_KEY and A.read_header("abc") == "APIKEY:ORGANIZATION abc"
    assert A.check_host("h", "api.example.com") and A.check_host("h", "localhost:8443")
    for bad in ("https://api.example.com", "api.example.com/v0", "user@api.example.com", "api.example.com:99999"):
        with pytest.raises(A.SignInError):
            A.check_host("C3D_API_HOST", bad)


def test_session_replay_links_use_the_project_route():
    assert A.replay_link("api.example.com", 719, "1794445802_isaac-3e7a382cc6e4-0") == \
        "https://replay.example.com/project/719?sessionIds=%5B%221794445802_isaac-3e7a382cc6e4-0%22%5D"


def test_the_developer_key_says_which_project_and_both_keys_are_kept(fake, record):
    kr = Keyring()
    kr.store[(A.SERVICE, f"{fake.url}/project")] = PROJECT_KEY  # a key the previous version kept
    acct = sign_in(fake, record, kr)
    assert (acct.project_id, acct.project_name, acct.app_key, acct.read_key) == (719, "Robots", APP_KEY, None)
    assert kr.store == {(A.SERVICE, f"{fake.url}/application"): APP_KEY,
                        (A.SERVICE, f"{fake.url}/developer"): DEV_KEY}
    again = A.load(record, env={}, kr=kr)  # the hosts they were saved for
    assert (again.project_id, again.project_name, again.app_key, again.dev_key, again.read_key) == \
        (719, "Robots", APP_KEY, DEV_KEY, None)
    assert again.missing(reads=False) == [] and again.missing() == ["C3D_ORG_API_KEY"]
    with pytest.raises(NotSignedIn, match="C3D_ORG_API_KEY"):
        again.c3d()  # no upload without the organization key


def test_login_asks_for_the_three_keys(fake, record):
    kr = Keyring()
    acct = A.login(record, ask_secret=answers(DEV_KEY, APP_KEY, ORG_KEY), env=hosts(fake), kr=kr)
    assert (acct.project_id, acct.read_kind, acct.read_key) == (719, "org", ORG_KEY) and acct.missing() == []
    assert kr.store[(A.SERVICE, f"{fake.url}/org")] == ORG_KEY and A.load(record, env={}, kr=kr).c3d().can_read


def test_saving_keys_says_what_went_wrong(fake, record):
    for kw, words in (({"app": ""}, "Enter both keys: the Developer Key and the Application Key"),
                      ({"app": DEV_KEY}, "The two keys are the same"),
                      ({"dev": APP_KEY, "app": DEV_KEY}, "refused the Developer Key: Nonexistent API key."),
                      ({"dev": "expired-0123456789abcEXPD"}, "refused the Developer Key: Key expired."),
                      ({"app": "arms-0123456789abcdeARMS"}, "isn't the one Cognitive3D has for Robots")):
        with pytest.raises(A.SignInError, match=words):
            sign_in(fake, record, Keyring(), **kw)
    assert record.setting("account") is None  # nothing kept from a refusal


def test_without_a_keyring_the_keys_are_checked_and_the_variables_named(fake, record):
    with pytest.raises(A.SignInError) as e:
        sign_in(fake, record, None, use_keyring=False)
    text = str(e.value)
    assert "are right, but this computer can't keep them" in text and "C3D_DEVELOPER_API_KEY" in text
    assert DEV_KEY not in text and record.setting("account")["project_id"] == 719


def test_saving_again_replaces_the_keys(fake, record):
    kr = Keyring()
    sign_in(fake, record, kr)
    fake.dev_keys["dev-second-0123456789abcd"] = (719, None)
    sign_in(fake, record, kr, dev="dev-second-0123456789abcd")
    assert kr.store[(A.SERVICE, f"{fake.url}/developer")] == "dev-second-0123456789abcd" and len(kr.store) == 2


def test_the_environment_wins_one_value_at_a_time_and_a_read_key_turns_the_readback_on(fake, record):
    kr = Keyring()
    sign_in(fake, record, kr)
    acct = A.load(record, env={"C3D_APPLICATION_API_KEY": "env-app", "C3D_PROJECT_ID": "718"}, kr=kr)
    assert (acct.app_key, acct.project_id, acct.dev_key) == ("env-app", 718, DEV_KEY)
    assert (acct.sources["application"], acct.sources["project"], acct.sources["developer"]) == \
        ("environment", "environment", "keyring")
    with pytest.raises(A.SignInError, match="set both or neither"):
        A.load(record, env={"C3D_API_HOST": "api.example.com"}, kr=kr)
    with pytest.raises(A.SignInError, match="both set"):
        A.load(record, env={"C3D_ORG_API_KEY": "a", "C3D_PROJECT_API_KEY": "b"}, kr=kr)
    fresh = Record(record.path.parent / "fresh.sqlite3")
    assert A.load(fresh, env={}, kr=None, use_keyring=False).api_host == A.DEFAULT_HOSTS[1]
    one = A.load(fresh, env=hosts(fake) | {"C3D_DEVELOPER_API_KEY": DEV_KEY}, kr=None, use_keyring=False)
    assert (one.project_id, one.project_name, one.app_key, one.sources["project"], one.sources["application"]) == \
        (719, "Robots", APP_KEY, "Developer Key", "Developer Key")
    assert one.missing() == ["C3D_ORG_API_KEY"] and one.missing(plain=True) == ["the organization key"]
    reads = A.load(fresh, env=hosts(fake) | {"C3D_ORG_API_KEY": ORG_KEY, "C3D_DEVELOPER_API_KEY": DEV_KEY,
                                             "C3D_APPLICATION_API_KEY": APP_KEY}, kr=None, use_keyring=False)
    assert reads.missing() == [] and reads.project_id == 719 and reads.c3d().can_read
    nobody = A.load(fresh, env=hosts(fake) | {"C3D_DEVELOPER_API_KEY": "unknown-0123456789abcdefg",
                                              "C3D_APPLICATION_API_KEY": APP_KEY}, kr=None, use_keyring=False)
    assert nobody.project_id is None and nobody.missing()[0].startswith("C3D_PROJECT_ID")
    assert nobody.missing(plain=True) == ["the organization key"]


def test_the_server_is_cognitive3ds_unless_changed_and_keys_stay_with_theirs(fake, record):
    """Settings > Server: Cognitive3D's own by default; another API host is checked and kept with its data host
    beside it; keys belong to a server, so a switch asks for that one's and switching back finds them again; the
    environment sets it for a run and can't be overridden here."""
    kr = Keyring()
    assert A.server(record, env={}) == ("api.cognitive3d.com", "data.cognitive3d.com", "default")
    for bad, why in (("", "Enter the API host"), ("https://api.example.com", "bare host name"), ("api.", "bare host"),
                     ("example.com", "starts with api."), ("api", "starts with api.")):
        with pytest.raises(A.SignInError, match=why):
            A.save_host(record, bad, env={})
    assert record.setting("account") is None  # nothing kept from a refusal
    assert A.hosts_for(" api.example.com ") == ("api.example.com", "data.example.com")  # the panel shows it as typed
    assert A.hosts_for("api.cognitive3d.com") == A.DEFAULT_HOSTS[::-1] and A.hosts_for(fake.url) == (fake.url, fake.url)
    assert A.save_host(record, " api.example.com ", env={}) == ("api.example.com", "data.example.com")
    assert A.server(record, env={}) == ("api.example.com", "data.example.com", "settings")
    assert A.load(record, env={}, kr=kr).missing(plain=True) == ["the Developer Key", "the Application Key",
                                                                 "the organization key"]
    assert A.save_host(record, fake.url, env={}) == (fake.url, fake.url)  # the stand-in serves both
    A.save_keys(record, DEV_KEY, APP_KEY, env={}, kr=kr)  # saved for the server set here
    A.save_org_key(record, ORG_KEY, env={}, kr=kr)
    A.save_host(record, fake.url, env={})  # the same server: the project stays
    assert record.setting("account")["project_id"] == 719 and A.load(record, env={}, kr=kr).missing() == []
    A.save_host(record, "api.example.com", env={})
    assert record.setting("account") == {"data_host": "data.example.com", "api_host": "api.example.com"}
    away = A.load(record, env={}, kr=kr)
    assert (away.dev_key, away.app_key, away.read_key) == (None, None, None) and len(kr.store) == 3
    A.save_host(record, fake.url, env={})
    back = A.load(record, env={}, kr=kr)
    assert (back.dev_key, back.app_key, back.read_key, back.project_id) == (DEV_KEY, APP_KEY, ORG_KEY, 719)
    assert back.missing() == [] and back.sources["project"] == "Developer Key"
    A.save_host(record, A.DEFAULT_HOSTS[1], env={})
    assert A.server(record, env={}) == ("api.cognitive3d.com", "data.cognitive3d.com", "default")
    with pytest.raises(A.SignInError, match="C3D_DATA_HOST and C3D_API_HOST set the server for this run"):
        A.save_host(record, "api.example.com", env=hosts(fake))
    assert A.server(record, env=hosts(fake)) == (fake.url, fake.url, "environment")
    assert A.server(record, env={})[2] == "default"


def test_inside_isaac_sim_the_os_keyring_is_asked_for_by_name(monkeypatch):
    """In Kit, keyring sees no entry points and falls back to its fail backend, although the OS's works. The
    plugin then asks the OS's own backends by name; an explicit null backend (as the tests set) still means off. Stand-in
    backends only: never the real keyring."""
    import sys
    import types

    import keyring
    from keyring.backends import fail, null

    class Usable:
        priority = 5

    class Unusable:
        @classmethod
        def _no(cls):
            raise RuntimeError("no D-Bus")
        priority = property(_no)

    mod = types.ModuleType("c3d_fake_os_keyring")
    mod.Usable, mod.Unusable = Usable, Unusable
    monkeypatch.setitem(sys.modules, "c3d_fake_os_keyring", mod)
    chosen = []
    monkeypatch.setattr(keyring, "set_keyring", chosen.append)
    monkeypatch.setattr(keyring, "get_keyring", lambda: fail.Keyring())
    monkeypatch.setattr(A, "OS_BACKENDS", (("c3d_fake_os_keyring", "Unusable"), ("no.such.module", "Keyring"),
                                           ("c3d_fake_os_keyring", "Usable")))
    assert A._find_keyring() == (keyring, None) and type(chosen[0]) is Usable
    monkeypatch.setattr(A, "OS_BACKENDS", (("c3d_fake_os_keyring", "Unusable"),))
    assert A._find_keyring() == (None, "no OS keyring backend here (common on headless machines)")
    monkeypatch.setattr(keyring, "get_keyring", lambda: null.Keyring())
    assert A._find_keyring()[1].startswith("the keyring is turned off") and len(chosen) == 1


# -- doctor

def doctor(fake, record, kr, env=None, **kw):
    return {c.name: c for c in D.run(record, env=env or {}, kr=kr, isaac=kw.pop("isaac", ISAAC), **kw)}


def test_doctor_passes_the_three_keys_and_fails_without_the_organization_key(fake, record):
    kr = Keyring()
    sign_in(fake, record, kr)
    fake.date = email.utils.formatdate(time.time(), usegmt=True)
    checks = doctor(fake, record, kr)
    org = checks["Organization key"]
    assert org.level == "fatal" and org.detail.startswith("not set: nothing is uploaded without it")
    assert "c3d-isaac login --org-key" in org.remedy and "API host" not in checks
    kr.store[(A.SERVICE, f"{fake.url}/org")] = ORG_KEY
    checks = doctor(fake, record, kr)
    assert all(c.level == "ok" for c in checks.values()), [c for c in checks.values() if c.level != "ok"]
    assert {"data host", "clock", "Developer Key", "Application Key belongs to the project", "project",
            "API host", "Organization key", "Isaac Sim", "Isaac Lab", "folders"} <= set(checks)
    text = D.render(D.run(record, env={}, kr=kr, isaac=ISAAC))
    assert "ending ...DEVK" in text and APP_KEY not in text and DEV_KEY not in text


def test_doctor_says_whether_each_task_package_imports(fake, record, tmp_path, monkeypatch):
    """One line per saved package: ok when it imports, a warning (not a failure) with what it raised when it doesn't."""
    (tmp_path / "pkgs").mkdir()
    (tmp_path / "pkgs" / "c3d_broken_tasks.py").write_text("raise RuntimeError('needs a GPU')\n")
    monkeypatch.syspath_prepend(str(tmp_path / "pkgs"))
    record.put_setting("task_packages", ["json", "c3d_no_such_tasks", "c3d_broken_tasks"])
    kr = Keyring()
    sign_in(fake, record, kr)
    checks = doctor(fake, record, kr, plain=True)
    assert checks["task package json"].level == "ok" and checks["task package json"].detail == "imports"
    gone, broken = checks["task package c3d_no_such_tasks"], checks["task package c3d_broken_tasks"]
    assert gone.level == broken.level == "advisory"
    assert "ModuleNotFoundError" in gone.detail and "RuntimeError: needs a GPU" in broken.detail
    assert gone.remedy.endswith("remove it from Settings > Task packages.")
    assert D.exit_code(list(checks.values())) == D.exit_code([c for n, c in checks.items() if "task package" not in n])


def test_doctor_checks_a_read_key_when_one_is_set(fake, record):
    kr = Keyring()
    sign_in(fake, record, kr)
    for key in (PROJECT_KEY, ORG_KEY):
        var = "C3D_PROJECT_API_KEY" if key == PROJECT_KEY else "C3D_ORG_API_KEY"
        checks = doctor(fake, record, kr, env={var: key})
        org = checks["Organization key"]
        assert checks["API host"].level == "ok" and org.level == "ok"
        assert org.detail.endswith("from the environment: reads Robots (719), for uploads and import")
        assert key not in D.render(list(checks.values()))
    checks = doctor(fake, record, kr, env={"C3D_PROJECT_API_KEY": "projectkey-unknown-0123456789"})
    org = checks["Organization key"]
    assert org.level == "fatal" and "refused" in org.detail and "C3D_PROJECT_API_KEY" in org.remedy
    fake.read_keys["projectkey-arms-0123456789abc"] = ("project", 718)
    checks = doctor(fake, record, kr, env={"C3D_PROJECT_API_KEY": "projectkey-arms-0123456789abc"})
    assert checks["Organization key"].level == "fatal" and "is for project 718, not 719" in \
        checks["Organization key"].detail
    assert D.exit_code(list(checks.values())) == 1
    fake.check_reads = True  # another organization's key: C3D knows it, but it can't list project 719
    fake.read_keys["orgkey-elsewhere-0123456789ab"] = ("org", 6)
    checks = doctor(fake, record, kr, env={"C3D_ORG_API_KEY": "orgkey-elsewhere-0123456789ab"})
    assert checks["Organization key"].level == "fatal" and "can't read project 719's sessions (HTTP 403)" in \
        checks["Organization key"].detail
    kr.store[(A.SERVICE, f"{fake.url}/org")] = ORG_KEY  # saved: the row says so, and how to replace it
    org = doctor(fake, record, kr)["Organization key"]
    assert org.level == "ok" and "organization key ending ...WXYZ, from the keyring" in org.detail


def test_doctor_finds_an_application_key_from_another_project(fake, record):
    kr = Keyring()
    sign_in(fake, record, kr)
    c = doctor(fake, record, kr, env={"C3D_APPLICATION_API_KEY": "arms-0123456789abcdeARMS"})["Application Key"]
    assert c.level == "fatal" and "NOT the one C3D gives for project 719" in c.detail and "no error" in c.remedy


def test_doctor_finds_an_expired_developer_key(fake, record):
    kr = Keyring()
    sign_in(fake, record, kr)
    expired = "expired-0123456789abcEXPD"
    checks = doctor(fake, record, kr, env={"C3D_DEVELOPER_API_KEY": expired, "C3D_PROJECT_ID": "719"})
    assert checks["Developer Key"].level == "fatal" and "Key expired." in checks["Developer Key"].detail
    checks = doctor(fake, record, kr, env={"C3D_DEVELOPER_API_KEY": expired})  # nor does it say whose it is
    assert checks["project"].level == "fatal" and "Key expired." in checks["project"].detail
    assert D.exit_code(list(checks.values())) == 1


def test_doctor_finds_missing_keys_unreachable_hosts_the_clock_and_isaac(fake, record):
    checks = doctor(fake, record, None, use_keyring=False)
    assert checks["keyring"].level == "advisory"
    assert checks["Developer Key"].level == "fatal" and "c3d-isaac login" in checks["Developer Key"].remedy
    plain = {c.name: c for c in D.run(record, env={}, kr=None, use_keyring=False, isaac=ISAAC, plain=True)}
    assert plain["Developer Key"].remedy == "Enter it in Settings > API keys."
    assert "C3D_" not in " ".join(c.remedy for c in plain.values() if c.name != "keyring")
    env = {"C3D_DATA_HOST": "127.0.0.1:9", "C3D_API_HOST": "127.0.0.1:9", "C3D_PROJECT_ID": "719",
           "C3D_APPLICATION_API_KEY": APP_KEY, "C3D_DEVELOPER_API_KEY": DEV_KEY}
    checks = doctor(fake, record, None, env=env, use_keyring=False)
    assert checks["data host"].level == "fatal" and "no answer" in checks["data host"].detail
    kr = Keyring()
    sign_in(fake, record, kr)
    fake.date = email.utils.formatdate(time.time() - 600, usegmt=True)
    checks = doctor(fake, record, kr, isaac={"isaacsim": None, "isaaclab": "2.3.0"})
    assert checks["clock"].level == "advisory" and "ahead of C3D's" in checks["clock"].detail
    assert checks["Isaac Sim"].level == "fatal" and checks["Isaac Lab"].level == "advisory"
    plain = {c.name: c for c in D.run(record, env={}, kr=kr, isaac=ISAAC, plain=True)}
    assert "C3D_" not in plain["Organization key"].detail
    assert plain["Organization key"].remedy.startswith("Enter it in Settings > API keys")


def test_doctor_checks_each_folder(fake, record, tmp_path):
    kr = Keyring()
    sign_in(fake, record, kr)
    runs = tmp_path / "runs"
    shutil.copytree(er_folder("go2"), runs / "go2")
    record.put_folder(runs, mode="manual")
    record.put_folder(tmp_path / "gone")
    record.pending(next((runs / "go2").glob("*.hdf5")), str(runs), "still writing")
    checks = doctor(fake, record, kr)
    assert checks[f"folder {runs}"].level == "ok" and "1 still writing" in checks[f"folder {runs}"].detail
    assert checks[f"folder {tmp_path / 'gone'}"].level == "fatal"


# -- the commands

def test_login_and_status_commands(fake, tmp_path, monkeypatch, capsys):
    kr = Keyring()
    monkeypatch.setattr(A, "keyring_backend", lambda: (kr, None))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for k, v in hosts(fake).items():
        monkeypatch.setenv(k, v)
    for k in ("C3D_ORG_API_KEY", "C3D_PROJECT_API_KEY", "C3D_APPLICATION_API_KEY", "C3D_DEVELOPER_API_KEY",
              "C3D_PROJECT_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("getpass.getpass", answers(DEV_KEY, APP_KEY, ORG_KEY))
    assert cli.main(["login"]) == 0
    out = capsys.readouterr().out
    assert "Keys saved for Robots (project 719)" in out and DEV_KEY not in out and APP_KEY not in out
    assert ORG_KEY not in out
    record = Record()
    record.put_folder(tmp_path, mode="manual")
    path = tmp_path / "a.hdf5"
    path.write_bytes(b"x")
    h = record.see(path, str(tmp_path))
    record.put_file(h, status="failed", reason="HTTP 400: nope")
    record.put_sessions(h, {"scene_id": "s", "version": 1}, [{"id": "17_isaac-ab-0", "name": "a · episode 0"}])
    record.close()
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "Project: Robots (719)" in out and "ending ...DEVK, from the keyring" in out and APP_KEY not in out
    assert "organization key  ending ...WXYZ, from the keyring" in out and "Uploads           stopped" not in out
    assert "manual, **/*.hdf5: 1 failed" in out and "HTTP 400: nope" in out
    assert cli.main(["status", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Failed: HTTP 400: nope" in out and f"{fake.url}/project/719?sessionIds=%5B%2217_isaac-ab-0%22%5D" in out
    with pytest.raises(SystemExit):
        cli.main(["logout"])  # no such command: saving keys again replaces them


def test_the_doctor_command_exits_1_on_a_fatal_check(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for k in ("C3D_ORG_API_KEY", "C3D_PROJECT_API_KEY", "C3D_APPLICATION_API_KEY", "C3D_DEVELOPER_API_KEY",
              "C3D_PROJECT_ID", "C3D_DATA_HOST", "C3D_API_HOST"):
        monkeypatch.delenv(k, raising=False)
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  Developer Key: not set" in out and "Run c3d-isaac login" in out


def test_isaac_labs_release_comes_from_its_version_file_not_its_package(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    from cognitive3d_isaac import versions

    init = tmp_path / "source" / "isaaclab" / "isaaclab" / "__init__.py"
    init.parent.mkdir(parents=True)
    init.write_text("")
    (tmp_path / "VERSION").write_text("3.0.0\n")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(origin=str(init)))
    monkeypatch.setattr(versions, "_dist", lambda *names: "28.0.0" if "isaaclab" in names else "6.2.0.0")
    assert versions.isaac_lab() == ("3.0.0", "28.0.0")
    from cognitive3d_isaac.session.build import app_version
    assert app_version("isaaclab") == "3.0.0" and app_version("episode_recorder") == "6.2.0.0"
    (tmp_path / "VERSION").unlink()
    assert versions.isaac_lab() == (None, "28.0.0") and app_version("isaaclab") == "isaaclab 28.0.0"
    [lab] = [c for c in D._isaac({"isaacsim": "6.2.0.0", "isaaclab": None, "isaaclab_package": "28.0.0"})
             if c.name == "Isaac Lab"]
    assert lab.level == "advisory" and "isaaclab package is 28.0.0" in lab.detail


@pytest.mark.parametrize("layout", ["standalone", "pip"])
def test_the_video_encoder_is_found_outside_kit_where_each_kind_of_isaac_sim_install_keeps_it(layout, tmp_path,
                                                                                              monkeypatch):
    import importlib.util
    import sys
    from types import SimpleNamespace

    from cognitive3d_isaac import versions

    # a standalone install keeps its isaacsim package in python_packages and its extensions in the install folder; a pip
    # install keeps them inside the package. ISAAC_PATH: the install folder, as python.sh or the isaacsim package sets it.
    package = tmp_path / ("python_packages/isaacsim" if layout == "standalone" else "site-packages/isaacsim")
    root = tmp_path if layout == "standalone" else package
    (root / "extscache" / "omni.videoencoding-0.2.1+lx64").mkdir(parents=True)
    package.mkdir(parents=True, exist_ok=True)
    monkeypatch.delitem(sys.modules, "omni.kit.app", raising=False)
    monkeypatch.delenv("ISAAC_PATH", raising=False)
    spec = SimpleNamespace(submodule_search_locations=[str(package)])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert versions.video_encoder() == (None if layout == "standalone" else "omni.videoencoding-0.2.1+lx64")
    monkeypatch.setenv("ISAAC_PATH", str(root))
    assert versions.video_encoder() == "omni.videoencoding-0.2.1+lx64"
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)  # a Python without Isaac Sim has no encoder
    assert versions.video_encoder() is None


@pytest.mark.parametrize("how", ["kit", "python.sh", "pip"])
def test_isaac_sims_release_and_launcher_come_from_its_install_folder_however_it_was_started(how, tmp_path,
                                                                                          monkeypatch):
    """Standalone Isaac Sim isn't a pip install: its release is in its install folder's VERSION file, and a child Isaac
    Sim starts with the launcher there. The folder is ISAAC_PATH (python.sh, the pip package) or, in Kit started by
    isaac-sim.sh, the one above the app's own folder."""
    import importlib.util
    import os
    import sys
    from types import ModuleType, SimpleNamespace

    from cognitive3d_isaac import versions

    launcher = "python.bat" if os.name == "nt" else "python.sh"
    root = tmp_path / "isaac-sim"
    (root / "apps").mkdir(parents=True)
    (root / "VERSION").write_text("6.2.0-rc.14+release.52805.02189a84.gl\n")
    monkeypatch.delenv("ISAAC_PATH", raising=False)
    monkeypatch.delitem(sys.modules, "carb.settings", raising=False)
    monkeypatch.delitem(sys.modules, "carb.tokens", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(submodule_search_locations=[]))
    monkeypatch.setattr(versions, "_dist", lambda *names: "6.2.0.0" if how == "pip" else None)
    if how == "kit":  # Kit's settings name the app's folder: <install>/apps
        settings = ModuleType("carb.settings")
        settings.get_settings = lambda: SimpleNamespace(get_as_string=lambda path: str(root / "apps") if
                                                        path == "/app/folder" else "")
        monkeypatch.setitem(sys.modules, "carb.settings", settings)
    else:
        monkeypatch.setenv("ISAAC_PATH", str(root))
    assert versions.isaac_root() == root
    assert versions.isaac_sim() == ("6.2.0.0" if how == "pip" else "6.2.0")
    assert versions.kit_python() == sys.executable  # no launcher there: a pip install's own Python
    if how != "pip":
        (root / launcher).write_text("")
        assert versions.kit_python() == str(root / launcher)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    if how == "python.sh":  # ISAAC_PATH left over in a Python with no Isaac Sim names nothing
        assert versions.isaac_root() is None and versions.isaac_sim() is None
        assert versions.kit_python() == sys.executable


def test_doctor_says_when_isaac_sims_video_encoder_isnt_there():
    (c,) = D._encoder({"isaacsim": "6.2.0", "videoencoding": None})
    assert c.level == "advisory" and "camera images in Isaac Lab files aren't sent" in c.remedy
    (c,) = D._encoder(ISAAC)
    assert c.level == "ok" and "omni.videoencoding-0.1.2" in c.detail
