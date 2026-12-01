"""`c3d-isaac import`, the organization key and the panel's Import tab logic (CI), against the stand-in for C3D: the key
checked, kept beside the other two and kept when they're saved again; the organization's tags; the command, once per
way of picking sessions, its JSON, exit codes and an output that exists; no key with and without a terminal; and the
panel's import into a new folder."""
import json
import time
from pathlib import Path

import pytest

import cognitive3d_isaac.account as A
import cognitive3d_isaac.doctor as D
from cognitive3d_isaac import cli
from cognitive3d_isaac.panel import IMPORT_STAMP, Panel
from cognitive3d_isaac.state import Record
from test_account import APP_KEY, DEV_KEY, ORG_KEY, PROJECT_KEY, Keyring, answers, hosts, sign_in
from test_account import fake  # noqa: F401 - the fixture
from test_import import er_copy, uploader

OTHER_ORG_KEY = "orgkey-elsewhere-0123456789ab"
ENV = ("C3D_ORG_API_KEY", "C3D_PROJECT_API_KEY", "C3D_APPLICATION_API_KEY", "C3D_DEVELOPER_API_KEY", "C3D_PROJECT_ID",
       "C3D_DATA_HOST", "C3D_API_HOST")


@pytest.fixture
def record(tmp_path):
    r = Record(tmp_path / "state.sqlite3")
    yield r
    r.close()


@pytest.fixture
def strict(fake):  # noqa: F811
    """C3D refuses the session listing to a key that can't read the project; one more organization with a key."""
    fake.check_reads = True
    fake.read_keys[OTHER_ORG_KEY] = ("org", 6)
    fake.orgs[6] = [{"id": 900, "name": "Elsewhere"}]
    return fake


def test_the_org_key_is_checked_kept_and_stays_when_the_upload_keys_are_saved_again(strict, record):
    c3d, kr = strict, Keyring()
    # saved before the project keys: kept once C3D takes it as an organization key; whether it reads the
    # project is checked once the Developer Key names it
    with pytest.raises(A.SignInError, match="That's a project API key"):
        A.save_org_key(record, PROJECT_KEY, env=hosts(c3d), kr=kr)
    early = A.save_org_key(record, OTHER_ORG_KEY, env=hosts(c3d), kr=kr)
    assert (early.project_id, early.read_key) == (None, OTHER_ORG_KEY)
    assert kr.store[(A.SERVICE, f"{c3d.url}/org")] == OTHER_ORG_KEY
    sign_in(c3d, record, kr)
    later = A.load(record, env={}, kr=kr)
    assert later.read_key == OTHER_ORG_KEY and D._reads(later, plain=True)[-1].level == "fatal"  # can't read 719
    del kr.store[(A.SERVICE, f"{c3d.url}/org")]
    for key, words in (("", "Enter the organization API key: an organization API key with the Read role"),
                       ("orgkey-unknown-0123456789abc", "doesn't take this key as an organization API key"),
                       (PROJECT_KEY, "That's a project API key"),
                       (OTHER_ORG_KEY, r"can't read Robots \(project 719\)'s sessions \(HTTP 403\)")):
        with pytest.raises(A.SignInError, match=words) as e:
            A.save_org_key(record, key, env={}, kr=kr)
        assert key not in str(e.value) or not key
    assert (A.SERVICE, f"{c3d.url}/org") not in kr.store
    with pytest.raises(A.SignInError, match="this computer can't keep it.*C3D_ORG_API_KEY"):  # keys from variables
        A.save_org_key(record, ORG_KEY, env=hosts(c3d) | {"C3D_DEVELOPER_API_KEY": DEV_KEY}, kr=None,
                       use_keyring=False)
    acct = A.save_org_key(record, f"  {ORG_KEY} ", env={}, kr=kr)
    assert (acct.read_kind, acct.read_key, acct.sources["read"]) == ("org", ORG_KEY, "keyring")
    assert kr.store[(A.SERVICE, f"{c3d.url}/org")] == ORG_KEY
    again = A.load(record, env={}, kr=kr)
    assert (again.read_kind, again.read_key, again.sources["read"]) == ("org", ORG_KEY, "keyring")
    assert again.c3d().can_read  # so uploads read back
    sign_in(c3d, record, kr)  # the two upload keys again: the organization key stays
    assert A.load(record, env={}, kr=kr).read_key == ORG_KEY and len(kr.store) == 3
    env = A.load(record, env={"C3D_ORG_API_KEY": OTHER_ORG_KEY}, kr=kr)
    assert (env.read_key, env.sources["read"]) == (OTHER_ORG_KEY, "environment")


def test_the_organizations_tags(fake, record):  # noqa: F811
    assert A.tag_titles(fake.url, ORG_KEY) == ["test", "good"]
    with pytest.raises(A.SignInError, match="type the tag"):
        A.tag_titles(fake.url, PROJECT_KEY)  # a project key: C3D lists an organization's tags only to its keys


def test_recipe_full_is_the_default():
    assert cli.parser().parse_args(["upload", "a.hdf5"]).recipe == "full"
    assert cli.parser().parse_args(["watch"]).recipe == "full"


# -- the command

@pytest.fixture
def setup(fake, tmp_path, monkeypatch):  # noqa: F811
    """Signed in with keys from the environment and the organization key in it; go2's three episodes uploaded from this
    computer (so the record knows the file), the second tagged `good`. -> (fake, session ids, the uploaded file)."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in (hosts(fake) | {"C3D_DEVELOPER_API_KEY": DEV_KEY, "C3D_APPLICATION_API_KEY": APP_KEY,
                                "C3D_ORG_API_KEY": ORG_KEY}).items():
        monkeypatch.setenv(k, v)
    record = Record()
    try:
        path = er_copy(tmp_path, "go2")
        res = uploader(fake, record, tmp_path).upload(path)
    finally:
        record.close()
    assert res.status == "uploaded", res.reason
    fake.sessions[res.sessions[1]]["properties"]["c3d.session_tag.good"] = True
    return fake, res.sessions, path


def test_import_by_tag_copies_the_file_uploaded_from_here(setup, tmp_path, capsys):
    c3d, (a, b, c), path = setup
    out = tmp_path / "imports"
    assert cli.main(["import", "--tag", "good", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert f"{b}  copied from {path}" in text and a not in text and c not in text
    assert f"Imported 1, skipped 0, failed 0. Manifest: {out / 'import.json'}" in text
    assert (out / path.name).is_file() and json.loads((out / "import.json").read_text())["episodes"][0]["how"] == \
        "copied"
    assert cli.main(["import", "--tag", "good", "--out", str(out)]) == 1  # nothing that exists is overwritten
    assert "won't overwrite" in capsys.readouterr().err


def test_import_by_links_rebuilds_and_by_where_prints_json(setup, tmp_path, capsys):
    c3d, (a, b, c), path = setup
    link = f"https://replay.example.com/project/719?sessionIds=%5B%22{a}%22%2C%22{c}%22%5D"
    assert cli.main(["import", "--sessions", link, "--rebuild", "--out", str(tmp_path / "links")]) == 0
    text = capsys.readouterr().out
    assert f"{a}  rebuilt: asked to rebuild" in text and f"{c}  rebuilt: asked to rebuild" in text
    assert cli.main(["import", "--where", "episode=episode_00002", "--where", "recorder=episode_recorder", "--json",
                     "--out", str(tmp_path / "where")]) == 0
    got = json.loads(capsys.readouterr().out)
    assert [e["session"] for e in got["episodes"]] == [c] and got["manifest"].endswith("import.json")
    c3d.sessions["1794000000_other-0"] = {"properties": {"c3d.sessionname": "not ours"}, "events": [],
                                           "scene": "scene-1", "version": 1}
    assert cli.main(["import", "--sessions", "1794000000_other-0", "--out", str(tmp_path / "none")]) == 1
    text = capsys.readouterr().out
    assert "1794000000_other-0  skipped: no c3d.isaac.file_hash" in text and "Nothing imported (skipped 1)" in text


def test_import_arguments(setup, tmp_path, capsys):
    assert cli.main(["import", "--out", str(tmp_path / "x")]) == 2
    assert "say which sessions" in capsys.readouterr().err
    assert cli.main(["import", "--sessions", "hello", "--out", str(tmp_path / "x")]) == 2
    assert "neither a Session Replay link nor a session id" in capsys.readouterr().err
    assert cli.main(["import", "--where", "outcome", "--out", str(tmp_path / "x")]) == 2
    assert "a filter is key=value" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["import", "--tag", "good"])  # --out is required
    assert not (tmp_path / "x").exists()


def test_import_without_an_org_key_asks_once_in_a_terminal(setup, tmp_path, monkeypatch, capsys):
    c3d, (a, b, c), path = setup
    monkeypatch.delenv("C3D_ORG_API_KEY")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert cli.main(["import", "--tag", "good", "--out", str(tmp_path / "x")]) == 1
    err = capsys.readouterr().err
    assert "Organization Settings > Manage API Keys" in err and "c3d-isaac login --org-key" in err
    kr = Keyring()
    monkeypatch.setattr(A, "keyring_backend", lambda: (kr, None))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", answers(ORG_KEY))
    assert cli.main(["import", "--tag", "good", "--out", str(tmp_path / "y")]) == 0
    captured = capsys.readouterr()
    assert "Organization key saved, in the OS keyring: it reads Robots (project 719)" in captured.err
    assert f"{b}  copied" in captured.out and ORG_KEY not in captured.out + captured.err
    assert kr.store[(A.SERVICE, f"{c3d.url}/org")] == ORG_KEY
    monkeypatch.setattr("getpass.getpass", answers("orgkey-unknown-0123456789abc"))
    assert cli.main(["login", "--org-key"]) == 1  # replaced only by a key C3D takes
    assert kr.store[(A.SERVICE, f"{c3d.url}/org")] == ORG_KEY
    assert cli.main(["status"]) == 0
    assert "organization key  ending ...WXYZ, from the keyring" in capsys.readouterr().out


# -- the panel

def test_the_panel_imports_into_a_new_folder_each_time(setup, tmp_path):
    c3d, (a, b, c), path = setup
    kr = Keyring()
    panel = Panel(env=hosts(c3d) | {"C3D_DEVELOPER_API_KEY": DEV_KEY, "C3D_APPLICATION_API_KEY": APP_KEY},
                  kr=kr)  # the record the upload went into, which knows the file
    try:
        assert panel.org_key() is None
        with pytest.raises(ValueError, match="Pick a tag"):
            panel.import_sessions(out=str(tmp_path / "p"))
        with pytest.raises(ValueError, match="Choose a folder"):
            panel.import_sessions(tag="good")
        with pytest.raises(ValueError, match="Enter the organization key in Settings first"):
            panel.import_sessions(tag="good", out=str(tmp_path / "p"))
        panel.save_org_key(ORG_KEY)
        assert panel.org_key() == ("Organization key ending ...WXYZ, saved", True)
        assert panel.tags() == ["test", "good"]
        lines = []
        target, report = panel.import_sessions(tag=" good ", out=str(tmp_path / "p"), log=lines.append, now=0)
        assert target == tmp_path / "p" / f"import-{time.strftime(IMPORT_STAMP, time.localtime(0))}"
        assert any(line.startswith("C3D lists 1 sessions") for line in lines), lines
        rows = panel.import_rows(report)
        assert [(r.session, r.label, r.color) for r in rows] == [(b, "Copied", "good")]
        assert rows[0].why == f"from {path}" and Path(rows[0].output) == target / path.name
        assert panel.import_summary(target, report) == f"Imported 1 (1 copied, 0 rebuilt) into {target.name}."
        assert panel.import_folder() == str(tmp_path / "p")
        target2, report = panel.import_sessions(links=f"{a}\n  {c} 1794000001_nobody-0", out=str(tmp_path / "p"),
                                                look_in=str(tmp_path / "src"))
        assert target2 != target and len(report.episodes) == 2
        rows = panel.import_rows(report)
        assert [r.label for r in rows] == ["Copied", "Copied", "Skipped"]
        assert "no such session" in rows[2].why
        assert panel.import_summary(target2, report).endswith("; 1 skipped.")
        panel.env = panel.env | {"C3D_ORG_API_KEY": ORG_KEY}
        panel._account = (0.0, None)
        assert panel.org_key() == ("Organization key ending ...WXYZ, from an environment variable", False)
    finally:
        panel.close()
