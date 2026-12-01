"""The module that registers a task from the user's own package is found by itself, without Isaac Lab. Each
test builds packages in a temporary folder that register ids with a stand-in registry (`fake_gym_<id>`)."""
import importlib
import json
import os
import sys
import textwrap
import uuid

import pytest

from cognitive3d_isaac.readers import task_finder
from cognitive3d_isaac.readers.task_finder import find_registering_module, module_name, search_roots


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A folder on sys.path, a stand-in registry module in it, and a helper writing files there. Module names carry a
    suffix of their own, so nothing one test imports is in sys.modules for another."""
    tag = uuid.uuid4().hex[:8]
    root = tmp_path / "root"
    root.mkdir()
    reg = f"fake_gym_{tag}"
    (root / f"{reg}.py").write_text("registry = set()\n\ndef register(id, **kw):\n    registry.add(id)\n")
    monkeypatch.syspath_prepend(str(root))
    importlib.invalidate_caches()

    def write(rel, text):
        p = root / rel.format(tag=tag)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text).format(reg=reg, tag=tag))
        importlib.invalidate_caches()
        return p

    def registered(task):
        return lambda: task in importlib.import_module(reg).registry

    yield type("World", (), {"root": root, "tag": tag, "write": staticmethod(write),
                             "registered": staticmethod(registered)})
    for name in [m for m in sys.modules if tag in m]:
        del sys.modules[name]


def test_a_task_registered_in_a_project_folder_is_found_and_imported(world):
    """Isaac Lab's project layout: the register call in a module below the package, not in its __init__.py."""
    world.write("proj_{tag}/__init__.py", "")
    world.write("proj_{tag}/tasks/__init__.py", "")
    world.write("proj_{tag}/tasks/reach.py", """
        import {reg} as gym
        gym.register(id="My-Reach-{tag}-v0", entry_point="x")
    """)
    task = f"My-Reach-{world.tag}-v0"
    found, why = find_registering_module(task, world.registered(task), roots=[(str(world.root), True)])
    assert found == f"proj_{world.tag}.tasks.reach" and why == []
    assert world.registered(task)()


def test_in_site_packages_only_init_files_are_read(world):
    """There only __init__.py is read (where Isaac Lab tasks register): a register call in another module isn't found."""
    world.write("pkg_{tag}/__init__.py", """
        import {reg}
        {reg}.register(id='Pkg-{tag}-v0')
    """)
    world.write("deep_{tag}/__init__.py", "")
    world.write("deep_{tag}/mod.py", """
        import {reg}
        {reg}.register(id="Deep-{tag}-v0")
    """)
    found, _ = find_registering_module(f"Pkg-{world.tag}-v0", world.registered(f"Pkg-{world.tag}-v0"),
                                       roots=[(str(world.root), False)])
    assert found == f"pkg_{world.tag}"
    found, _ = find_registering_module(f"Deep-{world.tag}-v0", world.registered(f"Deep-{world.tag}-v0"),
                                       roots=[(str(world.root), False)])
    assert found is None


def test_candidates_that_dont_register_it_are_skipped_and_say_why(world):
    """A module that names the id without registering it is imported and passed over; one that raises on import is
    skipped with the reason; the search goes on to the one that registers it."""
    task = f"Real-{world.tag}-v0"
    world.write("a_mentions_{tag}/__init__.py", f"# register(id=\"{task}\") is done elsewhere\n")
    world.write("b_broken_{tag}/__init__.py", f"X = \"{task}\"  # for register(\nraise ImportError('no torch here')\n")
    world.write("c_real_{tag}/__init__.py", """
        import {reg}
        {reg}.register(id="Real-{tag}-v0")
    """)
    found, why = find_registering_module(task, world.registered(task), roots=[(str(world.root), True)])
    assert found == f"c_real_{world.tag}"
    assert any(f"b_broken_{world.tag}" in w and "ImportError: no torch here" in w for w in why), why


def test_a_loose_script_naming_the_task_is_never_imported(world):
    """A recording script names its task and may call register; importing it would run it."""
    task = f"Script-{world.tag}-v0"
    world.write("scripts/run_{tag}.py", f"""
        import {{reg}}
        {{reg}}.register(id="{task}")
        open(r"{world.root}/ran", "w").close()
    """)
    found, _ = find_registering_module(task, world.registered(task), roots=[(str(world.root), True)])
    assert found is None and not (world.root / "ran").exists()


def test_nothing_registers_it(world):
    world.write("other_{tag}/__init__.py", "")
    found, why = find_registering_module("Nobody-v0", lambda: False, roots=[(str(world.root), True)])
    assert found is None and why == []


def test_module_names(tmp_path):
    for rel in ("src/top/__init__.py", "src/top/sub/__init__.py", "src/top/sub/tasks.py", "loose.py"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    assert module_name(tmp_path / "src/top/__init__.py") == "top"
    assert module_name(tmp_path / "src/top/sub/__init__.py") == "top.sub"
    assert module_name(tmp_path / "src/top/sub/tasks.py") == "top.sub.tasks"
    assert module_name(tmp_path / "loose.py") == "loose"
    (tmp_path / "my-proj").mkdir()
    (tmp_path / "my-proj" / "__init__.py").write_text("")
    assert module_name(tmp_path / "my-proj" / "__init__.py") is None  # not a Python name


def test_editable_installs_come_first_then_the_path_then_site_packages(tmp_path, monkeypatch):
    """Users' own projects are where their tasks are: editable sources, then folders on the path outside site-packages
    (every .py file), then site-packages (__init__.py only)."""
    editable, own, sp = tmp_path / "editable_src", tmp_path / "own", tmp_path / "venv" / "site-packages"
    for d in (editable, own, sp):
        d.mkdir(parents=True)

    class Dist:
        def read_text(self, name):
            return json.dumps({"url": editable.as_uri(), "dir_info": {"editable": True}})

    monkeypatch.setattr(task_finder.importlib.metadata, "distributions", lambda: [Dist()])
    monkeypatch.setattr(sys, "path", [str(sp), str(own), ""] + sys.path)
    mine = {os.path.realpath(d) for d in (editable, own, sp)}
    real = os.path.realpath
    assert [r for r in search_roots() if r[0] in mine] == [(real(editable), True), (real(own), True), (real(sp), False)]
