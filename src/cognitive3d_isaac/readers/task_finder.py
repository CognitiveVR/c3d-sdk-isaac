"""Finds the module that registers an Isaac Lab task this Python doesn't know yet.

Isaac Lab's recorder writes a task's name (`env_args.env_name`), never the package that registers it, and a task from
the user's own package is registered only once that package is imported. So when a file names a task that isn't
registered, the plugin looks for it itself, as a user would: it searches the code this Python can import for a register
call naming the task, imports that module, and asks the registry again. Nothing is installed or changed.

Where it looks, in order:
  1. the source folders of editable installs (`pip install -e`, uv's too): where users' own projects are, whether the
     install is a .pth line or an import hook;
  2. folders on the Python path outside site-packages, every .py file;
  3. site-packages and the folders under it (Isaac Sim's extensions), `__init__.py` files only: where Isaac Lab tasks
     register, and reading every module there would take minutes.

A full miss reads about 10,000 files (about 2 s in Isaac Lab 3.0's venv); it happens only for a task nothing registers.
Ids built at run time (an f-string, say) aren't found: Task packages in Settings is for those.

Pure Python, no Isaac imports: what "registered" means is passed in.
"""
import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import site
import sys
import sysconfig
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

MAX_BYTES = 1 << 20  # larger files are data, not task registrations
BUDGET_S = 60.0
SKIP_DIRS = {"__pycache__", "node_modules", "build", "dist"}  # and any folder whose name starts with "."
_REGISTER = re.compile(rb"\bregister\s*\(")
_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)


def _real(p):
    return os.path.realpath(p)


def _paths():
    try:
        return sysconfig.get_paths()
    except Exception:  # noqa: BLE001 - an embedded Python whose sysconfig data is missing
        return {}


def _site_dirs():
    out = set()
    for key in ("purelib", "platlib"):
        if _paths().get(key):
            out.add(_real(_paths()[key]))
    try:
        out.update(_real(p) for p in site.getsitepackages())
    except Exception:  # noqa: BLE001 - some embedded Pythons (Kit's) lack it
        pass
    try:
        out.add(_real(site.getusersitepackages()))
    except Exception:  # noqa: BLE001
        pass
    return out


def _stdlib_dirs():
    return {_real(_paths()[k]) for k in ("stdlib", "platstdlib") if _paths().get(k)}


def _inside(path, dirs):
    return any(path == d or path.startswith(d + os.sep) for d in dirs)


def editable_sources():
    """The source folders of the editable installs this Python has (direct_url.json with dir_info.editable)."""
    out = []
    for dist in importlib.metadata.distributions():
        try:
            text = dist.read_text("direct_url.json")
            info = json.loads(text) if text else {}
        except Exception:  # noqa: BLE001 - a broken install's metadata
            continue
        url = info.get("url", "") if isinstance(info, dict) else ""
        if (info.get("dir_info") or {}).get("editable") and url.startswith("file://"):
            path = unquote(urlparse(url).path)
            if os.path.isdir(path):
                out.append(path)
    return out


def search_roots():
    """[(folder, every .py file?)] in the order they're searched."""
    sites, stdlib = _site_dirs(), _stdlib_dirs()
    seen, roots, later = set(), [], []

    def add(path, every):
        rp = _real(path)
        if rp not in seen and os.path.isdir(rp):
            seen.add(rp)
            roots.append((rp, every))

    for path in editable_sources():
        add(path, True)
    for path in sys.path:
        if not path or not os.path.isdir(path):  # "" (the working folder, maybe a home folder) and zip files
            continue
        rp = _real(path)
        if _inside(rp, stdlib) and not _inside(rp, sites):
            continue
        if _inside(rp, sites) or "site-packages" in rp.split(os.sep) or "dist-packages" in rp.split(os.sep):
            later.append(rp)
        else:
            add(rp, True)
    for path in later:
        add(path, False)
    return roots


def _files(root, every):
    for here, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(files):
            if f == "__init__.py" or (every and f.endswith(".py")):
                yield os.path.join(here, f)


def module_name(path):
    """The dotted name `path` imports as: up from the file while its folder is a package. None when a part isn't a
    Python name."""
    p = Path(path)
    parts = [] if p.name == "__init__.py" else [p.stem]
    d = p.parent
    while (d / "__init__.py").is_file():
        parts.insert(0, d.name)
        d = d.parent
    if not parts or not all(_NAME.fullmatch(x) for x in parts):
        return None
    return ".".join(parts)


def find_registering_module(task, registered, roots=None, budget_s=BUDGET_S):
    """Import the module that registers `task` -> (its name or None, [why each candidate didn't do it]).

    registered(): whether the task is registered now. A candidate is a module in a package whose file names the task
    as a string next to a register( call; it's imported, and kept only if the task is registered after. An import that
    raises is skipped, with the reason. Modules whose package this Python can't import as is are skipped: nothing is
    added to sys.path."""
    needles = (f'"{task}"'.encode(), f"'{task}'".encode())
    why, tried = [], set()
    start = time.monotonic()
    for root, every in (search_roots() if roots is None else roots):
        for path in _files(root, every):
            if time.monotonic() - start > budget_s:
                why.append(f"stopped searching after {budget_s:.0f} s")
                return None, why
            try:
                if os.path.getsize(path) > MAX_BYTES:
                    continue
                with open(path, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            if not any(n in data for n in needles) or not _REGISTER.search(data):
                continue
            if not (Path(path).parent / "__init__.py").is_file():
                continue  # a loose script (a recording script names its task too): importing it would run it
            mod = module_name(path)
            if mod is None or mod in tried:
                continue
            tried.add(mod)
            try:
                if importlib.util.find_spec(mod.split(".")[0]) is None:
                    why.append(f"{mod} ({path}) isn't importable from this Python")
                    continue
                importlib.import_module(mod)
            except Exception as e:  # noqa: BLE001 - whatever the user's module raises on import
                why.append(f"{mod} ({path}) can't be imported: {type(e).__name__}: {e}")
                continue
            if registered():
                return mod, why
    return None, why
