"""Which Isaac Sim and Isaac Lab this Python has, by their release numbers, and where its Isaac Sim is installed.

Isaac Lab's packages carry their own versions (the `isaaclab` package of Isaac Lab 3.0.0 says 28.0.0); the release is
in the VERSION file at the top of the Isaac Lab checkout the package is installed from. A standalone Isaac Sim isn't a
pip install, so its release is in the VERSION file of its install folder, as Isaac Sim itself reads it. Nothing here
imports Isaac.
"""
import importlib.metadata
import importlib.util
import os
import re
import sys
from pathlib import Path


def _dist(*names):
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _isaacsim_spec():
    try:
        return importlib.util.find_spec("isaacsim")
    except (ImportError, ValueError):
        return None


def isaac_root():
    """The folder this Python's Isaac Sim is installed in (its VERSION file, its launcher, its extensions), found as
    Isaac Sim's own isaacsim.core.version finds it: ISAAC_PATH, which Isaac Sim's python.sh sets and the pip isaacsim
    package sets when it starts, else inside Kit the folder above the app's own (a standalone Isaac Sim's isaac-sim.sh
    starts Kit without ISAAC_PATH). None when this Python has no Isaac Sim."""
    if os.environ.get("ISAAC_PATH") and _isaacsim_spec() is not None:
        return Path(os.environ["ISAAC_PATH"])
    settings, tokens = sys.modules.get("carb.settings"), sys.modules.get("carb.tokens")
    if settings is None:
        return None
    try:
        folder = settings.get_settings().get_as_string("/app/folder")
        if not folder and tokens is not None:
            folder = tokens.get_tokens_interface().resolve("${app}")
    except Exception:  # noqa: BLE001 - not a Kit that can say
        return None
    return Path(os.path.normpath(os.path.join(folder, os.pardir))) if folder else None


def isaac_sim():
    """Isaac Sim's release: the isaacsim package's version as pip has it, else, for a standalone install pip doesn't
    know, the release its VERSION file names (6.2.0 of 6.2.0-rc.14+release...)."""
    found = _dist("isaacsim", "isaacsim-kernel")
    if found:
        return found
    root = isaac_root()
    try:
        text = (root / "VERSION").read_text().strip() if root is not None else ""
    except OSError:
        return None
    m = re.match(r"\d+(?:\.\d+)+", text)
    return m.group(0) if m else None


def kit_python():
    """What starts a child Isaac Sim with no window: the launcher in Isaac Sim's install folder (python.sh, python.bat
    on Windows) when it has one, as a standalone install does, since it sets up what the isaacsim package needs and Kit
    started by isaac-sim.sh hasn't; else this Python (a pip install's isaacsim package sets itself up)."""
    root = isaac_root()
    launcher = root / ("python.bat" if os.name == "nt" else "python.sh") if root is not None else None
    return str(launcher) if launcher is not None and launcher.is_file() else sys.executable


def video_encoder():
    """Isaac Sim's video encoder extension as `omni.videoencoding-<version>`, or None: from Kit's extension manager when
    this is Kit, else among the extensions of the Isaac Sim this Python runs: in its install folder (a standalone
    install keeps its isaacsim package in python_packages, away from its extensions), and beside the isaacsim package
    (a pip install keeps them inside it)."""
    app = sys.modules.get("omni.kit.app")
    if app is not None:
        try:
            found = [e["id"] for e in app.get_app().get_extension_manager().get_extensions()
                     if e.get("name") == "omni.videoencoding"]
            if found:
                return sorted(found)[-1]
        except Exception:  # noqa: BLE001 - not a Kit that can say: look on disk instead
            pass
    spec = _isaacsim_spec()
    roots = [Path(p) for p in (spec.submodule_search_locations or [])] if spec else []
    if isaac_root() is not None:
        roots.append(isaac_root())
    found = sorted(f.name for r in roots for d in ("extscache", "exts", "extsDeps")
                   for f in (r / d).glob("omni.videoencoding-*"))
    return found[-1] if found else None


def isaac_lab():
    """-> (the Isaac Lab release, or None when it can't be told; the isaaclab package's own version, or None)."""
    package = _dist("isaaclab")
    try:
        spec = importlib.util.find_spec("isaaclab")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin:
        return None, package
    for parent in list(Path(spec.origin).resolve().parents)[:6]:
        version = parent / "VERSION"
        if version.is_file() and (parent / "source").is_dir():
            return version.read_text().strip() or None, package
    return None, package
