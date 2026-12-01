#!/usr/bin/env python3
"""Checks a built extension zip on the platform it's for, without Isaac Sim:

    tools/release/smoke_test.py dist/CognitiveVR-c3d-sdk-isaac-linux-x86_64-v0.1.0.zip

The zip holds exactly exts/cognitive3d.isaac/, its extension.toml names the version and this platform, and with only
pip_prebundle added to this Python's path (numpy, h5py and watchdog stand in for Isaac Sim's) the package and every
dependency import.
"""
import os
import platform
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

CHECK = """
import capnp, keyring, watchdog, zstandard, cognitive3d_isaac.cli, cognitive3d_isaac.uploader, cognitive3d_isaac.video
from cognitive3d_isaac import __version__
assert __version__ == {version!r}, __version__
print("imports:", __version__)
"""


def main(path):
    path = Path(path)
    m = re.fullmatch(r".+-(linux-x86_64|windows-x86_64)-v(\d+\.\d+\.\d+)\.zip", path.name)
    assert m, f"{path.name} isn't named <owner>-<repo>-<platform>-v<version>.zip"
    target, version = m.groups()
    here = f"{platform.system().lower()}-{ {'amd64': 'x86_64'}.get(platform.machine().lower(), platform.machine().lower())}"
    assert here == target, f"{path.name} is for {target}; this is {here}"
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
        roots = {n.split("/")[:2] == ["exts", "cognitive3d.isaac"] for n in z.namelist()}
        assert roots == {True}, "the zip holds more than exts/cognitive3d.isaac/"
        z.extractall(tmp)
        ext = Path(tmp) / "exts" / "cognitive3d.isaac"
        if os.name != "nt":  # extractall drops the mode: put back what the zip recorded
            for info in z.infolist():
                mode = info.external_attr >> 16
                if mode:
                    os.chmod(Path(tmp) / info.filename, mode & 0o7777)
        toml = tomllib.loads((ext / "config" / "extension.toml").read_text())
        assert toml["package"]["version"] == version, toml["package"]["version"]
        assert toml["package"]["target"]["platform"] == [target], toml["package"]["target"]
        for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            assert (ext / name).is_file(), f"no {name} in the zip"
        env = {**os.environ, "PYTHONPATH": str(ext / "pip_prebundle")}
        subprocess.run([sys.executable, "-c", CHECK.format(version=version)], check=True, env=env)


if __name__ == "__main__":
    main(*sys.argv[1:])
