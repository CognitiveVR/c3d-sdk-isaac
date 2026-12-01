#!/usr/bin/env python3
"""A release's files for one platform, written to <out>:

    tools/release/build.py linux-x86_64 dist/ [--python-package]      (or windows-x86_64)

  * The extension as NVIDIA's community registry takes it: `<owner>-<repo>-<platform>-v<version>.zip` with
    `exts/cognitive3d.isaac/` at its root. Its pip_prebundle holds the package and the dependencies Isaac Sim lacks, as
    that platform's CPython 3.12 wheels, and its extension.toml gets a [package.target] naming the platform, so the
    registry offers each build only where it runs.
  * With --python-package, also the cognitive3d-isaac wheel and sdist, the same on every platform.

What Isaac Sim already has stays out of pip_prebundle, so its own copies are the ones loaded (tools/build_ext.sh does
the same against a local Isaac Sim). CI has no Isaac Sim, so the list for each platform is committed:
isaacsim-packages-<platform>.txt, written by isaacsim_packages.py. Needs uv, which resolves for the target platform,
so any platform's build runs anywhere.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EXT = "cognitive3d.isaac"
PLATFORMS = {"linux-x86_64": "x86_64-manylinux_2_35",  # Isaac Sim 6.2 needs Ubuntu 22.04's glibc 2.35 or newer
             "windows-x86_64": "x86_64-pc-windows-msvc"}
PYTHON = "3.12"  # Isaac Sim 6.2's
SHIPPED = ["LICENSE", "THIRD_PARTY_NOTICES.md"]  # beside the extension's own files, in the zip


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def isaac_sim_has(platform):
    path = HERE / f"isaacsim-packages-{platform}.txt"
    if not path.is_file():
        sys.exit(f"no {path.relative_to(ROOT)}: run tools/release/isaacsim_packages.py with Isaac Sim's own Python on "
                 f"{platform} and commit what it writes")
    lines = (line.strip() for line in path.read_text().splitlines())
    return {norm(line) for line in lines if line and not line.startswith("#")}


def run(*cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def leave_out(prebundle, has):
    """Removes every distribution Isaac Sim has, by its RECORD, then the folders that leaves empty."""
    for info in sorted(prebundle.glob("*.dist-info")):
        meta = (info / "METADATA").read_text(encoding="utf-8")
        name = re.search(r"^Name: (.+)$", meta, re.M).group(1).strip()
        if norm(name) not in has:
            continue
        for row in csv.reader((info / "RECORD").read_text(encoding="utf-8").splitlines()):
            f = prebundle / row[0]
            if f.is_file():
                f.unlink()
        shutil.rmtree(info, ignore_errors=True)
        print(f"left out {name}: Isaac Sim has it")
    shutil.rmtree(prebundle / "bin", ignore_errors=True)  # console scripts: nothing in Kit runs them
    (prebundle / ".lock").unlink(missing_ok=True)  # uv's, while it installs
    for d in sorted((p for p in prebundle.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()


def zip_tree(src, dst):
    """src's contents into dst, in a fixed order, keeping each file's mode."""
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(src).as_posix())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("platform", choices=sorted(PLATFORMS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--python-package", action="store_true", help="also write the wheel and sdist")
    args = ap.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    repo = os.environ.get("GITHUB_REPOSITORY", "CognitiveVR/c3d-sdk-isaac").replace("/", "-")
    has = isaac_sim_has(args.platform)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run("uv", "build", "--wheel", "--out-dir", tmp / "wheel", ROOT)
        if args.python_package:
            run("uv", "build", "--out-dir", args.out, ROOT)
        [wheel] = (tmp / "wheel").glob("*.whl")

        ext = tmp / "stage" / "exts" / EXT
        shutil.copytree(ROOT / "exts" / EXT, ext, ignore=shutil.ignore_patterns("pip_prebundle", "__pycache__", "*.pyc"))
        for name in SHIPPED:
            if not (ROOT / name).is_file():
                sys.exit(f"no {name}: every release ships it")
            shutil.copy2(ROOT / name, ext / name)
        prebundle = ext / "pip_prebundle"
        run("uv", "pip", "install", "--quiet", "--target", prebundle, "--python-version", PYTHON,
            "--python-platform", PLATFORMS[args.platform], "--only-binary", ":all:", wheel)
        leave_out(prebundle, has)
        toml = ext / "config" / "extension.toml"
        text = toml.read_text()
        if "[package.target]" in text:
            sys.exit(f"{toml.relative_to(tmp)} already has a [package.target]: the build writes it")
        toml.write_text(text.rstrip("\n") + f'\n\n[package.target]\nplatform = ["{args.platform}"]\n'
                        f'python = ["cp{PYTHON.replace(".", "")}"]\n')

        archive = args.out / f"{repo}-{args.platform}-v{version}.zip"
        zip_tree(tmp / "stage", archive)
    print(f"{archive}: {archive.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
