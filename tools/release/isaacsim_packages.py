"""The Python distributions Isaac Sim gives the extension, for build.py to leave out of its pip_prebundle.

Run it with a standalone Isaac Sim's own Python, on each platform a release is built for. Not Isaac Lab's venv: its
extra packages are ones a plain Isaac Sim doesn't have.

  OMNI_KIT_ACCEPT_EULA=YES <isaac-sim>/python.sh tools/release/isaacsim_packages.py       (Windows: python.bat)

It enables the extension's dependencies, as Kit does before loading the extension (Isaac Sim 6.2 ships h5py in one of
them), and writes tools/release/isaacsim-packages-<platform>.txt: every distribution then on the path, by name.
"""
import importlib.metadata
import platform
import re
import tomllib
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.kit.app  # noqa: E402

here = Path(__file__).resolve().parent
deps = tomllib.loads((here.parents[1] / "exts" / "cognitive3d.isaac" / "config" / "extension.toml").read_text())
kit = omni.kit.app.get_app()
for name in deps["dependencies"]:
    kit.get_extension_manager().set_extension_enabled_immediate(name, True)
names = sorted({re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower()
                for d in importlib.metadata.distributions() if d.metadata["Name"]})
machine = {"amd64": "x86_64"}.get(platform.machine().lower(), platform.machine().lower())
out = here / f"isaacsim-packages-{platform.system().lower()}-{machine}.txt"
out.write_text(f"# Kit {kit.get_kit_version()}, with the extension's dependencies enabled\n" + "\n".join(names) + "\n")
print(f"wrote {out}: {len(names)} distributions")
app.close()
