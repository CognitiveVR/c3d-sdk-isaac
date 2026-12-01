import subprocess
import sys

import pytest

from cognitive3d_isaac import __version__, cli


def test_help_names_the_command(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    assert "usage: c3d-isaac" in capsys.readouterr().out


def test_version(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert capsys.readouterr().out.strip() == f"c3d-isaac {__version__}"


def test_module_runs():
    r = subprocess.run([sys.executable, "-m", "cognitive3d_isaac.cli", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "c3d-isaac" in r.stdout
