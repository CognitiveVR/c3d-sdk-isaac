"""Every HDF5 file the plugin opens has HDF5's metadata cache capped (CI). test_isaac_lab_local.py measures
what the cap saves on a 1,000-demo file."""
import re
from pathlib import Path

import h5py

import cognitive3d_isaac
from cognitive3d_isaac.hdf5 import MDC_MAX, open_hdf5
from cognitive3d_isaac.readers import _open
from conftest import er_folder

FIX = Path(__file__).parent / "fixtures"
SRC = Path(cognitive3d_isaac.__file__).parent


def cap(f):
    return f.id.get_mdc_config().max_size


def test_files_are_opened_with_the_metadata_cache_capped(tmp_path):
    er = next(er_folder("gen3").glob("*.hdf5"))
    with _open(er) as f:  # both readers open through it
        assert cap(f) == MDC_MAX == 4 * 2 ** 20
    with open_hdf5(tmp_path / "new.hdf5", "x") as f:  # as the importer writes
        f.create_group("data")
        assert cap(f) == MDC_MAX
    with h5py.File(er, "r") as f:
        assert cap(f) > MDC_MAX  # HDF5's own default, which the plugin never uses


def test_nothing_else_in_the_plugin_opens_hdf5_files_itself():
    calls = [f"{p.relative_to(SRC)}:{n}" for p in SRC.rglob("*.py") if p.name != "hdf5.py"
             for n, line in enumerate(p.read_text().splitlines(), 1) if re.search(r"\bh5py\.File\(", line)]
    assert calls == []
