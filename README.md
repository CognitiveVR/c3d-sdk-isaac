# Cognitive3D for Isaac Sim

Uploads the recordings an Isaac Sim or Isaac Lab setup already writes to [Cognitive3D](https://cognitive3d.com), one robot session per episode, and imports sessions picked in Cognitive3D back as Isaac files. It never records, streams or starts a run.

- **Uploads:** Isaac Sim Episode Recorder files (HDF5 + stage snapshot) and Isaac Lab recorder datasets (HDF5).
- **Front ends:** the `cognitive3d.isaac` extension (a panel in Isaac Sim and Isaac Lab windows) and the `c3d-isaac` command, over one package.
- **Requires** Isaac Sim 6.2 (Isaac Lab 3.0.0 for Isaac Lab datasets) on Linux x86_64 or Windows x86_64. The package runs in Isaac Sim's Python.

## Install

- **The extension:** from NVIDIA's community registry in Isaac Sim's **Window > Extensions**, after adding the registry once. [The extension's overview](exts/cognitive3d.isaac/docs/Overview.md) has the steps, the panel and its settings.
- **The command:** `pip install` the `cognitive3d-isaac` wheel from a [release](https://github.com/CognitiveVR/c3d-sdk-isaac/releases) into Isaac Lab's Python, then `c3d-isaac login` and `c3d-isaac doctor`.

Help: [Discord](https://discord.gg/x38sNUdDRH) or support@cognitive3d.com. Licensed under the Cognitive3D SDK Software License ([LICENSE](LICENSE)); third-party components are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Develop

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) (the Isaac and extension scripts install their side folders with
it), git-lfs, and for the local suites Isaac Lab 3.0.0 with Isaac Sim 6.2 in its `.venv`. The scripts look for Isaac
Lab in `~/IsaacLab-3.0.0`; set `ISAACLAB` to its folder when it's elsewhere. The 3 `formatter` tests check the
pose encoding against Cognitive3D's own decoder, which isn't public (`tests/conftest.py`); without it they skip, and
CI leaves them out.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
tools/test_all.sh                                  # all three suites at once, about 2-3 min
.venv/bin/python -m pytest -m "not isaac" -n auto  # what CI runs, on every core (about 40 s)
tools/test_isaac.sh                                # tests marked isaac, in Isaac Lab 3.0.0's Python (Isaac Sim 6.2)
tools/test_ext.sh                                  # the panel, in headless Isaac Sim
```

Tests marked `isaac` need Isaac Sim or Isaac Lab and run locally only. Each script's header says how to run a single
test. The first `tools/test_ext.sh` after a clean `~/.cache/c3d-isaac-tests` takes about four minutes longer while Kit
builds its shader cache.

## Layout

| Path | What |
|---|---|
| `src/cognitive3d_isaac/` | the package; `cli.py` is the `c3d-isaac` command |
| `tests/fixtures/` | real recorder files and their answer keys (see its README) |
| `tools/fixtures/` | the scripts that recorded them (need Isaac Sim / Isaac Lab) |

Fixtures are in Git LFS (`*.hdf5`, `*.usd`, `*.npz`): run `git lfs install` before cloning.
