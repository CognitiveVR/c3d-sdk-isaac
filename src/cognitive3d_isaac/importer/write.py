"""Writing imported episodes as the files they came from.

  * Isaac Lab: one dataset per task, since replay_demos.py takes one env_name. `out` names the file; when the sessions
    span several tasks it becomes `<out stem>.<task>.hdf5` for each. Episodes are demo_0, demo_1, ... in import order.
    The file gets `format_version`, `data/@env_args` and `data/@total`, as Isaac Lab's HDF5DatasetFileHandler writes
    them.
  * Episode Recorder: `out` is a folder, with one file per source recording holding its imported episodes under their
    own keys, and the source's stage snapshot beside it when the source was found here.

Nothing is overwritten: every output path is checked before anything is written.
"""
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from ..hdf5 import open_hdf5
from .copy import copy_episode


class OutputExists(FileExistsError):
    pass


def safe(text):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(text)) or "x"


def lab_targets(out, tasks):
    """{task: path} for Isaac Lab outputs."""
    out = Path(out)
    if out.suffix.lower() not in (".hdf5", ".h5"):
        out = out.with_suffix(".hdf5")
    tasks = list(dict.fromkeys(tasks))
    if len(tasks) <= 1:
        return {t: out for t in tasks}
    return {t: out.with_name(f"{out.stem}.{safe(t)}{out.suffix}") for t in tasks}


def er_targets(out, sources):
    """{file hash: path} for Episode Recorder outputs: the source's own file name, prefixed by its hash when two
    sources share a name."""
    out = Path(out)
    names = {}
    for h, name in sources.items():
        names.setdefault(name, []).append(h)
    return {h: out / (name if len(names[name]) == 1 else f"{h[:12]}_{name}") for h, name in sources.items()}


def refuse_existing(paths):
    taken = [str(p) for p in paths if Path(p).exists()]
    if taken:
        raise OutputExists(f"won't overwrite {taken[0]}" + (f" and {len(taken) - 1} more" if len(taken) > 1 else "")
                           + ": name a new output")


def _plain_attr(v):
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return np.bool_(v)
    if isinstance(v, int):
        return np.int64(v)
    if isinstance(v, float):
        return np.float64(v)
    if v is None:
        return None
    return v


def _attrs(obj, attrs):
    for k, v in (attrs or {}).items():
        v = _plain_attr(v)
        if v is not None:
            obj.attrs[k] = v


def write_lab(path, items):
    """items: [{"how": "copied", "src": open h5py file, "key"} | {"how": "rebuilt", "rebuilt": Rebuilt}] -> the demo
    names written, in order."""
    names, total = [], 0
    with open_hdf5(path, "x") as f:
        data = f.create_group("data")
        env_args, fv = None, None
        for k, it in enumerate(items):
            name = f"demo_{k}"
            if it["how"] == "copied":
                src = it["src"]
                copy_episode(src, "isaaclab", it["key"], data, name)
                env_args = env_args or src["data"].attrs.get("env_args")
                fv = fv if fv is not None else src.attrs.get("format_version")
            else:
                r = it["rebuilt"]
                g = data.create_group(name)
                _attrs(g, r.attrs)
                for p, a in sorted(r.datasets.items()):
                    g.create_dataset(p, data=a, compression="gzip", compression_opts=2)
                env_args = env_args or json.dumps(r.file_facts.get("env_args") or {})
                fv = fv if fv is not None else r.file_facts.get("format_version")
            total += int(data[name].attrs.get("num_samples", 0))
            names.append(name)
        if fv is not None:
            f.attrs["format_version"] = np.int64(fv)
        data.attrs["env_args"] = env_args if isinstance(env_args, str) else env_args.decode() if env_args else "{}"
        data.attrs["total"] = np.int64(total)
    return names


def write_er(path, items, snapshot=None):
    """items as write_lab's (Episode Recorder); snapshot: the source's stage snapshot to put beside the file, if found.
    -> the episode keys written."""
    keys = []
    with open_hdf5(path, "x") as f:
        eps = f.create_group("episodes")
        top, manifest = None, None
        for it in items:
            if it["how"] == "copied":
                src = it["src"]
                copy_episode(src, "episode_recorder", it["key"], eps, it["key"])
                top = top or dict(src.attrs)
                manifest = manifest or ("copy", src)
            else:
                r = it["rebuilt"]
                g = eps.create_group(r.key)
                _attrs(g, r.attrs)
                for p, a in sorted(r.datasets.items()):
                    d = g.create_dataset(p, data=a)
                    _attrs(d, r.dataset_attrs.get(p))
                facts = r.file_facts["facts"]
                top = top or {k: facts.get(k) for k in ("created_at", "schema_version", "session_id", "stage_snapshot",
                                                         "tool_version")}
                manifest = manifest or ("json", r.file_facts["recorder_manifest"])
            keys.append(it["key"])
        _attrs(f, {k: v for k, v in top.items() if k != "num_episodes"})
        f.attrs["num_episodes"] = np.int64(len(keys))
        if manifest[0] == "copy" and "manifest" in manifest[1]:
            manifest[1].copy(manifest[1]["manifest"], f, name="manifest")
        else:
            m = f.create_group("manifest")
            for k, v in (manifest[1] or {}).items():
                m.create_dataset(k, data=json.dumps(v), dtype=h5py.string_dtype())
    if snapshot is not None:
        dst = Path(path).parent / Path(snapshot).name
        if not dst.exists():
            shutil.copy2(snapshot, dst)
        side = Path(snapshot).with_name(Path(snapshot).stem + ".sidecar.json")
        if side.is_file() and not (Path(path).parent / side.name).exists():
            shutil.copy2(side, Path(path).parent / side.name)
    return keys
