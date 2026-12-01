"""Open a finished recorder file, whichever recorder wrote it.

    with open_recording(path) as rec:
        for episode in rec.episodes():
            ...

Raises StillWriting while a recorder has the file open, NotRecorderFile for any other HDF5 file (skipped, not failed),
and Refused with the reason when a recorder's file can't be uploaded.
"""
import errno
import os
from pathlib import Path

from ..hdf5 import open_hdf5
from ..recording import NotRecorderFile, Recording, Refused, StillWriting

__all__ = ["open_recording", "identify", "still_writing", "Refused", "NotRecorderFile", "StillWriting"]


def _writing_here(path):
    """Whether this process has the file open for writing. HDF5's lock keeps other processes out, not this one: inside
    Isaac Sim, Episode Recorder writes its file in the panel's own process, from Open Session to Close Session, and a
    read there opens it all the same. A read-only open of it here shares the writer's, so it's asked before
    opening."""
    import h5py

    try:
        ids = h5py.h5f.get_obj_ids(types=h5py.h5f.OBJ_FILE)
    except Exception:  # noqa: BLE001 - nothing open
        return False
    for fid in ids:
        try:
            if fid.get_intent() & h5py.h5f.ACC_RDWR and os.path.samefile(os.fsdecode(fid.name), path):
                return True
        except (OSError, ValueError, TypeError):
            continue
    return False


def _open(path):
    if _writing_here(path):
        raise StillWriting(f"{path.name}: the recorder still has it open")
    try:
        return open_hdf5(path, "r")
    except BlockingIOError as e:
        raise StillWriting(f"{path.name}: the recorder still has it open") from e
    except OSError as e:
        if getattr(e, "errno", None) in (errno.EAGAIN, errno.EWOULDBLOCK) or "lock" in str(e).lower():
            raise StillWriting(f"{path.name}: the recorder still has it open") from e
        raise NotRecorderFile(f"not an HDF5 file ({e})") from e


def open_recording(path, *, task_packages=(), lab=None) -> Recording:
    """task_packages: modules to import so Isaac Lab tasks from the user's own packages are registered.
    lab: how Isaac Lab tasks and joints are looked up (default: the Isaac Lab in this Python; tests pass a stand-in)."""
    path = Path(path)
    h5 = _open(path)
    try:
        if "episodes" in h5 and "schema_version" in h5.attrs:
            from .episode_recorder import read
            return read(path, h5)
        if "data" in h5 and "env_args" in h5["data"].attrs:
            from .isaac_lab import read
            return read(path, h5, task_packages=task_packages, lab=lab)
        raise NotRecorderFile("not a file from Isaac Sim's Episode Recorder or Isaac Lab's recorder")
    except BaseException:
        h5.close()
        raise


def _attr(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def identify(path):
    """(recorder, scene name, stage snapshot path, episode keys) from the file's header alone, without reading its
    episodes: the scene the panel lists it under, named as the models name it (models/build.py), and the episodes it
    lists under the file before they're sent. The scene name is "" when the file names none (an Episode
    Recorder file without a snapshot, an Isaac Lab file without env_name); the snapshot is None but for Episode
    Recorder. Raises StillWriting and NotRecorderFile as open_recording does."""
    import json

    path = Path(path)
    h5 = _open(path)
    try:
        if "episodes" in h5 and "schema_version" in h5.attrs:
            from .episode_recorder import episode_keys

            keys = episode_keys(h5)[0]
            name = _attr(h5.attrs.get("stage_snapshot", "") or "")
            if not name:
                return "episode_recorder", "", None, keys
            snapshot = path.parent / name
            return "episode_recorder", snapshot.parent.name or snapshot.stem, str(snapshot), keys
        if "data" in h5 and "env_args" in h5["data"].attrs:
            from .isaac_lab import demo_keys

            try:
                task = json.loads(_attr(h5["data"].attrs["env_args"])).get("env_name") or ""
            except (ValueError, AttributeError):
                task = ""
            return "isaaclab", str(task), None, demo_keys(h5["data"])[0]
        raise NotRecorderFile("not a file from Isaac Sim's Episode Recorder or Isaac Lab's recorder")
    finally:
        h5.close()


def still_writing(path):
    """Why a recorder still has the file open, or None. Only opens it read-only, and closes it at once."""
    try:
        _open(Path(path)).close()
    except StillWriting as e:
        return str(e)
    except (NotRecorderFile, OSError):
        return None
    return None
