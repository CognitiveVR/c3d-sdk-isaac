"""The original episode, when its file can be found here: by content hash, first among the paths the local record has
seen it at (hashed again if the file changed), then under folders the user names (hashed once each, through the
record's cache). Copying takes the episode's group unchanged with h5py: its datasets, as stored, and attributes."""
from pathlib import Path

PATTERN = "*.hdf5"


def locate(record, file_hash, folders=(), log=lambda m: None):
    """The path of a file with this content, or None."""
    if record is not None:
        for p in record.paths_of(file_hash):
            p = Path(p)
            try:
                if p.is_file() and record.see(p) == file_hash:
                    return p
            except OSError:
                continue
    for folder in folders:
        for p in sorted(Path(folder).expanduser().rglob(PATTERN)):
            try:
                if record is not None:
                    h = record.see(p)
                else:
                    from ..state import file_sha256
                    h = file_sha256(p)
            except OSError:
                continue
            if h == file_hash:
                log(f"found {p.name} in {folder}")
                return p
    return None


def episode_group(recorder, key):
    return f"data/{key}" if recorder == "isaaclab" else f"episodes/{key}"


def copy_episode(src_h5, recorder, key, dst_parent, name):
    """Copies the episode `key` of an open source file into `dst_parent` (an open h5py group) as `name`."""
    path = episode_group(recorder, key)
    if path not in src_h5:
        raise KeyError(f"{key} isn't in {Path(src_h5.filename).name}")
    src_h5.copy(src_h5[path], dst_parent, name=name)
