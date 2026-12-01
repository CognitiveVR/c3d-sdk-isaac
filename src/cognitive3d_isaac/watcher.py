"""Watch folders and upload what is finished in them: `c3d-isaac watch`.

Each folder has a filename pattern (default `**/*.hdf5`) and a mode. In `auto` a finished file goes up by itself; in
`manual` it waits for Upload (`c3d-isaac upload --folder`, or the panel). Files that were already in a folder when it
was added wait for one confirmation, in either mode.

Files are found by filesystem notices (watchdog), plus a full scan every 30 s that catches network filesystems and
missed notices. Hidden files and folders are skipped, and symlinks aren't followed. A file counts as finished once
its size and mtime hold still and no recorder holds its HDF5 lock; until then it is listed as still writing and looked
at again soon, and the watcher never waits on it. One upload at a time, oldest first, through the Uploader; a "try
later" file comes back after the record's waits (1, 5, 15, then 30 min). Files are only ever read.
"""
import os
import re
import threading
import time
from pathlib import Path

DEFAULT_PATTERN = "**/*.hdf5"
SCAN_S = 30
QUIET_S = 5
WAITING = "was already here when the folder was added; waiting for confirmation (c3d-isaac upload --folder)"
MANUAL = "waiting for Upload (c3d-isaac upload --folder)"


def pattern_regex(pattern):
    """A glob over paths relative to the folder: `**/` any folders (or none), `*` and `?` within one name."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


def files_in(folder, pattern=DEFAULT_PATTERN):
    """Regular files under `folder` matching `pattern`, skipping hidden names and never following symlinks."""
    folder = Path(folder)
    rx = pattern_regex(pattern)
    for root, dirs, names in os.walk(folder, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not os.path.islink(os.path.join(root, d)))
        for name in sorted(names):
            if name.startswith("."):
                continue
            path = Path(root) / name
            if path.is_symlink() or not path.is_file():
                continue
            if rx.match(path.relative_to(folder).as_posix()):
                yield path


def read_unread(record, tried):
    """Every listed file whose scene isn't known yet (uploaded by an earlier version, or not in a watched folder): its
    name from the scene it went into, else its header read once per process (tried: the hashes already looked at). A
    file that isn't a recorder's and was never sent is skipped. -> how many got a scene."""
    from .readers import NotRecorderFile, StillWriting, identify

    n = record.fill_scene_names()
    for h, path in record.unread():
        if h in tried:
            continue
        tried.add(h)
        try:
            recorder, scene, snapshot, keys = identify(path)
        except NotRecorderFile as e:
            row = record.file(h) or {}
            if row.get("status") in (None, "new"):
                record.put_file(h, status="skipped", reason=str(e), scene_name="")
            else:
                record.put_file(h, scene_name="")
            continue
        except (StillWriting, OSError):
            continue  # gone, or still being written: the watcher reads it when it's back and finished
        record.put_file(h, recorder=recorder, scene_name=scene, snapshot=snapshot, episode_keys=keys)
        n += 1
    return n


class Watcher:
    def __init__(self, record, uploader, *, scan_s=SCAN_S, quiet_s=QUIET_S, wall=time.time, clock=time.monotonic,
                 log=print):
        self.record, self.uploader = record, uploader
        self.scan_s, self.quiet_s, self.wall, self.clock, self.log = scan_s, quiet_s, wall, clock, log
        self.unsettled = {}  # path -> (size, mtime) when last scanned, for files not finished yet
        self.poke = threading.Event()  # set by a filesystem notice
        self.next_scan = 0.0

    # -- folders

    def add(self, folder, mode="auto", pattern=DEFAULT_PATTERN):
        """Saves the folder. -> the finished files already in it that aren't uploaded: they wait for confirmation."""
        folder = Path(folder).absolute()
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder}: no such folder")
        self.record.put_folder(folder, pattern, mode)
        waiting = []
        for path in files_in(folder, pattern):
            if not self._finished(path, str(folder)):
                continue
            h = self.record.see(path, str(folder))
            if not self._identify(h, path):
                continue
            row = self.record.file(h)
            if row is None or (row["status"] == "new" and not row["hold"]):
                self.record.hold(h, WAITING)
            row = self.record.file(h)
            if row["status"] == "new" and row["hold"] == "confirm":  # not one taken off the list
                waiting.append(path)
        return waiting

    def confirm(self, paths):
        for path in paths:
            self.record.queue(self.record.see(path))

    # -- finding files

    def _identify(self, file_hash, path):
        """Reads a finished file's header once, for the scene the panel lists it under. -> False for a file
        that isn't a recorder's: it's skipped, and the panel doesn't list it."""
        from .readers import NotRecorderFile, StillWriting, identify

        row = self.record.file(file_hash)
        if row is not None and (row["status"] == "skipped" or row.get("scene_name") is not None and (
                row.get("episode_keys") is not None or row["status"] == "uploaded")):
            return row["status"] != "skipped"
        try:
            recorder, scene, snapshot, keys = identify(path)
        except NotRecorderFile as e:
            self.record.put_file(file_hash, path=str(path), status="skipped", reason=str(e), scene_name="")
            return False
        except (StillWriting, OSError):
            return True  # looked at again at the next scan
        self.record.put_file(file_hash, path=str(path), recorder=recorder, scene_name=scene, snapshot=snapshot,
                             episode_keys=keys)
        return True

    def _finished(self, path, folder):
        """Whether the file is finished; if not, it's listed as still writing and looked at again soon."""
        from .readers import still_writing

        st = path.stat()
        key = (st.st_size, st.st_mtime_ns)
        if self.wall() - st.st_mtime_ns / 1e9 < self.quiet_s and self.unsettled.get(path) != key:
            self.unsettled[path] = key
            self.record.pending(path, folder, "still writing")
            return False
        held = still_writing(path)
        if held:
            self.unsettled[path] = key
            self.record.pending(path, folder, f"still writing: {held.split(': ', 1)[-1]}")
            return False
        self.unsettled.pop(path, None)
        return True

    def scan(self):
        """Every folder once. -> the files newly queued."""
        queued = []
        for f in self.record.folders():
            if not Path(f["path"]).is_dir():
                continue
            for path in files_in(f["path"], f["pattern"]):
                try:
                    row = self.record.path_row(path)
                    st = path.stat()
                    if row and row["hash"] and (row["size"], row["mtime_ns"]) == (st.st_size, st.st_mtime_ns):
                        h = row["hash"]  # seen before, unchanged: no lock check, no hashing
                    elif self._finished(path, f["path"]):
                        h = self.record.see(path, f["path"])
                    else:
                        continue
                    if not self._identify(h, path):
                        continue
                    file = self.record.file(h)
                    if file and (file["status"] != "new" or file["hold"]):
                        continue
                    if f["mode"] == "auto":
                        self.record.queue(h)
                        queued.append(path)
                        self.log(f"{path}: found, queued")
                    elif not file or file["reason"] != MANUAL:
                        self.record.put_file(h, status="new", reason=MANUAL)
                        self.log(f"{path}: found, waiting for Upload")
                except FileNotFoundError:
                    continue  # gone between the listing and the look
        self.next_scan = self.clock() + (self.quiet_s if self.unsettled else self.scan_s)
        return queued

    # -- uploading

    def next_upload(self):
        """-> (hash, path) of the oldest queued file whose wait is over, or None. A file whose sessions were all sent
        has only the readback left, which needs no file: its path is None when it's gone from where it was."""
        for h in self.record.due(self.wall()):
            paths = [p for p in self.record.paths_of(h) if Path(p).is_file()]
            if paths:
                return h, Path(paths[0])
            row = self.record.file(h) or {}
            if row.get("stage") == "sent" and row.get("scene"):
                return h, None
            self.record.put_file(h, status="new", reason="no longer found where it was")
        return None

    def step(self):
        """Scans when it's time (or a notice came), then uploads one file if one is due. -> its Result, or None."""
        if self.poke.is_set() or self.clock() >= self.next_scan:
            self.poke.clear()
            self.scan()
        job = self.next_upload()
        if job is None:
            return None
        h, path = job
        if path is None:
            res = self.uploader.read_back(h)
        else:
            row = self.record.path_row(path) or {}
            res = self.uploader.upload(path, folder=row.get("folder"), picked=True)
        path = res.path
        self.log(f"{path}: {res.status}" + (f": {res.reason}" if res.reason else "")
                 + (f" ({len(res.sessions)} sessions)" if res.sessions else ""))
        for n in res.notes:
            self.log(f"  note: {n}")
        return res

    def _wait_s(self):
        waits = [self.next_scan - self.clock()]
        nxt = self.record.db.execute("select min(next_try) from files where status = 'queued'").fetchone()[0]
        if nxt is not None:
            waits.append(nxt - self.wall())
        return max(0.0, min(waits))

    def _observe(self):
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer
        except ImportError:
            self.log("filesystem notices unavailable (no watchdog): scanning every "
                     f"{self.scan_s:.0f} s only")
            return None
        poke = self.poke

        class Poke(FileSystemEventHandler):
            def on_any_event(self, event):
                if not event.is_directory:
                    poke.set()

        observer = Observer()
        for f in self.record.folders():
            if Path(f["path"]).is_dir():
                try:
                    observer.schedule(Poke(), f["path"], recursive=True)
                except OSError as e:  # e.g. the inotify watch limit
                    self.log(f"{f['path']}: no filesystem notices ({e}); scanning every {self.scan_s:.0f} s")
        observer.daemon = True
        observer.start()
        return observer

    def run(self, stop=None, once=False, notices=True, settle_s=120):
        """Watches until `stop` is set (or Ctrl-C). once: upload what's there and finished, then return."""
        stop = stop or threading.Event()
        back = self.record.resume()
        if back:
            self.log(f"{back} upload(s) interrupted before: back in the queue")
        observer = self._observe() if notices and not once else None
        started = self.clock()
        try:
            while not stop.is_set():
                if self.step() is not None:
                    continue
                if once and (not self.unsettled or self.clock() - started > settle_s):
                    if self.next_upload() is None:
                        break
                self.poke.wait(self._wait_s() if not once else min(self._wait_s(), self.quiet_s))
        finally:
            if observer is not None:
                observer.stop()
                observer.join(timeout=5)
