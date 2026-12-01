"""What both readers return: a recording, its episodes, and the objects that move in them.

Poses stay in Isaac's frame (Z up, metres) with xyzw quaternions; the switch to Session Replay's axes happens when
sending. Arrays are float64.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np


class Refused(Exception):
    """The file can't be uploaded; the message is the reason its status shows."""


class NotRecorderFile(Refused):
    """Not a file either recorder wrote: skipped, not failed."""


class NoEpisodes(Refused):
    """A recorder's file with no episode in it, so nothing to upload: listed as Not uploaded, not failed."""


class StillWriting(Exception):
    """The recorder still has the file open (HDF5's file lock refuses a second process)."""


@dataclass
class JointInfo:
    name: str
    kind: str  # "revolute" (rad) or "prismatic" (m)
    lower: float = -np.inf
    upper: float = np.inf


@dataclass
class Object:
    id: str  # unique in the file: a prim path (Episode Recorder) or a scene entity name (Isaac Lab)
    name: str  # display name, unique in the file
    kind: str  # "robot", "rigid" or "xform"
    root: np.ndarray  # (N, 7): x, y, z, qx, qy, qz, qw of the root body
    joints: list[JointInfo] = field(default_factory=list)
    q: np.ndarray | None = None  # (N, J) joint values, in `joints` order
    source: dict = field(default_factory=dict)  # where its model comes from

    @property
    def valid(self):
        """(N,) True where every value of the sample is finite."""
        ok = np.isfinite(self.root).all(axis=1)
        if self.q is not None and self.q.size:
            ok &= np.isfinite(self.q).all(axis=1)
        return ok


@dataclass
class EpisodeCamera:
    """One camera's frames in an episode: frame k is `obs[k]`, the image the policy saw before step k."""
    name: str  # the camera sensor's name in the task: its id in C3D
    width: int
    height: int
    hfov: float  # full angles in degrees; 0 when not known
    vfov: float
    t_us: np.ndarray  # (N,) int64 µs from the episode's first sample: frame 0 is one step before it
    pose: np.ndarray  # (N, 7): the camera's ROS optical frame, x, y, z, qx, qy, qz, qw, Isaac's frame
    read: Callable[[int, int], np.ndarray]  # frames a..b-1 as (b - a, H, W, 3) uint8 RGB, read from the file then

    @property
    def n(self):
        return len(self.t_us)


@dataclass
class Episode:
    index: int
    key: str  # the file's own name for it: "episode_00003", "demo_3"
    start_us: int | None  # epoch µs when the file says (Episode Recorder); None when it doesn't (Isaac Lab)
    t_us: np.ndarray  # (N,) int64 µs from the episode's first sample
    outcome: str  # "succeeded", "aborted" or "outcome_unknown": the ROS 2 SDK's words for a goal's end
    objects: list[Object]
    properties: dict = field(default_factory=dict)
    replay: dict = field(default_factory=dict)  # raw inputs for the replay recipe
    cameras: list = field(default_factory=list)  # [EpisodeCamera], Isaac Lab files with camera images

    @property
    def nonfinite(self):
        return any(not o.valid.all() for o in self.objects)


@dataclass
class Recording:
    path: Path
    recorder: str  # "episode_recorder" or "isaaclab"
    title: str
    facts: dict  # versions, task, step time, physics backend, created_at, ...
    models: dict  # what models are built from
    notes: list[str]  # what was left out, and why
    keys: list[str]  # episodes that will be read, in order
    _read: Callable[[str], Episode]
    _close: Callable[[], None] = lambda: None
    _cameras: Callable[[list], list] = lambda keys: []

    def camera_sources(self, keys):
        """What encoding these episodes' cameras needs (video.jobs_for): [] for a recorder with no camera images."""
        return self._cameras(list(keys))

    @property
    def episode_count(self):
        return len(self.keys)

    def episode(self, key):
        return self._read(key)

    def episodes(self, skip=()) -> Iterator[Episode]:
        """One episode at a time, so a large file never sits in memory whole; those keyed in `skip` aren't read."""
        for k in self.keys:
            if k not in skip:
                yield self._read(k)

    def close(self):
        self._close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
