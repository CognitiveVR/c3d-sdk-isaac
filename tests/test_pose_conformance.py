"""The encoder against the pose spec's conformance vectors, with the reference decoder (spec §7, "an encoder passes"):
blocks, times, requested steps, events with their re-statements, keyframe flags, values within half a step, and the
generated recipes cut into exactly the expected blocks. Compressed bytes are never compared."""
import numpy as np
import pytest

from cognitive3d_isaac.pose.blocks import ObjectTrack, encode_object
from conftest import FORMATTER

pytestmark = pytest.mark.formatter


def encode_vector(inp):
    """The formatter's encoder interface: a vector's input.json -> blobs in order."""
    groups = {(int(k.split(",")[0]), k.split(",")[1]): np.asarray(v, dtype=np.float32) for k, v in inp["groups"].items()}
    track = ObjectTrack(object_id=inp.get("name", "obj"), joint_count=inp["joint_count"],
                        t_us=np.asarray(inp["t_us"], dtype=np.int64), groups=groups,
                        events=[tuple(e) for e in inp["events"]], reset_at=tuple(inp["reset_at"]),
                        steps=dict(inp["steps"]), interval_us=inp["interval_us"])
    return [b.blob for b in encode_object(track)]


def test_every_vector_and_recipe_passes(formatter):
    from c3d_stream_formatter.pose.vectors import verify_encoder
    problems = verify_encoder(str(FORMATTER / "vectors" / "pose"), encode_vector)
    assert problems == []
