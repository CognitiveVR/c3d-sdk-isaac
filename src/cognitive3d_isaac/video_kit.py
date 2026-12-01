"""The part of camera encoding that needs Isaac Sim: NVIDIA's video encoder (omni.videoencoding) turning each chunk's
frames into an MP4 of its own. video.py says how chunks are cut, and why it happens here.

    python -m cognitive3d_isaac.video_kit JOBS.json

starts Isaac Sim once with no window, encodes every job, and writes JOBS.result.json, plus a result.json in each job's
folder when it succeeds, which is how a later run knows it's done. A job is one camera in one episode: {"hdf5",
"dataset", "channel_first", "width", "height", "fps", "frames", "bitrate", "out", ...}.

The encoder holds one encoding at a time per process: a second start ends the first with no frames, and finishing one
twice brings Isaac Sim down. So encodings here run one after another, and each one started is finished exactly once.

The encoder has a smallest frame it takes, which depends on the GPU (146 x 50 on an RTX 3060), and refuses a smaller
one at its first frame. A camera that small has its frames scaled up by the smallest whole number the encoder takes,
found by trying 1, 2, 3 and so on: each pixel becomes a block of that many, so nothing is made up and the field of view
stays the same. The job's result says the scale.
"""
import json
import sys
import time
import traceback
from pathlib import Path

# the encoder, and h5py: Isaac Sim ships it in the Episode Recorder's extension
EXTENSIONS = ("omni.videoencoding", "isaacsim.replicator.episode_recorder")
READ_FRAMES = 64  # frames read from the file at a time, so memory holds a slice, not the episode
MAX_SCALE = 8  # the most a small camera's frames are scaled up for the encoder before the camera is left out


class Refused(RuntimeError):
    """The encoder wouldn't take the encoding's first frame: its size."""


def enable():
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    for name in EXTENSIONS:
        manager.set_extension_enabled_immediate(name, True)


def encode_range(encoder, ds, job, a, b, path, scale=1):
    """Frames a..b-1 of the dataset into the MP4 at path, as one encoding, each pixel a scale x scale block. -> the
    file's size in bytes. Raises Refused when the encoder raises at the first frame, as it does for a size it won't
    take."""
    import numpy as np

    from .readers.isaac_lab import frames

    w, h = int(job["width"]), int(job["height"])
    if not encoder.start_encoding(str(path), float(job["fps"]), b - a, True):
        raise RuntimeError(f"the encoder wouldn't start a video at {path}")
    try:
        rgba = np.full((h * scale, w * scale, 4), 255, dtype=np.uint8)
        for s in range(a, b, READ_FRAMES):
            for k, frame in enumerate(frames(ds, s, min(s + READ_FRAMES, b), job["channel_first"])):
                frame = frame[:h, :w]
                rgba[..., :3] = frame.repeat(scale, axis=0).repeat(scale, axis=1) if scale > 1 else frame
                try:
                    ok = encoder.encode_next_frame_from_buffer(rgba.tobytes(), w * scale, h * scale)
                except RuntimeError as e:  # the encoder starts its session at the first frame
                    if s + k == a:
                        raise Refused(str(e)) from e
                    raise
                if not ok:
                    raise RuntimeError(f"the encoder refused frame {s + k}")
    finally:
        encoder.finalize_encoding()
    return path.stat().st_size


def encode_scaled(encoder, ds, job, a, b, path, scale):
    """encode_range at `scale`, or, before the camera's scale is known (None), at the smallest from 1 the encoder takes.
    -> (the file's size, the scale)."""
    if scale is not None:
        return encode_range(encoder, ds, job, a, b, path, scale), scale
    first = None
    for k in range(1, MAX_SCALE + 1):
        try:
            return encode_range(encoder, ds, job, a, b, path, k), k
        except Refused as e:
            first = first or e
    raise RuntimeError(f"the encoder won't take its {job['width']} x {job['height']} images, even scaled up "
                       f"{MAX_SCALE} times ({first})")


def run_job(encoder, job):
    """One camera in one episode: each chunk planned by video.plan, a chunk too large encoded again as two halves, a
    single frame too large left out."""
    import carb

    from . import video
    from .hdf5 import open_hdf5

    t0 = time.time()
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    try:
        carb.settings.get_settings().set("/exts/omni.videoencoding/bitrate", int(job["bitrate"]))
        kept, dropped, scale = [], [], None
        with open_hdf5(job["hdf5"], "r") as f:
            ds = f[job["dataset"]]
            todo = video.plan(int(job["frames"]), job["fps"])
            while todo:
                a, b = todo.pop(0)
                path = out / f"chunk_{a:06d}_{b:06d}.mp4"
                size, scale = encode_scaled(encoder, ds, job, a, b, path, scale)
                if size > video.DATA_CAP and b - a > 1:
                    path.unlink()
                    m = (a + b) // 2
                    todo[:0] = [(a, m), (m, b)]
                elif b - a == 1 and size > video.FRAME_CAP:
                    path.unlink()
                    dropped.append(a)
                else:
                    kept.append([a, b, path.name])
        res = {"out": str(out), "frames": int(job["frames"]), "chunks": kept, "dropped": dropped,
               "scale": scale or 1, "error": None}
        (out / "result.json").write_text(json.dumps(res))
    except Exception as e:  # noqa: BLE001 - reported per job; the upload sends that camera's session without it
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    res["seconds"] = round(time.time() - t0, 2)
    return res


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    jobs_path = Path(argv[0])
    jobs = json.loads(jobs_path.read_text())
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        enable()
        from video_encoding import get_video_encoding_interface  # put on the path by omni.videoencoding

        encoder = get_video_encoding_interface()
        results = []
        for job in jobs:
            results.append(run_job(encoder, job) if encoder is not None else
                           {"error": "Isaac Sim's video encoder (omni.videoencoding) isn't available"})
            with open(jobs_path.with_suffix(".progress"), "a") as f:
                f.write("1\n")
        jobs_path.with_suffix(".result.json").write_text(json.dumps(results, indent=1))
    finally:
        app.close()  # exits the process


if __name__ == "__main__":
    main()
