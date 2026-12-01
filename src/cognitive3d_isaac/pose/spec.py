"""Constants of the pose block format, version 1 (Cognitive3D's pose stream spec). Section numbers refer to it."""

MAGIC = 0xC3  # §2.1: the pose stream's magic
VERSION = 1
CODEC_ZSTD = 1  # §2.1 codec registry; this encoder writes zstd only
ZSTD_LEVEL = 3  # §3 rule 10
FLAG_KEYFRAME = 0x01  # §2.1 flags bit 0

HEADER_BYTES = 28  # §2.2
GROUP_ORDER = ("p", "r", "s")  # §2.3: the order groups are written in, and their mask bits
GROUP_BIT = {"p": 1, "r": 2, "s": 4}
GROUP_CHANNELS = {"p": 3, "r": 4, "s": 3}

DEFAULT_STEPS = {"pos": 100_000, "rot": 100_000, "scale": 100_000}  # §2.2, in 10^-9 units (positions: nm)
DEFAULT_INTERVAL_US = 5_000_000  # §1: a block holds one interval, 5 s by default
KEYFRAME_PERIOD_US = 30_000_000  # §3 rule 11: K

ENCODER_BODY_CAP = 2_097_152  # §3 rule 1: N_max keeps every body at most 2 MiB
STORED_BLOCK_LIMIT = 983_616  # §3 rule 1: the gateway's per-block limit (prefix + compressed body)
PART_BYTE_CAP = 5_242_880  # §10.1 rule 4: block data per upload part

INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1


def n_max(joint_count, channel_count):
    """§3 rule 1: the most samples a block may hold, from J and C (the object's total channel count), never from a
    measured body: floor((2,097,152 - 28 - J - 4) / (12 + 4 C))."""
    return (ENCODER_BODY_CAP - HEADER_BYTES - joint_count - 4) // (12 + 4 * channel_count)
