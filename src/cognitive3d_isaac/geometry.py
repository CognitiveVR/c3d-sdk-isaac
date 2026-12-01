"""Pose maths on float64 arrays: positions (..., 3) and xyzw quaternions (..., 4)."""
import numpy as np


def wxyz_to_xyzw(q):
    return np.asarray(q, dtype=np.float64)[..., [1, 2, 3, 0]]


def normalize(q):
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.divide(q, n, out=np.full_like(q, np.nan), where=n > 0)


def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def qconj(q):
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def qrot(q, v):
    """v rotated by q."""
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def compose(p, q, lp, lq):
    """The pose (p, q) followed by the local pose (lp, lq)."""
    lp = np.broadcast_to(lp, np.broadcast_shapes(np.shape(p), np.shape(lp)))
    lq = np.broadcast_to(lq, np.broadcast_shapes(np.shape(q), np.shape(lq)))
    return p + qrot(q, lp), qmul(q, lq)


def relative(p0, q0, p1, q1):
    """Pose 1 seen from pose 0: (p0, q0)^-1 * (p1, q1)."""
    c = qconj(q0)
    return qrot(c, p1 - p0), qmul(c, q1)
