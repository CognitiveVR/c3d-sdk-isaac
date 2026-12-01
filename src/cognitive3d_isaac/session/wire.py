"""Isaac's frame (REP-103: X forward, Y left, Z up, metres; quaternions x, y, z, w) to the pose wire's (Unity's: Y up,
left-handed): position (x, y, z) -> (-y, z, x), quaternion (x, y, z, w) -> (-y, z, x, -w). Every recorded
sample reads back exact through this."""
import numpy as np


def pos(p):
    p = np.asarray(p, dtype=np.float64)
    return np.stack([-p[..., 1], p[..., 2], p[..., 0]], axis=-1)


def quat(q):
    q = np.asarray(q, dtype=np.float64)
    return np.stack([-q[..., 1], q[..., 2], q[..., 0], -q[..., 3]], axis=-1)


def mats_to_quats(m):
    """(N, 3, 3) rotations -> (N, 4) xyzw, w >= 0."""
    m = np.asarray(m, dtype=np.float64)
    t = np.trace(m, axis1=1, axis2=2)
    q = np.empty((len(m), 4))
    c0 = t > 0
    c1 = ~c0 & (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
    c2 = ~c0 & ~c1 & (m[:, 1, 1] > m[:, 2, 2])
    c3 = ~(c0 | c1 | c2)
    s = np.sqrt(np.maximum(t[c0] + 1, 0)) * 2
    q[c0] = np.stack([(m[c0, 2, 1] - m[c0, 1, 2]) / s, (m[c0, 0, 2] - m[c0, 2, 0]) / s,
                      (m[c0, 1, 0] - m[c0, 0, 1]) / s, s / 4], axis=1)
    s = np.sqrt(np.maximum(1 + m[c1, 0, 0] - m[c1, 1, 1] - m[c1, 2, 2], 0)) * 2
    q[c1] = np.stack([s / 4, (m[c1, 0, 1] + m[c1, 1, 0]) / s, (m[c1, 0, 2] + m[c1, 2, 0]) / s,
                      (m[c1, 2, 1] - m[c1, 1, 2]) / s], axis=1)
    s = np.sqrt(np.maximum(1 + m[c2, 1, 1] - m[c2, 0, 0] - m[c2, 2, 2], 0)) * 2
    q[c2] = np.stack([(m[c2, 0, 1] + m[c2, 1, 0]) / s, s / 4, (m[c2, 1, 2] + m[c2, 2, 1]) / s,
                      (m[c2, 0, 2] - m[c2, 2, 0]) / s], axis=1)
    s = np.sqrt(np.maximum(1 + m[c3, 2, 2] - m[c3, 0, 0] - m[c3, 1, 1], 0)) * 2
    q[c3] = np.stack([(m[c3, 0, 2] + m[c3, 2, 0]) / s, (m[c3, 1, 2] + m[c3, 2, 1]) / s, s / 4,
                      (m[c3, 1, 0] - m[c3, 0, 1]) / s], axis=1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 3] < 0] *= -1
    return q
