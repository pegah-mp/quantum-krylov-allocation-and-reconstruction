"""Spectral moment curves and weighted projection onto a fixed energy grid."""

import numpy as np
from scipy.linalg import eigh


def atoms(x, m, tau, derivative=0, augment=False):
    """Evaluate the moment curve, or its first or second energy derivative."""
    x = np.atleast_1d(x)
    d = 4 * m - 3
    D = np.zeros((d, len(x)))
    D[0] = x if derivative == 0 else 1 if derivative == 1 else 0
    for l in range(1, m):
        t = l * tau
        k = 1 + 4 * (l - 1)
        c = np.cos(t * x)
        s = np.sin(t * x)
        if derivative == 0:
            D[k:k + 4] = [c, x * c, -s, -x * s]
        elif derivative == 1:
            D[k:k + 4] = [-t * s, c - t * x * s, -t * c, -s - t * x * c]
        else:
            D[k:k + 4] = [
                -t * t * c,
                -2 * t * s - t * t * x * c,
                t * t * s,
                -2 * t * c + t * t * x * s,
            ]
    return np.vstack([np.ones(len(x)) if derivative == 0 else np.zeros(len(x)), D]) if augment else D


def project(D, y, C, tol=2e-07, max_iter=1800, cov_floor=1e-12):
    """Feasible fully-corrective convex hull projection, no wall-clock cutoff.

    Affine least-squares uses differences and QR/SVD rather than normal equations.
    The Frank-Wolfe gap certifies objective suboptimality in whitened units.
    """
    ev, U = eigh((C + C.T) / 2)
    ev = np.maximum(ev, cov_floor)
    B = U / np.sqrt(ev) @ U.T
    A = B @ (D - y[:, None])
    ids = [int(np.argmin(np.sum(A * A, axis=0)))]
    w = np.ones(1)
    for it in range(max_iter):
        p = A[:, ids] @ w
        dots = A.T @ p
        j = int(np.argmin(dots))
        gap = max(0.0, float(p @ p - dots[j]))
        if gap < tol:
            break
        if j in ids:
            if gap < 2e-05:
                break
            raise RuntimeError(('active_atom_stall', gap, it))
        ids.append(j)
        w = np.r_[w, 0.0]
        for minor in range(200):
            X = A[:, ids]
            diff = X[:, 1:] - X[:, [0]]
            t = np.linalg.lstsq(diff, -X[:, 0], rcond=1e-13)[0]
            wa = np.r_[1 - t.sum(), t]
            if wa.min() >= -1e-12:
                w = np.maximum(wa, 0.0)
                w /= w.sum()
                break
            neg = np.where(wa < -1e-12)[0]
            frac = np.min(w[neg] / (w[neg] - wa[neg]))
            w = w + frac * (wa - w)
            keep = w > 1e-13
            ids = [j for j, k in zip(ids, keep) if k]
            w = w[keep]
            w /= w.sum()
        else:
            raise RuntimeError('minor cycle limit')
    p = A[:, ids] @ w
    gap = max(0.0, float(p @ p - np.min(A.T @ p)))
    return (D[:, ids] @ w, dict(
        gap=gap,
        iterations=it + 1,
        active=len(ids),
        objective=float(p @ p / 2),
    ))
