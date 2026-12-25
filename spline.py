"""Fit a coarse affine map, then a regularized 3D spline in native voxels."""

import numpy as np
from scipy.spatial.distance import cdist


def apply(m, x):
    return np.asarray(x) @ m[:3, :3].T + m[:3, 3]


def affine(x, y):
    ctr = x.mean(axis=0)
    tgt = y.mean(axis=0)
    L = np.linalg.lstsq(x - ctr, y - tgt, rcond=None)[0].T
    m = np.eye(4)
    m[:3, :3] = L
    m[:3, 3] = tgt - L @ ctr
    return m


def basis(x, centre, scale):
    return (np.asarray(x) - centre) / scale


def spline(x, y, m, smooth):
    centre = x.mean(axis=0)
    scale = np.linalg.norm(x - centre, axis=1).max()
    u = basis(x, centre, scale)
    r = y - apply(m, x)
    b = np.column_stack((np.ones(len(u)), u))
    K = -cdist(u, u)
    system = np.block([[K + np.eye(len(u)) * smooth, b], [b.T, np.zeros((4, 4))]])
    beta = np.linalg.solve(system, np.vstack([r, np.zeros((4, 3))]))
    return {
        "centre": centre,
        "scale": float(scale),
        "control_points": x,
        "weights": beta[:-4],
        "affine": beta[-4:],
    }


def transform(m, f, x):
    if f is None:
        return apply(m, x)
    u = basis(x, f["centre"], f["scale"])
    v = basis(f["control_points"], f["centre"], f["scale"])
    corr = f["affine"][0] + u @ f["affine"][1:] - cdist(u, v) @ f["weights"]
    return apply(m, x) + corr


def stats(v):
    a = np.asarray(v)
    out = np.percentile(a, [50, 90, 100])
    return [round(float(x), 3) for x in out] + [int(np.sum(a > 5))]


def fit_cv(x, y):
    penalties = [0.0, 0.0005, 0.002, 0.008, 0.03, 0.1, 0.3, 1.0]
    # Hold out spatially interleaved sites. Selection never reads the test matches.
    fold = np.arange(len(x)) % 7
    errors = []
    for s in penalties:
        distances = np.zeros(len(x))
        for h in range(7):
            j = fold != h
            m = affine(x[j], y[j])
            f = spline(x[j], y[j], m, s)
            distances[~j] = np.linalg.norm(transform(m, f, x[~j]) - y[~j], axis=1)
        loss = np.mean(np.minimum(distances, 10) ** 2) ** 0.5
        errors.append((float(loss), s, stats(distances)))
    return min(errors), errors


def make_record(p, q, a, lam, target):
    """Serialize XYZ directly, with one fitted correction in each direction."""
    x, y = p[:, ::-1].copy(), q[:, ::-1].copy()
    order = [2, 1, 0, 3]
    m = a[np.ix_(order, order)]
    inv = np.linalg.inv(m)
    fw = spline(x, y, m, lam)
    back = spline(y, x, inv, lam)
    corners = transform(m, fw, x)
    low, high = corners.min(0), corners.max(0)
    axis = np.linspace(-1.5, 1.5, 9)
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    grid = (high + low) / 2 + xyz * (high - low) / 2
    error = np.abs(transform(m, fw, transform(inv, back, grid)) - grid)

    def as_json(f):
        return {k: np.asarray(z).tolist() for k, z in f.items()}

    # Trace of the linear smoother, for the official effective-parameter field.
    u = (x - fw["centre"]) / fw["scale"]
    b = np.column_stack([np.ones(len(u)), u])
    K = -cdist(u, u)
    system = np.block([[K + lam * np.eye(len(x)), b], [b.T, np.zeros((4, 4))]])
    S = np.column_stack([K, b]) @ np.linalg.solve(system, np.eye(len(system))[:, : len(x)])
    edf = 3.0 * float(np.trace(S)) if lam else 3.0 * len(x)
    return {
        "schema_version": "1.3.0",
        "fixed_volume": target,
        "transformation_matrix": m[:3].tolist(),
        "moving_landmarks": x.tolist(),
        "fixed_landmarks": y.tolist(),
        "deformation": {
            "model": "thin-plate-spline",
            "kernel": "-r",
            "regularisation": float(lam),
            "effective_parameters": edf,
            **as_json(fw),
            "inverse": {**as_json(back), "round_trip_max": float(error.max())},
        },
    }
