"""Initialize a moving-to-fixed map from the downsampled scroll silhouettes.

The first preview is the 116 keV acquisition. Arrays and the internal
matrices use ZYX. Each preview voxel is centered in its level-zero block.
"""

import numpy as np
from scipy import ndimage as ndi


def coords(a, stride=3):
    # Foreground centroid and principal frame. Skip disconnected packing material.
    mask = a > 50
    lbl, n = ndi.label(mask)
    if n == 0:
        raise ValueError("Empty data")
    count = np.bincount(lbl.ravel())
    main = lbl == np.argmax(count[1:]) + 1
    p = np.argwhere(main)[::stride]
    if len(p) < 100:
        raise ValueError("Insufficient foreground")
    c = p.mean(0)
    evals, R = np.linalg.eigh(np.cov(p.T))
    return c, R[:, ::-1], np.sqrt(evals[::-1]), main


def candidates(a, b, scale):
    ac, ar, ast, m = coords(a)
    bc, br, bst, n = coords(b)
    p = np.argwhere(m)[::127] - ac
    transforms = []
    for k in range(8):
        r = br @ np.diag([1 - 2 * ((k >> j) & 1) for j in range(3)]) @ ar.T
        if np.linalg.det(r) < 0:
            continue
        x = scale * (p @ r.T) + bc
        score = np.mean(ndi.map_coordinates(n, x.T, order=0))
        transforms.append((float(score), r))
    transforms.sort(reverse=True, key=lambda pair: pair[0])
    return ac, bc, ast, bst, transforms


def matrix0(ca, cb, rotation, scale):
    mat = np.eye(4)
    mat[:3, :3] = rotation * scale
    mat[:3, 3] = cb - mat[:3, :3] @ ca
    return mat


def apply(M, p):
    return np.asarray(p) @ M[:3, :3].T + M[:3, 3]


def sample(vol, xyz):
    return ndi.map_coordinates(vol, xyz.T, order=1, mode="constant")


def clean(vol):
    mask = coords(vol)[3]
    vals = vol[ndi.binary_erosion(mask, iterations=2)]
    lo, hi = np.percentile(vals, [10, 90])
    scale = max((hi - lo) / 2.56, 0.01)
    a = ((vol.astype("f") - float(np.median(vals))) / float(scale)).clip(-3, 3)
    a[~mask] = -3
    return a, mask


def refine(a, b, M, seed=733, points=35000, sigmas=(1.8, 0.8, 0.25), niter=10, verbose=False):
    a, mask = clean(a)
    b, _ = clean(b)
    ids = np.flatnonzero(ndi.binary_dilation(mask, iterations=1))
    rng = np.random.default_rng(seed)
    p = np.column_stack(
        np.unravel_index(rng.choice(ids, min(points, len(ids)), replace=False), mask.shape)
    )
    p = p.astype(float)
    m = p.mean(0)
    s = p.std(0)
    R = np.eye(4)
    R[:3, :3] = np.diag(1 / s)
    R[:3, 3] = -m / s
    A = np.column_stack([apply(R, p), np.ones(len(p))])
    for sigma in sigmas:
        asrc = ndi.gaussian_filter(a, sigma) if sigma > 0 else a
        moving = ndi.gaussian_filter(b, sigma) if sigma > 0 else b
        f = sample(asrc, p)
        grad = np.gradient(moving)
        for it in range(niter):
            q = apply(M, p)
            targ = sample(moving, q)
            val = targ - f
            g = np.column_stack([sample(d, q) for d in grad])
            G = (g[:, :, None] * A[:, None, :]).reshape(len(p), 12)
            G = np.column_stack([G, np.ones(len(f)), targ])
            w = 1 / (1 + (val / 1.8) ** 2)
            H = G.T * w
            theta = np.linalg.solve(H @ G + 1e-5 * np.eye(G.shape[1]), H @ (-val))
            step = theta[:12].reshape(3, 4)
            M = M.copy()
            M[:3] += 0.80 * step @ R
            if np.linalg.norm(step) < 0.002:
                break
        if verbose:
            print(
                sigma,
                it,
                np.corrcoef(f, targ)[0, 1].round(4),
                np.linalg.norm(step).round(5),
                np.linalg.svd(M[:3, :3])[1].round(5),
            )
    return M


def voxel(M, r=64):
    T = np.eye(4)
    T[:3, :3] *= r
    T[:3, 3] = (r - 1) / 2
    return T @ M @ np.linalg.inv(T)


def estimate(old, new):
    scale = 8.640 / 8.139
    ca, cb, _, _, plans = candidates(old, new, scale)
    # One pair of whole-scroll scans. Do not use this for fragments.
    if plans[0][0] < 0.90 or plans[0][0] - plans[1][0] < 0.12:
        raise ValueError("Low overlap or ambiguous orientation")
    m0 = matrix0(ca, cb, plans[0][1], scale)
    m = refine(old, new, m0)
    return voxel(m0), voxel(m), [v for v, r in plans]
