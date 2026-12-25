"""Re-create the 76 fit and 48 test pairs chosen before the high-resolution reads."""

import numpy as np
from scipy import ndimage as ndi


def target_cells(source, mat, level):
    n = 64 * 2**level
    p = (np.asarray(source, dtype=float) + 0.5) * n - 0.5
    q = p @ mat[:3, :3].T + mat[:3, 3]
    return np.floor((q + 0.5) / n).astype(int)


def make_pairs(source, mat, level):
    target = target_cells(source, mat, level)
    return [((0, level, *map(int, p)), (1, level, *map(int, q))) for p, q in zip(source, target)]


PILOTS = np.array([[26, 7, 9], [24, 6, 12], [21, 7, 8], [33, 7, 7]], dtype=int)


def sites(vol, mat):
    # 8 preview voxels span one L3 cell in each direction.
    labels, _ = ndi.label(vol > 50)
    main = labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1
    mask = ndi.binary_erosion(main, iterations=5)
    cells = np.argwhere(mask[4::8, 4::8, 4::8])
    cells = cells[((cells + 1) * 8 <= np.array(vol.shape)).all(axis=1)]
    # Protect both source and destination blocks against cross-split reuse.
    rng = np.random.default_rng(1447)
    candidates = cells[rng.permutation(len(cells))]
    dest = target_cells(candidates, mat, 3)

    def minsep(x, y):
        return np.max(np.abs(x[:, None, :] - y[None, :, :]), axis=2).min(axis=1)

    dist = minsep(candidates, PILOTS)
    zmin, zmax = int(cells[:, 0].min()), int(cells[:, 0].max() + 1)
    binid = np.minimum(11, (candidates[:, 0] - zmin) * 12 // (zmax - zmin))
    in_train = list(PILOTS)
    reserved = []
    used = set(map(tuple, target_cells(PILOTS, mat, 3)))
    # Choose six sites per stratum, preferring a spread over the cross-section.
    distance = np.linalg.norm(candidates[:, None, :] - PILOTS[None, :, :], axis=2).min(axis=1)
    for _ in range(6):
        for z in rng.permutation(12):
            available = [
                j for j in np.flatnonzero((binid == z) & (dist >= 1)) if tuple(dest[j]) not in used
            ]
            if not available:
                raise ValueError("insufficient area")
            j = max(available, key=lambda j: distance[j] + rng.uniform(0, 1.3))
            p = candidates[j]
            in_train.append(p)
            used.add(tuple(dest[j]))
            dist = np.minimum(dist, np.max(abs(candidates - p), axis=1))
            distance = np.minimum(distance, np.linalg.norm(candidates - p, axis=1))
    mindst = minsep(dest, np.array(list(used)))
    for z in range(12):
        remaining = (dist >= 1) & (mindst >= 1) & (binid == z)
        for _ in range(4):
            available = np.flatnonzero(remaining)
            if not len(available):
                raise ValueError("too few test candidates")
            j = max(available, key=lambda j: distance[j] + rng.uniform(0, 2))
            p = candidates[j]
            reserved.append(p)
            remaining[j] = False
            distance = np.minimum(distance, np.linalg.norm(candidates - p, axis=1))
    return np.array(in_train), np.array(reserved)


def test_sites(reserved, mat):
    # Within each reserved pair, select an L1 source and destination cell.
    out = []
    for parent, dparent in zip(reserved, target_cells(reserved, mat, 3)):
        sub = parent * 4 + np.array(list(np.ndindex(4, 4, 4)))
        q = target_cells(sub, mat, 1)
        ids = np.flatnonzero((q // 4 == dparent).all(axis=1))
        if not len(ids):
            raise ValueError("no smaller matched cell")
        p = (sub + 0.5) * 128 - 0.5
        t = (p @ mat[:3, :3].T + mat[:3, 3] + 0.5) / 128
        overlap = np.abs(t - q - 0.5).max(axis=1)
        central = np.linalg.norm((sub + 0.5) - 4 * (parent + 0.5), axis=1)
        k = min(ids, key=lambda j: overlap[j] + 0.17 * central[j])
        out.append(sub[k])
    return np.array(out)
