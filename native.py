"""Select native-size CT evidence by coordinates. ZYX internally."""

from itertools import product

import numpy as np

from spline import apply, transform

VIEWS = {
    "gap": (13626, 3713, 4656),
    "thin": (13451, 4094, 3597),
    "lip": (12068, 4329, 3699),
}


def planes(zyx, step=1):
    z, y, x = zyx
    zz, yy, xx = np.mgrid[z - 2 : z + 3 : step, y - 80 : y + 80 : step, x - 128 : x + 128 : step]
    return np.stack((zz, yy, xx), axis=-1).reshape(-1, 3)


def view_boxes(centre, A, F):
    p = planes(centre)
    q = apply(A, p)
    b = transform(A, F, np.array(list(product(*zip(p.min(0), p.max(0))))))
    # Bounds include a margin for linear CT interpolation and shift.
    dst = np.vstack([q, b])

    def box(u, r):
        return np.stack(
            [np.floor(u.min(0) - r).astype(int) // 64, np.ceil(u.max(0) + r).astype(int) // 64 + 1]
        )

    return box(p, 0), box(dst, 3)


def jobs(centre, A, F):
    boxes = view_boxes(centre, A, F)
    return [
        (i, 0, *map(int, a))
        for i, (lo, hi) in enumerate(boxes)
        for a in product(*[range(l, h) for l, h in zip(lo, hi)])
    ]


from public_blocks import chunks
from scipy import ndimage as ndi


def assemble(keys, boxes, i):
    lo, hi = boxes
    vol = np.empty(tuple(64 * (hi - lo)), dtype=np.uint8)
    for pt in product(*[range(l, h) for l, h in zip(lo, hi)]):
        sl = tuple(slice(64 * p, 64 * (p + 1)) for p in (pt - lo))
        vol[sl] = keys[(i, 0, *pt)]
    return vol, lo * 64


def read(box, p):
    v, origin = box
    q = p - origin
    if np.any(q < 0) or np.any(q > np.array(v.shape) - 1):
        raise ValueError("Sample outside fetched CT blocks")
    return ndi.map_coordinates(v, q.T, order=1, output=np.float32).reshape(5, 160, 256)


def ncc(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def native(root, A, F, download=False):
    todo = {k for c in VIEWS.values() for k in jobs(c, A, F)}
    blocks = chunks(root, todo, download)
    info = {}
    images = {}
    for name, c in VIEWS.items():
        b0, b1 = view_boxes(c, A, F)
        ref = assemble(blocks, b0, 0)
        target = assemble(blocks, b1, 1)
        p = planes(c)
        measured = read(ref, p)
        affine = read(target, apply(A, p))
        warped = read(
            target,
            np.concatenate([transform(A, F, p[i : i + 4096]) for i in range(0, len(p), 4096)]),
        )
        images[name] = [measured, affine, warped]
        q = transform(A, F, np.asarray([c], float))[0]
        distance = np.linalg.norm(q - apply(A, c))
        info[name] = {
            "old_xyz": list(c[::-1]),
            "new_xyz": q[::-1].tolist(),
            "change_vs_affine_voxels": float(distance),
            "ncc_affine": ncc(measured, affine),
            "ncc_warp": ncc(measured, warped),
        }
    return info, images
