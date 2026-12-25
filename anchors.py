"""Find local translations using aligned CT contrast, independently of the spline.

Inside a block the coarse linear part is held fixed. Both images are filtered.
The first stage scores integer shifts using FFTs and overlapping signal power.
The second stage adjusts intercept, gain and translation on a common interior.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import irfftn, next_fast_len, rfftn


def affine_local(M, pair):
    (_, l, *a), (_, h, *b) = pair
    assert l == h
    f = 2**l
    L = M[:3, :3]
    cen = (f - 1) * 0.5
    offset = (L @ (np.asarray(a) * 64 * f + cen) + M[:3, 3] - cen) / f - np.asarray(b) * 64
    return L, offset


def prep(tile):
    a = tile.astype("f")
    a = np.clip(a, 15, 165)
    hp = ndi.gaussian_filter(a, 0.45) - ndi.gaussian_filter(a, 2.2)
    return hp / np.sqrt(ndi.gaussian_filter(hp * hp, 2.0) + 12.0)


def interp(arr, p):
    return ndi.map_coordinates(arr, p.T, order=1, mode="constant", cval=0)


def guess(A, B, L, o, radius=10):
    c = np.array([31.5] * 3)
    mid = np.rint(np.linalg.solve(L, L @ c + o - c)).astype(int)
    # All rotations are around the two block centres; the search is in source coordinates.
    s = tuple([next_fast_len(127)] * 3)

    def corr(x, y):
        return irfftn(rfftn(x, s) * rfftn(y[::-1, ::-1, ::-1], s), s)

    b = ndi.affine_transform(B, L, c - L @ c, order=1)
    one = np.ones_like(A)
    valid = ndi.affine_transform(one, L, c - L @ c, order=0)
    cross = corr(b, A)
    energy = corr(b * b, one) * corr(valid, A * A)
    cross /= np.sqrt(np.maximum(energy, 1.0))
    p = mid + 63
    lo, hi = np.maximum(p - radius, 0), np.minimum(p + radius + 1, 127)
    crop = cross[tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))]
    ix = np.array(np.unravel_index(crop.argmax(), crop.shape))
    s = ix + lo - 63
    peak = crop[tuple(ix)]
    crop[tuple(slice(max(0, x - 2), x + 3) for x in ix)] = -np.inf
    runner = crop.max()
    init = c + L @ (s - c)
    return init, peak, runner, s - mid


def local(M, pair, blocks, radius=10):
    A, B = [prep(blocks[k]) for k in pair]
    L, o = affine_local(M, pair)
    init, peak, runner, search = guess(A, B, L, o, radius)
    pc = np.indices([64] * 3, dtype=np.int16).reshape(3, -1).T
    q = pc @ L.T + init
    ok = np.all((q >= 3) & (q <= 60) & (pc >= 3) & (pc <= 60), axis=1)
    sel = pc[ok]
    if len(sel) < 8000:
        raise ValueError("Insufficient overlap")
    sel = sel[:: max(1, len(sel) // 25735)]
    center = np.mean(sel, axis=0)
    f = A[tuple(sel.T)]
    prior = np.corrcoef(f, interp(B, sel @ L.T + o))[0, 1]
    q0 = sel @ L.T
    gb = np.gradient(B)
    offset = init.copy()
    for i in range(8):
        x = q0 + offset
        g = interp(B, x)
        grad = np.column_stack([interp(d, x) for d in gb])
        D = np.column_stack([grad, g, np.ones_like(g)]).astype("d")
        res = f - g
        t = D.T * (1 / (1 + (res / 1.0) ** 2))
        step = np.linalg.solve(t @ D + 1.0e-6 * np.eye(5), t @ res)[:3]
        offset += 0.76 * step
        if np.linalg.norm(step) < 0.001:
            break
    corr = np.corrcoef(f, interp(B, q0 + offset))[0, 1]
    _, level, *a = pair[0]
    p = (np.asarray(a) * 64 + center + 0.5) * (2**level) - 0.5
    shift = (offset - o) * (2**level)
    return {
        "point": p,
        "shift": shift,
        "prior": prior,
        "peak": float(peak),
        "runner": float(runner),
        "corr": corr,
        "volume": int(ok.sum()),
        "search": search,
        "step": np.linalg.norm(step),
    }


def measure(pairs, blocks, mat, radius):
    rows = []
    for pair in pairs:
        r = local(mat, pair, blocks, radius)
        r["usable"] = bool(
            np.isfinite(r["corr"])
            and r["corr"] >= 0.60
            and r["peak"] > 0.40
            and r["peak"] - r["runner"] > 0.06
            and r["step"] < 0.2
            and np.max(abs(r["search"])) < radius
        )
        rows.append(r)
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}
