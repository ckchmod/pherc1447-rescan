"""Score all reserved regions and check the exported map, including failed cases."""

import csv
from pathlib import Path

import numpy as np

from spline import apply, transform


def table(path, matches, pairs, points, targets, distances):
    xyz = ("x", "y", "z")
    fields = [
        "site",
        "usable",
        "old_level_cell_zyx",
        "new_level_cell_zyx",
        *["old_" + s for s in xyz],
        *["new_" + s for s in xyz],
        "overlap_voxels",
        "ncc_at_start",
        "peak",
        "runner_up",
        "ncc_matched",
        *[k + "_error" for k in distances],
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as h:
        out = csv.writer(h, lineterminator="\n")
        out.writerow(fields)
        for i, (p, q) in enumerate(zip(points, targets)):
            vals = [*p[::-1], *q[::-1]]
            scores = [matches[k][i] for k in ("prior", "peak", "runner", "corr")]
            out.writerow(
                [
                    i + 1,
                    int(matches["usable"][i]),
                    *["/".join(map(str, u[1:])) for u in pairs[i]],
                    *[f"{v:.4f}" for v in vals],
                    int(matches["volume"][i]),
                    *[f"{v:.6f}" for v in scores],
                    *[f"{distances[k][i]:.6f}" for k in distances],
                ]
            )


def describe(v):
    med, p90, top = np.percentile(v, [50, 90, 100])
    return {
        "median": float(med),
        "p90": float(p90),
        "max": float(top),
        "over_five": int((v > 5).sum()),
        "rms": float(np.sqrt(np.mean(v * v))),
    }


def evaluate(out, match, pairs, M0, M, A, F):
    p = match["point"]
    q = apply(M, p) + match["shift"]
    variants = [
        ("orientation", M0, None),
        ("preview", M, None),
        ("affine", A, None),
        ("spline", A, F),
    ]
    errors = {k: np.linalg.norm(transform(m, f, p) - q, axis=1) for k, m, f in variants}
    table(out / "test.csv", match, pairs, p, q, errors)
    return {k: describe(e) for k, e in errors.items()}, errors


def differential(A, F, p):
    """Sample local volume scaling on an interior box, including away from landmarks."""
    axes = [np.linspace(lo, hi, 11) for lo, hi in zip(p.min(0), p.max(0))]
    x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    der = np.stack(
        [transform(A, F, x + 0.5 * d) - transform(A, F, x - 0.5 * d) for d in np.eye(3)], axis=-1
    )
    det = np.linalg.det(der)
    ratios = np.linalg.svd(der, compute_uv=False) / (8.640 / 8.139)
    return {
        "probes": len(x),
        "min_determinant": float(det.min()),
        "max_determinant": float(det.max()),
        "min_relative_stretch": float(ratios.min()),
        "max_relative_stretch": float(ratios.max()),
    }
