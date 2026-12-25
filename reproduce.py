"""Reproduce the two-scan fit, its independent evaluation and the transferred mesh."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from anchors import measure
from coarse import estimate
from evaluation import differential, evaluate, table
from native import native
from public_blocks import SOURCES, chunks, previews, seed, verify_all
from transfer import FILE, project, save_mesh

from design import make_pairs, sites, test_sites
from spline import affine, apply, fit_cv, make_record, spline

HERE = Path(__file__).resolve().parent
PLAN_ID = "76b58e7d67f25bfa774a19ebbd03e4efd1053a205f4bacf17f949804bbe645de"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plan(old, M):
    raw = (HERE / "plan.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN_ID:
        raise ValueError("Changed block plan")
    src, rs = sites(old, M)
    train = make_pairs(src, M, 3)
    test = make_pairs(test_sites(rs, M), M, 1)
    actual = {"train": train, "test": test}
    if json.loads(json.dumps(actual)) != json.loads(raw):
        raise ValueError("Region selection changed")
    for side in [0, 1]:
        a = {k[side][2:] for k in train}
        b = {tuple(np.array(k[side][2:]) // 4) for k in test}
        if a & b:
            raise ValueError("Region overlap between fit and test")
        if len(a) != 76 or len({k[side] for k in test}) != 48:
            raise ValueError("Duplicated data in block plan")
    return train, test


def matches(root, pairs, M, radius, fetch):
    tiles = chunks(root, {key for pair in pairs for key in pair}, fetch)
    return measure(pairs, tiles, M, radius)


def run(root, out, download=False, render=False):
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    root.mkdir(parents=True, exist_ok=True)
    print("Estimating initial alignment from level 6", flush=True)
    old, new = previews(root, download)
    M0, M, overlap = estimate(old, new)
    train, test = plan(old, M)
    print("Measuring 76 level 3 anchors", flush=True)
    fit = matches(root, train, M, 10, download)
    points = fit["point"]
    target = apply(M, points) + fit["shift"]
    keep = fit["usable"]
    if keep.sum() < 50:
        raise ValueError("Too few stable anchors")
    p, q = points[keep], target[keep]
    A = affine(p, q)
    (_loss, lam, _cv), scores = fit_cv(p, q)
    F = spline(p, q, A, lam)
    record = make_record(p, q, A, lam, SOURCES[1])
    train_xyz = project(record, p[:, ::-1])
    if not np.allclose(train_xyz[:, ::-1], q, atol=1e-6, rtol=0):
        raise ValueError("Reference fit changed")
    audit = differential(A, F, p)
    if audit["min_determinant"] <= 0:
        raise ValueError("Suspicious Jacobian")
    print("Scoring all 48 level 1 pairs on a frozen fit", flush=True)
    hold = matches(root, test, M, 18, download)
    out.mkdir(parents=True)
    save(out / FILE, record)
    table(out / "train.csv", fit, train, points, target, {})
    summary, errors = evaluate(out, hold, test, M0, M, A, F)
    print("Resampling the three level 0 examples", flush=True)
    details, stacks = native(root, A, F, download)
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "w058"
        seed(root, src, download)
        mesh = save_mesh(record, src, out / "w058-on-20261223111419.tifxyz")
    bytecount = verify_all(root)
    stats = {
        "moving": SOURCES[0],
        "fixed": SOURCES[1],
        "inputs_bytes": bytecount,
        "overlaps": overlap,
        "fit_count": len(p),
        "sites_scored": len(test),
        "flagged_test_sites": (np.flatnonzero(~hold["usable"]) + 1).tolist(),
        "cross_validation": [{"smoothing": s, "capped_rmse": loss} for loss, s, _ in scores],
        "selected_smoothing": lam,
        "distance_in_fixed_voxels": summary,
        "median_test_match_ncc": float(np.median(hold["corr"])),
        "local_volume_checks": audit,
        "new_mesh": mesh,
        "example_CT": details,
        "inverse_grid_max_component": record["deformation"]["inverse"]["round_trip_max"],
    }
    save(out / "metrics.json", stats)
    if render:
        from present import present

        present(out / "review", stats, stacks, errors, hold)
    print(json.dumps(summary, indent=2), flush=True)
    print("Wrote", out)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--fetch", action="store_true", help="download missing public objects")
    ap.add_argument("--render", action="store_true", help="build the offline viewer and figures")
    args = ap.parse_args()
    run(args.cache.resolve(), args.output.resolve(), args.fetch, args.render)


if __name__ == "__main__":
    main()
