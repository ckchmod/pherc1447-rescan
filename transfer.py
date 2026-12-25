"""Apply the bundled Vesuvius correction in native XYZ voxel coordinates.

Example: python transfer.py --point 4656 3713 13626
Example: python transfer.py --mesh old.tifxyz new.tifxyz
"""

import argparse
import json
from pathlib import Path

import numpy as np

from spline import transform

HERE = Path(__file__).resolve().parent
FILE = "20250521151220-to-20261223111419.json"
SPACING = (8.640, 8.139)
# Width, height, depth from the published volume arrays.
SHAPES = ((8343, 8343, 24297), (8732, 8732, 23878))


def unpack(record, inverse=False):
    """Interpret the schema 1.3 correction and its separately fitted return map."""
    if record.get("schema_version") != "1.3.0":
        raise ValueError("Expected 1.3.0 with a bidirectional correction")
    m = np.vstack([record["transformation_matrix"], [0.0, 0.0, 0.0, 1.0]])
    f = record["deformation"]
    if f["model"] != "thin-plate-spline" or f["kernel"] != "-r":
        raise ValueError("Expected the three-dimensional negative-distance kernel")
    if inverse:
        m = np.linalg.inv(m)
        f = f["inverse"]
    spline = {
        k: np.asarray(f[k], float)
        for k in ("centre", "scale", "control_points", "weights", "affine")
    }
    if not np.isfinite(m).all() or not all(np.isfinite(a).all() for a in spline.values()):
        raise ValueError("Non-finite map")
    if spline["scale"] <= 0 or spline["affine"].shape != (4, 3):
        raise ValueError("Invalid spline")
    return m, spline


def project(record, points, inverse=False):
    """Map an array of XYZ triples, with a bounded temporary kernel matrix."""
    m, s = unpack(record, inverse)
    pts = np.asarray(points, dtype=float)
    if pts.shape[-1:] != (3,) or not np.all(np.isfinite(pts)):
        raise ValueError("Expected finite XYZ coordinates")
    out = np.empty_like(pts).reshape(-1, 3)
    src = pts.reshape(-1, 3)
    for i in range(0, len(src), 4096):
        out[i : i + 4096] = transform(m, s, src[i : i + 4096])
    return out.reshape(pts.shape)


def load_mesh(path):
    """Read a coordinate grid. A separate binary mask may invalidate extra sites."""
    import tifffile as tif

    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    if meta.get("format") != "tifxyz":
        raise ValueError("Not a TIFXYZ directory")
    data = np.stack([tif.imread(path / (k + ".tif")) for k in "xyz"], axis=-1)
    if data.ndim != 3 or data.shape[-1] != 3:
        raise ValueError("Expected single-channel TIFFs")
    good = np.isfinite(data).all(axis=-1) & (data[:, :, 2] > 0) & (data >= 0).all(axis=-1)
    if (path / "mask.tif").exists():
        mask = tif.imread(path / "mask.tif")
        if mask.shape != good.shape or not np.isin(mask, [0, 255]).all():
            raise ValueError("Only binary, single-channel masks at grid resolution are supported")
        good &= mask == 255
    if not good.any():
        raise ValueError("No valid coordinates")
    return data, good, meta


def save_mesh(record, src, dst, inverse=False):
    """Write coordinates only. The input directory is always left untouched."""
    import tifffile as tif

    src = Path(src).resolve()
    dst = Path(dst).resolve()
    if dst.is_relative_to(src):
        raise ValueError("Output must be outside the original directory")
    if dst.exists():
        raise FileExistsError(dst)
    xyz, good, meta = load_mesh(src)
    points = xyz[good].astype(float)
    if (points >= SHAPES[int(inverse)]).any():
        raise ValueError("Outside the source grid")
    warped = project(record, points, inverse)
    warped = warped.astype(np.float32)
    if (
        not np.isfinite(warped).all()
        or (warped < 0).any()
        or (warped[:, 2] <= 0).any()
        or (warped >= SHAPES[int(not inverse)]).any()
    ):
        raise ValueError("Outside the destination grid")
    full = np.full(xyz.shape, -1.0, dtype=np.float32)
    full[good] = warped
    scale = np.asarray(meta["scale"], float)
    if scale.shape != (2,) or np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("Invalid nominal TIFXYZ sampling density")
    # Scale stores cells per voxel. Keep the same nominal physical grid spacing.
    factor = SPACING[int(not inverse)] / SPACING[int(inverse)]
    out_meta = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": dst.stem,
        "bbox": [warped.min(axis=0).tolist(), warped.max(axis=0).tolist()],
        "scale": (scale * factor).tolist(),
    }
    dst.mkdir(parents=True)
    for j, axis in enumerate("xyz"):
        tif.imwrite(
            dst / (axis + ".tif"),
            np.ascontiguousarray(full[:, :, j]),
            metadata=None,
            photometric="minisblack",
            software=False,
            datetime=False,
            byteorder="<",
        )
    (dst / "meta.json").write_text(json.dumps(out_meta, indent=2) + "\n")
    check, mask, _ = load_mesh(dst)
    if not np.array_equal(check, full) or not np.array_equal(mask, good):
        raise RuntimeError("TIFF export changed coordinates or validity")
    back = project(record, check[mask], not inverse)
    distance = np.linalg.norm(back - points, axis=1)
    return {
        "shape": list(good.shape),
        "vertices": len(points),
        "invalid": int((~good).sum()),
        "max_round_trip_in_source_voxels": float(np.max(distance)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=HERE / "results" / FILE)
    parser.add_argument("--inverse", action="store_true", help="99 to 116 keV")
    choose = parser.add_mutually_exclusive_group(required=True)
    choose.add_argument("--point", type=float, nargs=3, metavar=("X", "Y", "Z"))
    choose.add_argument("--mesh", type=Path, nargs=2, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()
    record = json.loads(args.map.read_text())
    if args.point is not None:
        out = project(record, args.point, args.inverse)
        print(json.dumps({"xyz": out.tolist()}))
    else:
        print(json.dumps(save_mesh(record, *args.mesh, args.inverse)))


if __name__ == "__main__":
    main()
