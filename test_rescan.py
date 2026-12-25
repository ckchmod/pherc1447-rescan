"""Offline unit, geometry and release regression tests. No downloaded cache required."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import google_crc32c as crc
import numpy as np
from anchors import local
from coarse import apply, voxel
from public_blocks import MANIFEST, check, get, index
from reproduce import PLAN_ID
from scipy.ndimage import gaussian_filter, shift
from transfer import FILE, HERE, load_mesh, project, save_mesh, unpack

from spline import affine, make_record, spline, transform

BASE = HERE / "results"
REF = json.loads((BASE / FILE).read_text())
METRICS = json.loads((BASE / "metrics.json").read_text())


class InputTests(unittest.TestCase):
    def test_corrupted_chunk(self):
        self.assertEqual(len(MANIFEST), 572)
        with self.assertRaises(ValueError):
            check(Path("l6-0.bin"), b"wrong")

    def test_no_implicit_network(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            get("https://example.invalid", Path(d) / "missing", None, 100, False)

    def test_shard_header(self):
        data = np.asarray([63, 222], dtype="<u8").tobytes()
        good = data + crc.value(data).to_bytes(4, "little")
        self.assertEqual(index(good, (1, 1, 1)).ravel().tolist(), [63, 222])
        with self.assertRaises(ValueError):
            index(b"\0" + good[1:], (1, 1, 1))

    def test_separate_blocks_both_scans(self):
        raw = (HERE / "plan.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PLAN_ID)
        d = json.loads(raw)
        for i in (0, 1):
            fit = {tuple(p[i][2:]) for p in d["train"]}
            test = {tuple(p[i][2:]) for p in d["test"]}
            self.assertEqual((len(fit), len(test)), (76, 48))
            self.assertFalse(fit & {tuple(v // 4 for v in x) for x in test})


class MathTests(unittest.TestCase):
    def test_pyramid_centres(self):
        m = np.array([[0.99, 0.01, 0, -2], [0, -1.0, 0, 89], [0, 0, -1.0, 141], [0, 0, 0, 1.0]])
        pos = np.array([[3.0, 9.0, 25.0], [100.0, 55.0, 76.0]])
        np.testing.assert_allclose(
            apply(voxel(m), pos), 64 * (apply(m, (pos + 0.5) / 64 - 0.5) + 0.5) - 0.5
        )

    def test_identity_has_no_half_voxel_offset(self):
        np.testing.assert_allclose(voxel(np.eye(4)), np.eye(4))

    def test_synthetic_translation(self):
        orig = np.random.default_rng(271).normal(size=(64, 64, 64))
        tile = 100 + 52 * gaussian_filter(orig, 0.77)
        delta = np.array([3.2, -1.9, 0.82])
        target = shift(tile, delta, order=3, mode="reflect")
        pair = ((0, 1, 4, 4, 4), (1, 1, 4, 4, 4))
        match = local(np.eye(4), pair, dict(zip(pair, [tile, target])), 9)
        np.testing.assert_allclose(match["shift"], 2 * delta, atol=0.26)
        self.assertGreater(match["corr"], 0.93)

    def test_axis_order_and_recovery(self):
        rng = np.random.default_rng(1991)
        p = rng.uniform(0.0, 600.0, (32, 3))
        q = p[:, [1, 2, 0]] + [12.0, 28.0, 35.0] + 1.8 * np.cos(p / 110.0)
        m = affine(p, q)
        record = make_record(p, q, m, 0.0, "test")
        np.testing.assert_allclose(project(record, p[:, ::-1]), q[:, ::-1], atol=1.0e-7)
        np.testing.assert_allclose(project(record, q[:, ::-1], True), p[:, ::-1], atol=1.0e-7)
        f = spline(p, q, m, 0.0)
        z = rng.uniform(0.0, 600.0, (15, 3))
        np.testing.assert_allclose(transform(m, f, z)[:, ::-1], project(record, z[:, ::-1]))

    def test_reject_unrecognized_kernel(self):
        r = json.loads(json.dumps(REF))
        r["deformation"]["kernel"] = "unknown"
        with self.assertRaises(ValueError):
            unpack(r)

    def test_reject_invalid_coordinate(self):
        with self.assertRaises(ValueError):
            project(REF, [24, 51, np.nan])
        with self.assertRaises(ValueError):
            project(REF, [24, 51])


class EvidenceTests(unittest.TestCase):
    def test_issue_coordinate(self):
        np.testing.assert_allclose(
            project(REF, [4656, 3713, 13626]),
            [4014.426932, 5240.900337, 13347.447948],
            rtol=0,
            atol=1.0e-5,
        )

    def test_all_test_distances(self):
        with (BASE / "test.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 48)
        self.assertTrue(all(r["usable"] == "1" for r in rows))
        p, q = [
            np.array([[float(r[side + "_" + s]) for s in "xyz"] for r in rows])
            for side in ("old", "new")
        ]
        m, _ = unpack(REF)
        affine_errors = np.linalg.norm(apply(m, p) - q, axis=1)
        bend_errors = np.linalg.norm(project(REF, p) - q, axis=1)
        self.assertEqual(np.flatnonzero(affine_errors <= bend_errors).tolist(), [11])
        for name, v in [("affine", affine_errors), ("spline", bend_errors)]:
            # The CSV gives points rounded to 0.0001 of a voxel.
            np.testing.assert_allclose(v, [float(r[name + "_error"]) for r in rows], atol=0.0002)
            scores = METRICS["distance_in_fixed_voxels"][name]
            np.testing.assert_allclose(
                np.percentile(v, [50, 90, 100]),
                [scores["median"], scores["p90"], scores["max"]],
                atol=0.0002,
            )

    def test_mesh(self):
        folder = BASE / "w058-on-20261223111419.tifxyz"
        data, valid, meta = load_mesh(folder)
        self.assertEqual(data.shape, (229, 404, 3))
        self.assertEqual(valid.sum(), 72034)
        self.assertTrue((data[~valid] == -1).all())
        np.testing.assert_allclose(meta["bbox"], [data[valid].min(0), data[valid].max(0)])
        np.testing.assert_allclose(meta["scale"], [0.05 * 8.139 / 8.64] * 2)
        with self.assertRaises(FileExistsError):
            save_mesh(REF, folder, BASE)
        with self.assertRaises(ValueError):
            save_mesh(REF, folder, folder / "other")

    def test_off_grid_round_trip(self):
        p = np.array(REF["fixed_landmarks"])
        low, high = p.min(0), p.max(0)
        xyz = np.random.default_rng(52).uniform(low, high, (151, 3))
        back = project(REF, project(REF, xyz, True))
        self.assertLess(np.max(np.linalg.norm(back - xyz, axis=1)), 0.12)

    def test_viewer_integrity(self):
        text = (BASE / "review/index.html").read_text()
        self.assertNotIn("__MEASUREMENTS__", text)
        self.assertEqual(text.count("data:image/png;base64,"), 75)
        self.assertNotIn("<script src", text)
        home = str(Path.home())
        if len(home) > 4:
            self.assertNotIn(home, text)


if __name__ == "__main__":
    unittest.main()
