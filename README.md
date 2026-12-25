# One scroll, two scans · PHerc. 1447

**Transfer surface coordinates between the 116 keV scan of May 2025 and the 99 keV rescan of December 2026.** The [map](results/20250521151220-to-20261223111419.json) includes both directions. The [transferred w058 grid](results/w058-on-20261223111419.tifxyz/) is ready for inspection with volume `20261223111419`. The [two acquisitions](https://scrollprize.org/data_browser/PHerc1447) differ in orientation, contrast and voxel size.

**[Open the offline comparison](results/review/index.html)** · [All 48 test sites](results/test.csv) · [Metrics](results/metrics.json) · [Methods](METHODS.md) · [Sources and rights](DATA.md)

Download the HTML and open it locally. Select an area and move the cursor to read coordinates in both volumes. The page works offline. The two figures below are previews.

![Three consecutive-slice comparisons of the 2025 scan and aligned 2026 acquisition. Colored fringes shrink under the curved map.](results/review/sections.png)

## Why map the pair?

An annotator working on the 2025 reconstruction may want to inspect the same sheet at another energy. Without a good starting transform they have to find the feature again before they can check a trace. The [Vesuvius registration design](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/DESIGN.md) takes a starting map as an input. Here the initial alignment comes from two small previews. A sparse set of local image matches then corrects residual shifts.

The [December 23 public index](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) had no volume transform listed for PHerc. 1447 at the time of this experiment. There may be other work in progress. The map here is a candidate for human review.

## Check a point

Use native, level-zero **X, Y, Z** coordinates. The 2025 volume is `20250521151220`. Its separate reconstruction `20261223155235` is outside this test. The 2026 target is `20261223111419`. Selecting the wrong 2026 volume will produce misleading results.

With NumPy and SciPy installed, run from the release directory.

```sh
python transfer.py --point 4656 3713 13626
python transfer.py --inverse --point 4014.426932 5240.900337 13347.447948
```

The first command locates the gap discussed in [ScrollPrize/villa #3076](https://github.com/ScrollPrize/villa/issues/3076). The second maps back to the original point, within a small fitting tolerance. A coordinate is a location to inspect. It can fall in empty space.

### Transfer a surface

Open the complete [example directory](results/w058-on-20261223111419.tifxyz/) in a TIFXYZ reader with the **99 keV** volume. The example preserves all 72,034 valid vertices and all 20,482 absent points in the original w058 grid. Existing trace errors transfer with it. For another compatible grid from the same volume, install tifffile and run the following with a new output path.

```sh
python transfer.py --mesh input.tifxyz rescan.tifxyz
```

The grid has the same rows and columns. The nominal density is adjusted for the voxel scale. The program writes only coordinates and metadata. If a separate mask is present it must be a single-channel 0/255 mask at grid resolution. It is folded into the output coordinates. Appearance layers and annotations require separate review. Never replace a source mesh.

## How accurate is the transfer?

The curved map reduced median distance to the local CT match from **6.87 to 0.86 target voxels**, about 55.9 to 7.0 µm, at 48 held-out sites. It improved 47. At site 12 the distance increased from 0.941 to 0.985 voxels. Site 1 had the largest remaining distance at 3.054 voxels.

| Mapping | Median | 90th percentile | Worst | Over 5 voxels |
| --- | ---: | ---: | ---: | ---: |
| Centroid, principal axes and nominal scale | 32.601 | 40.963 | 49.145 | 48 |
| Whole-scroll preview fit | 8.236 | 13.675 | 16.937 | 41 |
| Affine fit to 76 anchors | 6.867 | 10.982 | 17.042 | 34 |
| Same 76 anchors plus a spline | **0.861** | **1.566** | **3.054** | **0** |

![Per-site distance from the affine and curved maps to the local CT match. All 48 test regions are included.](results/review/distances.png)

All distances use 8.139 µm target voxels. The test regions are separate from fitting blocks in both scans, and the comparison points were measured at four times the linear resolution used for fitting. We counted all 48 checks. The automated references share the preview alignment and matching algorithm with the fit. Their own errors are unknown. These numbers measure agreement with those references. Official registration review, sheet identity and ink remain unverified.

## Reproduce the experiment

The reference run used CPython 3.13 on Apple Silicon, CPU only. A full run reads **61.24 MiB** of selected public inputs and verifies 572 hashes. No full scan, GPU, cloud credentials or local server is needed. The download requires HTTPS byte-range requests to the public bucket. Use a new output directory on each run.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python test_rescan.py
python reproduce.py cache trial --fetch --render
```

Open `trial/review/index.html`. The other results are in `trial/`. Omit `--fetch` to work with a complete cache only. Omit `--render` to skip the HTML and PNGs. Local tests use the included evidence files without downloading anything. Compare the trial's metrics against [the release metrics](results/metrics.json). Floating-point operations can vary across machines.

The [methods](METHODS.md) describe the coarse alignment, match checks and deformation. The [evaluation plan](PLAN.md) records which measurements were made before the higher-resolution check. New code is [MIT licensed](LICENSE). The [scan-derived material](DATA.md) is attributed under CC BY-NC 4.0. The code, tests and write-up were developed with AI assistance.
