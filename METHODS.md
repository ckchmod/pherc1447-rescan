# Measuring the rescan transfer

## Scope

The output is a single coordinate transform for the whole-scroll CT pair in [DATA.md](DATA.md). The input reader, object manifest, voxel ratio, split, contrasts and examples are specific to this pair. A new scan would require a new experiment. The [existing registration pipeline](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/README.md) covers far more of the review process. This work supplies a candidate initial fit and transfer, with an automatic check and direct visual comparisons.

In the discussion below “old” means 116 keV and “new” means 99 keV. Matrices inside the numerical routines act on column vectors in Z, Y, X order. The file and command-line interface use X, Y, Z. A level-L coordinate u has level-zero centre (u + 0.5) × 2^L − 0.5 on each axis. Distances refer to Euclidean length in native new-scan voxels unless stated otherwise.

## Initial alignment

1. [Read](public_blocks.py) the two level 6 preview shards. Their combined payload is 2,054,567 bytes. Both contain the whole object at one sixty-fourth of the native linear sampling.
2. [Find](coarse.py) the largest connected component above 50 in each preview. Use every third foreground position to estimate the centroid and principal axes. Map the axes with the 8.640/8.139 spacing ratio. Try the four sign patterns that preserve handedness.
3. Rank the hypotheses by the fraction of sampled old foreground falling inside the new foreground. The best score was 98.41%, the second 70.75%. Stop on weak or ambiguous overlap. This check presumes two nearly complete scans, with a physically meaningful principal frame.
4. Normalize and clip intensities using the old and new interior distributions separately. Optimize the affine coefficients against 35,000 preview samples with progressively less Gaussian smoothing. Each weighted linearized step estimates a gain and intercept as nuisance terms. Only the coordinate update is applied. Local steps use trilinear interpolation.

## Sparse block selection

The [frozen plan](plan.json) lists two keys for each site. A key is [scan index, level, block Z, block Y, block X]. A block is 64 samples per side. [Selection](design.py) uses the preview transform and the interior of the original silhouette, before reading the high-resolution matches. Four exploratory sites are included in fitting. The others are chosen reproducibly for spread across the cross-section and twelve depth strata.

The 76 fit pairs use level 3, or 512 native voxels per side. Each of the 48 reserved pairs uses a level 1 block within a separate level 3 parent on each side. A test block spans 128 native voxels per side. The runner checks that neither scan reuses a fitting parent for a test block. All previews cover the whole scroll, so spatial separation applies to the detail blocks only.

## Measuring a correspondence

[Local matching](anchors.py) uses the same fixed preview transform for both sets. It never receives the 76-anchor affine or spline. For each pair it keeps the initial linear part fixed and estimates translation as follows.

- Clip CT values to 15–165. Subtract the Gaussian response at σ = 2.2 from that at σ = 0.45. Divide by a local root-mean-square estimate with a noise floor. Sigmas are in the selected level’s voxels.
- Transform the second block around its centre, then compute a linear cross-correlation with FFTs. Normalize the dot product by both signals’ energy over the overlap. Search ±10 samples at level 3 or ±18 at level 1 around the predicted integer displacement. The runner-up excludes a five-by-five-by-five neighbourhood of the peak.
- Use the common interior with a three-voxel margin. Refine the shift with robustly weighted image gradients and a fitted gain and intercept. Save the observation at the mean position of the sampled overlap. The final correlation uses the filtered intensities.
- Apply the confidence criteria in [PLAN.md](PLAN.md). All 76 anchors and all 48 checks passed. The median test match correlation was 0.927. This measures local match strength. It is distinct from the map prediction distances.

## Spatial correction

[Fit](spline.py) an affine least-squares map A from the 76 pairs. Use the project's three-dimensional thin-plate spline to represent the residual, with kernel −r and a polynomial term. With u = (p − centre) / scale, the forward mapping is

```text
q = A [p, 1] + [1, u] B − sum_i ||u − u_i|| W_i
```

The centre is the mean control position and the scale is the largest control radius. Seven interleaved folds of the 76 correspondences choose the smoothing parameter. The score is root mean squared distance after capping each observation at 10 voxels. Zero smoothing gave the lowest estimate, so this run interpolates the anchors. A tiny regularizer gave a similar score. Fitting residuals at the 76 sites provide no useful precision estimate.

Fit a second residual with the landmark sets exchanged, around the inverse affine. Export both to [the public schema](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/cores/transform_schema.json). The two maps compose to within 0.051 voxels per coordinate on the official 9³ inverse check grid. On an 11³ probe grid, the sampled Jacobian determinants ranged from 1.196 to 1.200 and the local stretch divided by the nominal spacing ratio ranged from 0.9983 to 1.0027. Positive samples do not rule out every fold. Round-trip agreement is a consistency check and cannot establish physical registration accuracy.

## Separate evaluation

The [test CSV](results/test.csv) includes both observed positions and every baseline. The [training CSV](results/train.csv) contains the fitting pairs. Summaries use all 48 reserved observations, with no rejection after scoring. The test locations are correlated within one scroll. The reference translations are measured automatically and have no expert validity labels. The sampling and review protocol differ from the organizers’ [human-reviewed scoring](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/scoring.py). An official pass is not claimed.

Three smaller [native regions](native.py) illustrate use on w058. Each view covers 256 × 160 pixels over five adjacent XY slices. The old CT is sampled on its native grid. The rescan is interpolated onto the same points, once with A alone and once with the full map. Pearson correlations are computed over all five slices, before contrast mapping. The viewer displays the old scan over 31–162 and both rescan variants over 17–162. Red uses the old scan, green the new scan and blue a mixture dominated by the new scan. Differences in energy or reconstruction can leave colour even with good geometry.

| View | Old XYZ centre | Affine correlation | Spline correlation |
| --- | --- | ---: | ---: |
| Thin sheet | 3597, 4094, 13451 | −0.054 | 0.924 |
| Air gap | 4656, 3713, 13626 | 0.452 | 0.960 |
| Folded edge | 3699, 4329, 12068 | 0.168 | 0.937 |

These are illustrative sites chosen for their geometry near the original report. They are outside the 48-site accuracy calculation. No local realignment was applied for display.

## Surface transfer and limits

[Transfer](transfer.py) evaluates the complete map in batches. Rows, columns and missing vertices are preserved. The nominal scale in grid cells per voxel is multiplied by 8.139/8.640 for the forward direction. Local stretch is not represented by a single scale. The program rejects coordinates outside either array. Its output is a new candidate. A mapping can look good on the test set and fail in peripheral regions, near damage, or outside the control hull.

The [official reader](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/cores/transform_io.py) validated the exported JSON. Its [deformation evaluator](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/cores/deformable.py) reproduced every valid vertex of the w058 output exactly after float32 rounding. Both checks used the pinned upstream commit named in [DATA.md](DATA.md). These software checks involved no review by the upstream team.
