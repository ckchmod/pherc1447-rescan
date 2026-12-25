# December rescan of PHerc. 1447 · evaluation plan

The training set has 76 pairs of 64³ CT blocks taken at level 3, including four pilot sites. The test set has 48 pairs at level 1. They lie in different level 3 blocks in both scans. Each split spans 12 bins along Z. Four pilot sites were selected by hand. The remaining sites were picked from the old scan's preview with a fixed seed. The two level 6 previews are used throughout for initialization, including where they cover test locations.

The fixed [block list](plan.json) has SHA-256 `76b58e7d67f25bfa774a19ebbd03e4efd1053a205f4bacf17f949804bbe645de`. The list was written first. This plan was recorded after fitting with the 76 pairs, before retrieving the 48 higher-resolution pairs.

1. Start with the largest component, align its principal axes and apply the physical spacing ratio. Resolve orientation by overlap. Optimize an affine transform on the coarse previews.
2. Estimate a local translation for each training pair around that affine using normalized high-pass CT, masked cross-correlation and robust subvoxel refinement. Fit a new affine to the 76 correspondences and a smooth residual field using the project’s 3D thin-plate spline convention.
3. Select smoothing by seven folds within the training set using a capped root mean square distance, capped at 10 native voxels per observation. Interpolation (zero smoothing) won among eight settings. Freeze this selection before the test.
4. Measure test translations from the coarse preview transform with a search radius of 18 level 1 voxels, independently of both fitted maps. Flag boundary peaks, normalized peaks of at most 0.40, advantage over the runner-up of at most 0.06, final correlation below 0.60 or a terminal step of at least 0.2. Count and show every case, including flags.
5. Report Euclidean distances in native 99 keV voxels (8.139 µm) at the centre of each matched overlap. Report median, 90th percentile, maximum and count above five. Compare orientation plus scale, the preview fit, the 76-site affine and the full map.

All reference shifts are automatic CT matches. No model labels, manual correspondences, official review or claims of ground truth. The separate test uses the same matching procedure at four times the linear resolution. Its estimates can still share systematic errors with the fit.
