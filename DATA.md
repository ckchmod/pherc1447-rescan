# Source data and reuse

The [Vesuvius Challenge catalogue for PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447) credits the Biblioteca Nazionale di Napoli “Vittorio Emanuele III”, Officina dei Papiri Ercolanesi. Both CT scans were made at ESRF Grenoble. The catalogue specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Please retain attribution and respect the noncommercial terms for data and derivatives. The institutions have not endorsed these changes.

The [MIT license](LICENSE) covers the new code, original prose and HTML template. It does not change the data license. The coordinate transform, derived correspondence tables and grid, CT imagery and embedded example data are supplied as modified research outputs under CC BY-NC 4.0.

## Inputs

| Role | Scan | Volume | Energy and sampling |
| --- | --- | --- | --- |
| Moving, May 2025 | 20250509011039 | 20250521151220 | 116 keV, 8.640 µm |
| Fixed, December 2026 | 20261205165557 | 20261223111419 | 99 keV, 8.139 µm |

The [public source bucket](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/) contains the sharded VC-Delta3D OME-Zarr data. This experiment uses the following two representations under `PHerc1447/volumes/`.

- `20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr`
- `20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr`

The source mesh is `PHerc1447/segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz/`. It is the public trace as supplied. The example moves it into the new frame without changing its intended shape or manually repairing any part of it. Thanks to [mrluker’s issue](https://github.com/ScrollPrize/villa/issues/3076) for the example near the void.

## Reproduction and provenance

The [December catalogue](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) returned the sample’s `volume_transforms` field as null on 25 December 2026 UTC. This is an observation of the public index. No claim of priority is made.

[public_blocks.py](public_blocks.py) records the exact object paths. [inputs.sha256](inputs.sha256) fixes 572 input files totalling 64,216,552 bytes. These are eight array descriptions, two preview shards, 195 shard index ranges, 363 compressed block ranges and four mesh files. Each block name is scan-level-Z-Y-X. Scan 0 is May 2025 and scan 1 is December 2026. Range indexes are CRC-32C checked. Each fetched input is hash checked before use. An updated public object may require a new manifest and a new validation.

The official [registration project](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/README.md) and its [schema](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/cores/transform_schema.json) define the file conventions. The reader comparison used ScrollPrize/villa at `54e1f07ad8097953035351f4b1db834ee1d59c99`. The upstream code is not bundled. The trial implements registration and the file format independently. The [TIFXYZ format](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/tifxyz_format.md) specifies the scale and missing-point conventions.

The full experiment used the public CT values and the mesh. No detector outputs, ink masks, putative letters or training labels were used. AI assisted with implementation, interpretation, testing and documentation.
