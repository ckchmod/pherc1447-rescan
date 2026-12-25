"""Sparse reader for these two public, sharded, VC-Delta3D volumes only.

Range checks, CRC-32C and a pinned SHA-256 manifest guard against truncated
or changed data. The only writes are to the chosen local cache.
"""

import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import google_crc32c as crc
import numpy as np
from vc_delta3d import Delta3D

HERE = Path(__file__).resolve().parent
CATALOG = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/"
MESH = "segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz/"
MANIFEST = {}
for row in (HERE / "inputs.sha256").read_text().splitlines():
    digest, key = row.split("  ", 1)
    MANIFEST[key] = digest


def check(path, data):
    path = Path(path)
    key = (
        path.parent.name + "/" + path.name
        if path.parent.name in {"headers", "cells"}
        else path.name
    )
    if hashlib.sha256(data).hexdigest() != MANIFEST.get(key):
        raise ValueError("Public input differs from manifest: " + key)
    return data


def verify_all(root):
    for name in MANIFEST:
        path = Path(root) / name
        check(path, path.read_bytes())
    return sum((Path(root) / key).stat().st_size for key in MANIFEST)


HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/"
SOURCES = (
    "20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
    "20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
)


def index(raw, shape=(16, 16, 16)):
    n = int(np.prod(shape)) * 16
    if len(raw) < n + 4 or crc.value(raw[-n - 4 : -4]) != int.from_bytes(raw[-4:], "little"):
        raise ValueError("Bad shard index")
    return np.frombuffer(raw[-n - 4 : -4], dtype="<u8").reshape((*shape, 2))


def get(src, dest, byte_range, limit, download):
    dest = Path(dest)
    if dest.exists():
        return check(dest, dest.read_bytes())
    if not download:
        raise FileNotFoundError(dest)
    if not src.startswith(CATALOG) or ".." in src:
        raise ValueError(src)
    req = urllib.request.Request(src)
    if byte_range:
        req.add_header("Range", "bytes=" + byte_range)
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=25) as f:
                if byte_range and f.status != 206:
                    raise ValueError("Byte range ignored")
                data = f.read(limit + 1)
                if not (0 < len(data) <= limit):
                    raise ValueError("Bad size")
                if byte_range:
                    ct = f.headers.get("Content-Range", "")
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", ct)
                    if not m:
                        raise ValueError(ct)
                    lo, hi, n = map(int, m.groups())
                    want = byte_range if byte_range[0] != "-" else f"{n + int(byte_range)}-{n - 1}"
                    if want != f"{lo}-{hi}" or hi - lo + 1 != limit or len(data) != limit:
                        raise ValueError((ct, byte_range))
                size = f.headers.get("Content-Length")
                if size and int(size) != len(data):
                    raise ValueError("incomplete object")
            break
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code not in (408, 429):
                raise
            if i == 3:
                raise
        except (TimeoutError, OSError):
            if i == 3:
                raise
        time.sleep(2**i + random.random())
    check(dest, data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return data


def chunks(root, keys, download=False):
    """Duplicate requests for an index are folded into one job."""
    keys = sorted(set(keys))
    mapping = {}
    todo = {}
    for i, l, z, y, x in keys:
        meta = json.loads((Path(root) / f"meta{i}-{l}.json").read_bytes())
        if meta["data_type"] != "uint8" or meta["codecs"][0]["name"] != "sharding_indexed":
            raise ValueError("Unexpected encoding")
        dim = np.array(meta["chunk_grid"]["configuration"]["chunk_shape"])
        shape = tuple(dim // 64)
        ijk = np.array([z, y, x])
        global_key = ijk // shape
        local_key = tuple(ijk % shape)
        group = "/".join(map(str, global_key))
        url = HOST + SOURCES[i] + f"/{l}/c/" + group
        name = f"{i}_{l}_" + group.replace("/", "-")
        idxpath = Path(root) / "headers" / (name + ".ix")
        todo[url] = idxpath, shape
        mapping[i, l, z, y, x] = url, local_key

    def header(url):
        path, shape = todo[url]
        n = 16 * int(np.prod(shape)) + 4
        raw = get(url, path, "-" + str(n), n, download)
        if len(raw) != n:
            raise ValueError(path)
        return url, index(raw, shape)

    with ThreadPoolExecutor(4) as ex:
        headers = dict(ex.map(header, todo))

    def fetch(key):
        url, ij = mapping[key]
        off, n = map(int, headers[url][ij])
        if off == 2**64 - 1:
            raise ValueError(f"No CT data for {key}")
        if not (0 < n <= 512 * 1024 and 0 <= off < 2**31):
            raise ValueError((off, n))
        fn = "-".join(map(str, key)) + ".vc"
        path = Path(root) / "cells" / fn
        raw = get(url, path, f"{off}-{off + n - 1}", n, download)
        if len(raw) != n:
            raise ValueError(fn)
        block = np.frombuffer(Delta3D().decode(raw), dtype=np.uint8).reshape(64, 64, 64)
        return key, block

    with ThreadPoolExecutor(4) as ex:
        return dict(ex.map(fetch, keys))


def decode(raw, sh):
    idx = index(raw)
    codec = Delta3D(predictor="fast")
    g = np.zeros(sh, np.uint8)
    for ijk in np.ndindex(*(np.ceil(np.array(sh) / 64).astype(int))):
        off, n = map(int, idx[ijk])
        if off == 2**64 - 1:
            continue
        if not (0 < n <= 2**20 and 0 <= off <= len(raw) - 65540 - n):
            raise ValueError("Out of range")
        box = tuple(slice(q * 64, q * 64 + 64) for q in ijk)
        target = g[box]
        d = np.frombuffer(codec.decode(raw[off : off + n]), np.uint8).reshape(64, 64, 64)
        target[:] = d[tuple(slice(0, int(q)) for q in target.shape)]
    return g


def previews(root, download):
    out = []
    for i in [0, 1]:
        group = HOST + SOURCES[i] + "/"
        for l in (0, 1, 3, 6):
            get(group + f"{l}/zarr.json", root / f"meta{i}-{l}.json", None, 65536, download)
        info = json.loads((root / f"meta{i}-6.json").read_bytes())
        raw = get(group + "6/c/0/0/0", root / f"l6-{i}.bin", None, 2**24, download)
        out.append(decode(raw, info["shape"]))
    return out


def seed(root, output, download):
    output.mkdir(parents=True, exist_ok=False)
    for key in ("x.tif", "y.tif", "z.tif", "meta.json"):
        data = get(CATALOG + MESH + key, root / ("w058-" + key), None, 1024 * 1024, download)
        (output / key).write_bytes(data)
