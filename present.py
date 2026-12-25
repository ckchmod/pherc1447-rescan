"""Build static figures and a portable offline comparison from measured CT data."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIEWS = (("thin", "Thin sheet"), ("gap", "Air gap"), ("lip", "Folded edge"))
CANVAS = "#102024"
INK = "#f4f1e7"
MUTED = "#b6c6c8"
TEAL = "#89e6d5"
RUST = "#ffab90"
HERE = Path(__file__).resolve().parent


def window(a, lo):
    return np.clip((a - lo) * (255.0 / (162 - lo)), 0.0, 255.0).round().astype("u1")


def overlay(source, target):
    mix = (source.astype(float) + target) * 0.5
    return np.stack([source, target, (target * 0.83 + mix * 0.17).astype("u1")], axis=-1)


def png(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", compress_level=6)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def cells(stacks, name, z):
    x, y, t = stacks[name]
    a, b, c = window(x[z], 31), window(y[z], 17), window(t[z], 17)
    return [a, b, c, overlay(a, b), overlay(a, c)]


def label(d, x, y, text, size, fill=INK, anchor="lt"):
    d.text((x, y), text, font=ImageFont.load_default(size=size), fill=fill, anchor=anchor)


def plate(out, stats, stacks):
    width = 1720
    img = Image.new("RGB", (width, 1240), CANVAS)
    d = ImageDraw.Draw(img)
    label(d, 45, 34, "P H E R C .   1 4 4 7     /     E S R F   G R E N O B L E", 19, TEAL)
    label(d, 45, 77, "Matching the same papyrus across scans", 44)
    label(
        d,
        45,
        145,
        "Warm edges come from the 2025 scan. Cyan comes from the 2026 scan. Where the structures coincide they look grey.",
        23,
        MUTED,
    )
    titles = [
        "116 keV reference",
        "99 keV mapped back",
        "Overlay   /   affine",
        "Overlay   /   spline",
    ]
    for j, title in enumerate(titles):
        label(d, 45 + j * 410, 209, title, 23, TEAL if j == 3 else INK)
    for j, (key, title) in enumerate(VIEWS):
        top = 254 + j * 302
        info = stats["example_CT"][key]
        a, _, c, u, v = cells(stacks, key, 2)
        for k, arr in enumerate([a, c, u, v]):
            p = Image.fromarray(arr).convert("RGB").resize((400, 250), Image.Resampling.BILINEAR)
            img.paste(p, (45 + k * 410, top))
        label(d, 45, top + 262, f"{title}    /    Z {info['old_xyz'][2]:,}", 20)
        label(d, 865, top + 262, f"Correlation     {info['ncc_affine']:.3f}", 20, MUTED)
        label(d, 1275, top + 262, f"Correlation     {info['ncc_warp']:.3f}", 20, TEAL)
    d.line((45, 1169, width - 45, 1169), fill="#425b60", width=1)
    label(
        d,
        45,
        1192,
        "XY width 2.21 mm. Scores use five consecutive slices. CT data from the Vesuvius Challenge and BNN, modified under CC BY-NC 4.0.",
        18,
        MUTED,
    )
    img.save(out / "sections.png")


def chart(out, errors):
    a = errors["affine"]
    b = errors["spline"]
    img = Image.new("RGB", (1520, 820), "#f8f6f0")
    d = ImageDraw.Draw(img)
    ink = "#15292d"
    muted = "#4c666a"
    below = "#007b6d"
    above = "#bf5033"
    label(d, 55, 40, "PHERC. 1447     /     HELD-OUT REGIONS", 20, below)
    label(d, 55, 88, "Distance to the local CT match", 42, ink)
    label(
        d,
        55,
        153,
        "Distance in voxels at 48 sites, ordered by affine error. Each voxel spans 8.139 micrometres.",
        23,
        muted,
    )
    ymax = 20

    def y(val):
        return 646 - 409 * val / ymax

    for line in [0, 5, 10, 15, 20]:
        yy = y(line)
        d.line([106, yy, 1462, yy], fill="#c1cdca", width=2 if line == 0 else 1)
        label(d, 84, yy, str(line), 19, muted, "rm")
    for k, i in enumerate(np.argsort(a)):
        x = 120 + k * 28.2
        d.line((x, y(a[i]), x, y(b[i])), fill="#b8c3c0", width=3)
        d.ellipse((x - 6, y(a[i]) - 6, x + 6, y(a[i]) + 6), fill=above)
        yy = y(b[i])
        d.polygon([(x, yy - 7), (x + 7, yy), (x, yy + 7), (x - 7, yy)], fill=below)
        label(d, x, 663, str(i + 1), 16, muted, "mt")
    label(d, 55, 663, "Site", 16, muted)
    d.ellipse((56, 733, 72, 749), fill=above)
    label(d, 88, 730, f"Affine median   {np.median(a):.2f} voxels", 24, above)
    d.polygon([(484, 730), (495, 741), (484, 752), (473, 741)], fill=below)
    label(d, 511, 730, f"Spline median   {np.median(b):.2f} voxels", 24, below)
    label(d, 1460, 731, f"Smaller with spline at {(b < a).sum()} of {len(b)} sites", 23, ink, "rt")
    img.save(out / "distances.png")


def present(out, stats, stacks, errors, hold):
    out.mkdir(parents=True, exist_ok=False)
    plate(out, stats, stacks)
    chart(out, errors)
    images = {}
    for name, title in VIEWS:
        images[name] = [[png(a) for a in cells(stacks, name, i)] for i in range(5)]
    rows = []
    for j, pos in enumerate(hold["point"]):
        rows.append(
            dict(
                site=j + 1,
                xyz=pos[::-1].round(2).tolist(),
                corr=float(hold["corr"][j]),
                ok=bool(hold["usable"][j]),
                **{k: float(v[j]) for k, v in errors.items()},
            )
        )
    from transfer import FILE

    record = json.loads((out.parent / FILE).read_text())
    data = {"rows": rows, "stats": stats, "images": images, "record": record}
    html = (HERE / "viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    (out / "index.html").write_text(html.replace("__MEASUREMENTS__", payload), encoding="utf-8")
