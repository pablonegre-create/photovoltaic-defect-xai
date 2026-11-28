"""Figure: PVEL-AD class examples with boxes and leakage examples (local, CPU).

Reads data/raw/pvel_ad/EL2021 (or raw.zip) and data/prepared/pvel6-naive.json.
Writes paper/figures/out/fig_dataset.pdf and figuras/cache_hashes.json (SHA-256 -> zip path, labels).
Run from the project folder:  python paper/figures/fig_data.py
"""

import hashlib
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from style import BOX, apply_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # repository root
PAPER = ROOT / "paper"
OUT = PAPER / "figures" / "out"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / "outputs" / "figure_cache_hashes.json"
SIX = ["crack", "finger", "black_core", "thick_line", "short_circuit", "horizontal_dislocation"]
PRETTY = {"crack": "Crack", "finger": "Finger interruption", "black_core": "Black core",
          "thick_line": "Thick line", "short_circuit": "Short circuit",
          "horizontal_dislocation": "Horizontal dislocation", "star_crack": "Star crack"}

class RawSource:
    """Read the PVEL-AD release either from raw.zip or from the extracted data/raw folder."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.zip = zipfile.ZipFile(self.folder.parent.parent / "raw.zip") if not (
            self.folder / "pvel_ad").exists() else None

    def namelist(self):
        if self.zip:
            return self.zip.namelist()
        return [p.relative_to(self.folder).as_posix() for p in (self.folder / "pvel_ad").rglob("*")]

    def read(self, name):
        return self.zip.read(name) if self.zip else (self.folder / name).read_bytes()

    def exists(self, name):
        return name in self.zip.NameToInfo if self.zip else (self.folder / name).exists()


z = RawSource(ROOT / "data/raw")


def parse(xml_name):
    root = ET.fromstring(z.read(xml_name))
    boxes = []
    for o in root.findall("object"):
        b = o.find("bndbox")
        boxes.append((o.findtext("name"), *(int(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return boxes


if CACHE.exists():
    info = json.loads(CACHE.read_text())
else:
    info = {}
    for name in z.namelist():
        if not name.endswith(".jpg"):
            continue
        part = name.split("/")[2] if "/othertypes/" not in name else "good"
        if "/meterial/" in name:
            continue
        sha = hashlib.sha256(z.read(name)).hexdigest()
        boxes = []
        if part in ("trainval", "test"):
            xml = name.replace("JPEGImages", "Annotations").replace(".jpg", ".xml")
            boxes = parse(xml) if z.exists(xml) else []
        info.setdefault(sha, []).append({"path": name, "part": part, "boxes": boxes})
    CACHE.write_text(json.dumps(info))
print("unique hashes", len(info))


def load(path, size=None):
    im = Image.open(io.BytesIO(z.read(path))).convert("L")
    return np.asarray(im)


def draw(ax, rec, title, classes=None, color=BOX):
    img = load(rec["path"])
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    for c, x0, y0, x1, y1 in rec["boxes"]:
        if classes is None or c in classes:
            ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.0,
                                            ec=color))
    ax.set_title(title, fontsize=7.5, pad=3)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------ class examples
rng = np.random.default_rng(7)
examples = {}
for c in SIX:
    cands = []
    for sha, recs in info.items():
        if len(recs) != 1:
            continue
        r = recs[0]
        names = {b[0] for b in r["boxes"]}
        if names == {c} and len(r["boxes"]) <= 3 and r["path"].endswith(".jpg"):
            area = sum((b[3] - b[1]) * (b[4] - b[2]) for b in r["boxes"]) / 1024 ** 2
            cands.append((area, sha))
    cands.sort()
    lo, hi = int(0.35 * len(cands)), int(0.65 * len(cands))  # typical, not extreme, box sizes
    examples[c] = cands[lo + int(rng.integers(max(1, hi - lo)))][1]
good = sorted(s for s, r in info.items() if len(r) == 1 and r[0]["part"] == "good")
examples["healthy"] = good[int(rng.integers(len(good)))]

# ------------------------------------------------------------------ leakage examples
# (1) exact copy in official trainval and test with different label sets
conflict = []
for sha, recs in info.items():
    parts = {r["part"] for r in recs}
    if {"trainval", "test"} <= parts:
        tv = next(r for r in recs if r["part"] == "trainval")
        te = next(r for r in recs if r["part"] == "test")
        a, b = {x[0] for x in tv["boxes"]}, {x[0] for x in te["boxes"]}
        if a != b and a and b:
            conflict.append((sha, tv, te, a, b))
print("exact cross copies with different label sets:", len(conflict))
conflict.sort(key=lambda t: (len(t[3] ^ t[4]), t[0]))
_, ex_tv, ex_te, ex_a, ex_b = conflict[0]

# (2) near duplicate (different bytes) of the naive image-level split: test image + train partner
naive = json.loads((ROOT / "data/prepared/pvel6-naive.json").read_text())
flags = {r["id"]: (r["split"], r["leaked"], r["group_id"]) for r in naive["records"]}
groups = defaultdict(list)
for k, (split, leaked, gid) in flags.items():
    groups[gid].append((k, split, leaked))
near = []
for gid, mem in groups.items():
    te = [m for m in mem if m[1] == "test" and m[2]]
    tr = [m for m in mem if m[1] == "train"]
    if te and tr and gid.startswith("perceptual_"):
        a, b = te[0][0][4:], tr[0][0][4:]
        if a in info and b in info and a != b:
            ra, rb = info[a][0], info[b][0]
            la, lb = {x[0] for x in ra["boxes"]}, {x[0] for x in rb["boxes"]}
            if la and la == lb and la <= {"crack", "finger"}:
                near.append((gid, rb, ra))
print("near-duplicate train/test pairs with crack/finger:", len(near))
near.sort(key=lambda t: t[0])
_, nd_tr, nd_te = near[len(near) // 3]

# ------------------------------------------------------------------ figure
apply_style()
fig = plt.figure(figsize=(7.2, 3.55))
top = fig.add_gridspec(1, 7, left=0.005, right=0.995, top=0.90, bottom=0.53, wspace=0.05)
order = SIX + ["healthy"]
for i, c in enumerate(order):
    ax = fig.add_subplot(top[0, i])
    rec = info[examples[c]][0]
    draw(ax, rec, PRETTY.get(c, "Healthy (no label)").replace("Horizontal dislocation", "Horizontal\ndislocation").replace("Finger interruption", "Finger\ninterruption"))
fig.text(0.005, 0.975, "(a) Defect categories used in this study (official boxes)", fontsize=8,
         weight="bold")

bot = fig.add_gridspec(1, 5, left=0.005, right=0.995, top=0.40, bottom=0.0, wspace=0.05)
lab = lambda s: ", ".join(x.replace("_", " ") for x in sorted(s))  # noqa: E731
draw(fig.add_subplot(bot[0, 0]), ex_tv, f"Official trainval\nlabel: {lab(ex_a)}")
draw(fig.add_subplot(bot[0, 1]), ex_te, f"Official test\nlabels: {lab(ex_b)}")
a_img, b_img = load(nd_tr["path"]).astype(float), load(nd_te["path"]).astype(float)
draw(fig.add_subplot(bot[0, 2]), nd_tr, "Training image\n(image-level split)")
draw(fig.add_subplot(bot[0, 3]), nd_te, "Test image\n(near duplicate)")
ax = fig.add_subplot(bot[0, 4])
if a_img.shape == b_img.shape:
    ax.imshow(np.abs(a_img - b_img), cmap="magma", vmin=0, vmax=64)
ax.set_title("Absolute difference\n(0–64 grey levels)", fontsize=7.5, pad=3)
ax.set_xticks([]), ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
fig.text(0.005, 0.49, "(b) Exact copy with conflicting labels", fontsize=8, weight="bold")
fig.text(0.405, 0.49, "(c) Near-duplicate pair split across training and test", fontsize=8,
         weight="bold")
fig.savefig(OUT / "fig_dataset.pdf", dpi=300)
fig.savefig(PAPER / "figures" / "out" / "fig_dataset_preview.png", dpi=110)
print("examples:", {k: info[v][0]["path"] for k, v in examples.items()})
print("exact:", ex_tv["path"], ex_te["path"], ex_a, ex_b)
print("near:", nd_tr["path"], nd_te["path"])
