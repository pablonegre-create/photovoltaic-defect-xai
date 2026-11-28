"""Qualitative CAM figure from outputs/xai_examples (made by paper/experiments/xai_examples.py). Writes paper/figures/out/fig_cams.pdf.

Each row is one test image-label pair; columns are the input with the class boxes and the
Grad-CAM / Layer-CAM maps of the four seed-42 models. Under each map: Pointing Game hit and
deletion dAUC (mean replacement) for that pair, from paper/results/summary/xai_pairs.csv.
Run:  python paper/figures/fig_cams.py [pair_index ...]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import cm  # noqa: E402
from scipy import ndimage  # noqa: E402

from style import BOX, TEXT, TEXT2, apply_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # repository root
PAPER = ROOT / "paper"
CAMS = ROOT / "outputs" / "xai_examples"
OUT = PAPER / "figures" / "out"
OUT.mkdir(parents=True, exist_ok=True)
ROWS = [int(a) for a in sys.argv[1:]] or [1221, 156, 42, 18]
COLS = [("convnext_tiny", "gradcam", "ConvNeXt-T\nGrad-CAM"), ("convnext_tiny", "layercam", "ConvNeXt-T\nLayer-CAM"),
        ("variant", "gradcam", "Variant\nGrad-CAM"), ("variant", "layercam", "Variant\nLayer-CAM"),
        ("swin_t", "gradcam", "Swin-T\nGrad-CAM"), ("swin_t", "layercam", "Swin-T\nLayer-CAM"),
        ("efficientnet_b0", "gradcam", "EfficientNet-B0\nGrad-CAM"),
        ("efficientnet_b0", "layercam", "EfficientNet-B0\nLayer-CAM")]
PRETTY = {"crack": "Crack", "finger": "Finger\ninterruption", "thick_line": "Thick line",
          "horizontal_dislocation": "Horizontal\ndislocation", "black_core": "Black core",
          "short_circuit": "Short circuit"}
apply_style()
pairs = pd.read_csv(PAPER / "results/summary/xai_pairs.csv").set_index(["pair_index", "model", "method"])
cmap = matplotlib.colormaps["inferno"]


def outline(ax, box):
    edge = box & ~ndimage.binary_erosion(box, iterations=3)
    rgba = np.zeros((*box.shape, 4))
    rgba[edge] = matplotlib.colors.to_rgba(BOX)
    ax.imshow(rgba, interpolation="nearest")


fig, axes = plt.subplots(len(ROWS), 1 + len(COLS), figsize=(7.2, 1.02 * len(ROWS) + 0.45),
                         gridspec_kw=dict(wspace=0.04, hspace=0.42))
for i, k in enumerate(ROWS):
    d = np.load(CAMS / f"{k}.npz")
    meta = pd.read_json(CAMS / f"{k}.json", typ="series")
    img = d["image"].astype(float) * d["std"][0] + d["mean"][0]
    img = np.clip(img, 0, 1)
    valid, box = d["valid"].astype(bool), d["box"].astype(bool)
    ax = axes[i, 0]
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    outline(ax, box)
    ax.set_ylabel(PRETTY[meta["class"]], fontsize=7, color=TEXT)
    for j, (m, meth, title) in enumerate(COLS, start=1):
        ax = axes[i, j]
        s = d[f"{m}_{meth}"].astype(float) * valid
        s = s / s.max() if s.max() > 0 else s
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        rgba = cmap(s)
        rgba[..., 3] = 0.75 * s ** 0.8
        ax.imshow(rgba)
        outline(ax, box)
        r = pairs.loc[(k, m, meth)]
        hit = "hit" if r.PG >= 50 else "miss"
        ax.set_xlabel(f"{hit} · {r.dDel_mean:+.2f}".replace("-", "−"), fontsize=6, color=TEXT2, labelpad=1.5)
        if i == 0:
            ax.set_title(title, fontsize=5.9, pad=3)
    if i == 0:
        axes[i, 0].set_title("Input and\nclass boxes", fontsize=6.3, pad=3)
for ax in axes.flat:
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.savefig(OUT / "fig_cams.pdf", dpi=300)
fig.savefig(PAPER / "figures" / "out" / "fig_cams_preview.png", dpi=140)
print("rows", ROWS)
