"""Graphical abstract (>= 1328 x 531 px, readable at 13 x 5 cm). Writes paper/figures/out/graphical_abstract.{png,pdf}."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from style import AQUA, BLUE, NEUTRAL, ORANGE, TEXT, TEXT2, apply_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # repository root
PAPER = ROOT / "paper"
S = PAPER / "results" / "summary"
OUT = PAPER / "figures" / "out"
OUT.mkdir(parents=True, exist_ok=True)
apply_style()
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8})

fig = plt.figure(figsize=(10.4, 4.0))
fig.text(0.5, 0.955, "Leakage, seed variance and explanation faithfulness in photovoltaic EL defect "
         "classification", ha="center", fontsize=12.5, weight="bold", color=TEXT)
gs = fig.add_gridspec(1, 3, left=0.135, right=0.985, top=0.74, bottom=0.40, wspace=0.62)
heads = ["1  Leakage in public EL benchmarks", "2  Multi-seed benchmark, paired tests",
         "3  Plausible is not faithful"]
xs = [0.05, 0.385, 0.715]
for x, h in zip(xs, heads):
    fig.text(x - 0.04, 0.84, h, fontsize=10.5, weight="bold", color=TEXT)

# ---------------- panel 1
a = fig.add_subplot(gs[0])
lf = pd.read_csv(S / "leakage_fair_runs.csv")
rows = [("PVEL-AD test images\nwith a train duplicate", 4.9, ORANGE),
        ("UCF-EL test images\nwith a train duplicate", 3.8, ORANGE)]
for i, (lab, v, c) in enumerate(rows):
    a.barh(1 - i, v, color=c, height=0.55)
    a.text(v + 0.15, 1 - i, f"{v:.1f}%", va="center", fontsize=9, weight="bold")
a.set_yticks([1, 0], [r[0] for r in rows])
a.set_xlim(0, 7)
a.set_xticks([0, 2, 4, 6])
a.set_xlabel("Share of official test set (%)")
cl = lf[(lf["class"] == "crack") & (lf.subset == "clean")].recall.mean()
lk = lf[(lf["class"] == "crack") & (lf.subset == "leaked")].recall.mean()
fig.text(0.01, 0.165, f"Memorisation: crack recall {lk:.1f}% on leaked\nvs {cl:.1f}% on clean "
         "test images", fontsize=9, color=TEXT)

# ---------------- panel 2
b = fig.add_subplot(gs[1])
runs = pd.read_csv(S / "runs.csv")
sel = [("convnext_tiny@512", "ConvNeXt-T", BLUE, "o"),
       ("variant_trained_full", "Box-supervised\nvariant", AQUA, "s"),
       ("ensemble2_convnext", "2×ConvNeXt-T\nensemble", ORANGE, "D")]
for i, (m, lab, c, mk) in enumerate(sel):
    v = runs[runs.model == m].mAP.values
    y = len(sel) - 1 - i
    b.scatter(v, [y] * len(v), color=c, marker=mk, s=30, zorder=3, edgecolor="white", lw=0.5)
    b.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=TEXT2, lw=1.5)
b.set_yticks(range(len(sel)), [s[1] for s in sel][::-1])
b.set_xlabel("Test mAP (%), 5 seeds")
b.set_xlim(96.45, 97.3)
b.grid(axis="x")
b.set_axisbelow(True)
fig.text(0.345, 0.15, "Variant vs its backbone: +0.14 pp (n.s.)\nSame-size ensemble: "
         "97.10 mAP,\n2.1× faster than the variant", fontsize=9, color=TEXT)

# ---------------- panel 3
c = fig.add_subplot(gs[2])
xm = pd.read_csv(S / "xai_main.csv")
for _, r in xm[xm.model.isin(["convnext_tiny", "variant"])].iterrows():
    col, mk = (BLUE, "o") if r.model == "convnext_tiny" else (AQUA, "s")
    hollow = r.method == "layercam"
    c.scatter(r.PG, -r.dDel_mean, marker=mk, s=60, facecolor="white" if hollow else col,
              edgecolor=col, lw=1.6, zorder=3)
g = xm.set_index(["model", "method"])
c.annotate("", xy=(g.loc[("variant", "gradcam"), "PG"], -g.loc[("variant", "gradcam"), "dDel_mean"]),
           xytext=(g.loc[("convnext_tiny", "gradcam"), "PG"],
                   -g.loc[("convnext_tiny", "gradcam"), "dDel_mean"]),
           arrowprops=dict(arrowstyle="->", color=TEXT2, lw=1.2))
c.text(47, 0.19, "ConvNeXt-T", color=BLUE, fontsize=8.5, weight="bold")
c.text(63, 0.087, "Variant", color="#127a55", fontsize=8.5, weight="bold")
c.set_xlabel("Plausibility: Pointing Game (%)")
c.set_ylabel("Faithfulness (deletion)")
c.set_xlim(44, 76)
c.set_ylim(0.07, 0.215)
c.grid(True)
c.set_axisbelow(True)
fig.text(0.675, 0.15, "Better localisation, lower faithfulness\n1,615 test pairs; filled = Grad-CAM,\n"
         "hollow = Layer-CAM", fontsize=9, color=TEXT)
fig.add_artist(plt.Line2D([0.02, 0.98], [0.075, 0.075], color=NEUTRAL, lw=0.6))
fig.text(0.5, 0.025, "Recommendations: group-aware splits  ·  ≥5 seeds with paired tests  ·  "
         "capacity-matched controls  ·  faithfulness and sanity checks for saliency maps",
         ha="center", fontsize=9, color=TEXT2, style="italic")
fig.savefig(OUT / "graphical_abstract.png", dpi=300, bbox_inches=None)
fig.savefig(PAPER / "figures" / "out" / "graphical_abstract_preview.png", dpi=110, bbox_inches=None)
print(fig.get_size_inches() * 300)
