"""Result figures from paper/results/summary (CPU).

Writes paper/figures/out/: fig_leakage.pdf, fig_benchmark.pdf, fig_xai.pdf and PNG previews.
Also prints the numbers quoted in the text (paired CIs, association ranges).
Run:  python paper/figures/fig_results.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

from style import (AQUA, GREEN, MAGENTA, MODEL, NEUTRAL, ORANGE, TEXT2, BLUE, YELLOW,  # noqa: E402
                   apply_style)

ROOT = Path(__file__).resolve().parents[2]  # repository root
PAPER = ROOT / "paper"
S = PAPER / "results" / "summary"
OUT = PAPER / "figures" / "out"
OUT.mkdir(parents=True, exist_ok=True)
PREV = PAPER / "figures" / "out"
apply_style()


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(PREV / f"{name}_preview.png", dpi=130)
    plt.close(fig)


# =============================================================== leakage / memorisation
lf = pd.read_csv(S / "leakage_fair_runs.csv")
cls = ["crack", "thick_line", "finger", "black_core", "short_circuit"]
names = {"crack": "Crack", "thick_line": "Thick line", "finger": "Finger", "black_core": "Black core",
         "short_circuit": "Short circuit"}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.25), gridspec_kw={"width_ratios": [3.0, 1.2],
                                                                      "wspace": 0.55})
ylabels = []
for i, c in enumerate(cls):
    y = len(cls) - 1 - i
    r = {s: lf[(lf["class"] == c) & (lf.subset == s)] for s in ("clean", "leaked")}
    mc, sc = r["clean"].recall.mean(), r["clean"].recall.std()
    ml, sl = r["leaked"].recall.mean(), r["leaked"].recall.std()
    a.plot([mc, ml], [y, y], color=NEUTRAL, lw=1.2, zorder=1)
    a.errorbar(mc, y, xerr=sc, fmt="o", ms=6, mfc="white", mec=BLUE, ecolor=BLUE, mew=1.4,
               elinewidth=0.8, capsize=0, zorder=3)
    a.errorbar(ml, y, xerr=sl, fmt="o", ms=6, color=ORANGE, mec="white", mew=0.8,
               elinewidth=0.8, capsize=0, zorder=3)
    nl, nc = int(r["leaked"].n_pos.iloc[0]), int(r["clean"].n_pos.iloc[0])
    ylabels.append((y, f"{names[c]} ({nl} / {nc})"))
a.set_yticks([t[0] for t in ylabels], [t[1] for t in ylabels])
a.set_xlim(74, 101.5)
a.set_xlabel("Recall at the validation-F1 threshold (%)")
a.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.4, ms=6,
                         label="Clean test positives"),
                  Line2D([], [], marker="o", ls="", color=ORANGE, ms=6,
                         label="Leaked test positives (near duplicate in training)")],
         loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.2)
a.set_title("(a) Per-class recall, ConvNeXt-T, image-level split", loc="left", pad=16)
a.grid(axis="x")
a.set_axisbelow(True)
allr = lf[lf["class"] == "ALL"]
obs, exp_ = allr.FNR_observed, allr.FNR_expected_clean
bars = b.bar([0, 1], [exp_.mean(), obs.mean()], yerr=[exp_.std(), obs.std()], width=0.6,
             color=[BLUE, ORANGE], error_kw=dict(lw=0.8, ecolor=TEXT2), capsize=0)
for x, v, e in zip([0, 1], [exp_.mean(), obs.mean()], [exp_.std(), obs.std()]):
    b.text(x, v + e + 0.15, f"{v:.2f}%", ha="center", fontsize=7)
b.set_xticks([0, 1], ["Expected\n(clean behaviour)", "Observed\n(leaked)"])
b.set_ylabel("Miss rate on leaked positives (%)")
b.set_ylim(0, 5)
b.set_title("(b) Missed positives", loc="left", pad=16)
fig.subplots_adjust(right=0.98)
save(fig, "fig_leakage")
print("FNR expected %.2f±%.2f observed %.2f±%.2f" % (exp_.mean(), exp_.std(), obs.mean(), obs.std()))

# =============================================================== benchmark (5 seeds)
runs = pd.read_csv(S / "runs.csv")
rows = [  # (runs.csv model, label, colour, marker, hollow)
    ("efficientnet_b0@512", "EfficientNet-B0", YELLOW, "^", False),
    ("swin_t@512", "Swin-T", MAGENTA, "v", False),
    ("convnext_tiny@512", "ConvNeXt-T", BLUE, "o", False),
    ("variant_trained_full", "Variant (box-trained regional enc.)", AQUA, "s", False),
    ("variant_imagenet_full", "Variant (ImageNet regional enc.)", AQUA, "s", True),
    ("ensemble2_convnext", "2×ConvNeXt-T ensemble", ORANGE, "D", False),
    ("yolo11s@640", "YOLO11s detector (1 seed)", GREEN, "P", False),
]
fig = plt.figure(figsize=(7.2, 4.0))
gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.62, wspace=0.10, left=0.25,
                      right=0.99, top=0.95, bottom=0.11)
a = fig.add_subplot(gs[0, :])
rng = np.random.default_rng(0)
for i, (m, lab, col, mk, hollow) in enumerate(rows):
    y = len(rows) - 1 - i
    v = runs[runs.model == m].mAP.values
    jit = rng.uniform(-0.13, 0.13, len(v)) if len(v) > 1 else np.zeros(1)
    a.scatter(v, y + jit, s=24, marker=mk, facecolor="white" if hollow else col, edgecolor=col,
              lw=1.1 if hollow else 0.6, zorder=3)
    if len(v) > 1:
        a.plot([v.mean()] * 2, [y - 0.34, y + 0.34], color=TEXT2, lw=1.4, zorder=2)
        a.text(97.33, y, f"{v.mean():.2f} ± {v.std(ddof=1):.2f}", va="center", fontsize=6.8,
               color=TEXT2)
    else:
        a.text(97.33, y, f"{v[0]:.2f}", va="center", fontsize=6.8, color=TEXT2)
a.set_yticks(range(len(rows)), [r[1] for r in rows][::-1])
a.set_xlabel("Test mAP (%), group-aware split")
a.set_title("(a) Test mAP of each training seed (vertical bar = mean; right: mean ± sd)", loc="left")
a.grid(axis="x")
a.set_axisbelow(True)
a.set_xlim(95.6, 97.6)


def per_seed(m):
    return runs[runs.model == m].set_index("seed")


comps = [  # label, a-model, b-model
    ("Variant − ConvNeXt-T", "variant_trained_full", "convnext_tiny@512"),
    ("Ensemble − ConvNeXt-T", "ensemble2_convnext", "convnext_tiny@512"),
    ("Variant − ensemble", "variant_trained_full", "ensemble2_convnext"),
    ("Box-trained − ImageNet regional enc.", "variant_trained_full", "variant_imagenet_full"),
]
metrics = [("mAP", "ΔmAP (pp)"), ("multilabel_subset_acc", "ΔExact match, multi-defect (pp)"),
           ("healthy_FPR", "ΔFalse alarms on healthy (pp)")]
paired = {}
for j, (met, xl) in enumerate(metrics):
    ax = fig.add_subplot(gs[1, j])
    for i, (lab, ma, mb) in enumerate(comps):
        y = len(comps) - 1 - i
        d = (per_seed(ma)[met] - per_seed(mb)[met]).dropna().values
        mean, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        h = stats.t.ppf(0.975, len(d) - 1) * se
        p = stats.ttest_1samp(d, 0).pvalue
        paired[(lab, met)] = (mean, mean - h, mean + h, p, int((d > 0).sum()))
        sig = p < 0.05
        ax.errorbar(mean, y, xerr=h, fmt="o", ms=4.5, color=ORANGE if sig else TEXT2,
                    mfc=ORANGE if sig else "white", elinewidth=0.9, capsize=0, zorder=3)
    ax.axvline(0, color=NEUTRAL, lw=0.7, ls="--", zorder=1)
    ax.set_yticks(range(len(comps)), [c[0] for c in comps][::-1] if j == 0 else [])
    ax.set_ylim(-0.6, len(comps) - 0.4)
    ax.set_xlabel(xl)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    if j == 0:
        ax.set_title("(b) Paired differences over the five seeds: mean ± 95% CI; filled = p < 0.05 (paired t-test)", loc="left")
for k, v in paired.items():
    print("PAIRED", k, "mean %.3f CI [%.3f, %.3f] p=%.3f pos=%d" % v)
save(fig, "fig_benchmark")

# =============================================================== XAI
def parse_ci(s):
    lo, hi = s.strip("[]").split(",")
    return float(lo), float(hi)


def xai_panel(ax, df, title):
    for _, r in df.iterrows():
        lab, col, mk = MODEL[r.model]
        hollow = r.method == "layercam"
        plo, phi = parse_ci(r.PG_ci)
        dlo, dhi = parse_ci(r.dDel_mean_ci)
        y, ylo, yhi = -r.dDel_mean, -dhi, -dlo
        ax.errorbar(r.PG, y, xerr=[[r.PG - plo], [phi - r.PG]], yerr=[[y - ylo], [yhi - y]],
                    fmt=mk, ms=6, mfc="white" if hollow else col, mec=col, mew=1.2,
                    ecolor=col, elinewidth=0.7, capsize=0, zorder=3)
    ax.axhline(0, color=NEUTRAL, lw=0.7, ls="--", zorder=1)
    ax.text(57, 0.012, "random-order baseline", fontsize=6.2,
            color=TEXT2, va="bottom")
    ax.set_xlabel("Plausibility: Pointing Game (%)")
    ax.set_title(title, loc="left")
    ax.grid(True)
    ax.set_axisbelow(True)


xm = pd.read_csv(S / "xai_main.csv")
xu = pd.read_csv(S / "xai_ucf_main.csv")
fig = plt.figure(figsize=(7.2, 2.55))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1], wspace=0.38, left=0.07, right=0.99,
                      top=0.80, bottom=0.17)
a = fig.add_subplot(gs[0])
xai_panel(a, xm, "(a) PVEL-AD test (1,615 pairs)")
a.set_ylabel("Faithfulness: −ΔAUC deletion\n(mean replacement)")
b = fig.add_subplot(gs[1], sharey=a)
xai_panel(b, xu, "(b) UCF-EL, zero-shot (600 pairs)")
a.set_xlim(30, 82), b.set_xlim(30, 82)
a.set_ylim(-0.32, 0.25)


def sanity(path):
    t = pd.read_csv(path, header=[0, 1], index_col=[0, 1])
    out = {}
    for (m, meth), r in t.iterrows():
        if m == "variant":
            out[(m, meth)] = (r[("rand_readouts", "mean")], r[("rand_encoders", "mean")])
        else:
            out[(m, meth)] = (r[("rand_head", "mean")], r[("rand_backbone", "mean")])
    return out


sp = sanity(S / "xai_sanity.csv")
c = fig.add_subplot(gs[2])
order = ["efficientnet_b0", "swin_t", "convnext_tiny", "variant"]
for i, m in enumerate(order):
    lab, col, mk = MODEL[m]
    y = len(order) - 1 - i
    for meth, dy in (("gradcam", 0.13), ("layercam", -0.13)):
        h, bb = sp[(m, meth)]
        c.plot([bb, h], [y + dy] * 2, color=col, lw=1.0, alpha=0.6, zorder=2)
        c.scatter(h, y + dy, marker=mk, s=30, facecolor="white" if meth == "layercam" else col,
                  edgecolor=col, lw=1.2, zorder=3)
        c.scatter(bb, y + dy, marker="|", s=40, color=TEXT2, lw=1.0, zorder=3)
c.set_yticks(range(len(order)), [MODEL[m][0].replace("Global–regional variant", "Variant")
                                 for m in order][::-1])
c.axvline(0, color=NEUTRAL, lw=0.7, ls="--")
c.set_xlim(-0.1, 1.0)
c.set_xlabel("Pearson r with the original map")
c.set_title("(c) Randomisation sanity check", loc="left")
c.grid(axis="x")
c.set_axisbelow(True)
handles = [Line2D([], [], marker=MODEL[m][2], ls="", color=MODEL[m][1], ms=5.5, label=MODEL[m][0])
           for m in ["convnext_tiny", "variant", "efficientnet_b0", "swin_t"]]
handles += [Line2D([], [], marker="o", ls="", color=TEXT2, ms=5.5, label="Grad-CAM (filled)"),
            Line2D([], [], marker="o", ls="", mfc="white", mec=TEXT2, ms=5.5,
                   label="Layer-CAM (hollow)"),
            Line2D([], [], marker="|", ls="", color=TEXT2, ms=7,
                   label="(c) | = feature extractor randomised, marker = head randomised")]
fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02),
           columnspacing=1.0, handletextpad=0.3)
save(fig, "fig_xai")

# association range (pair level, within model and method)
for f in ("xai_assoc.csv", "xai_ucf_assoc.csv"):
    asc = pd.read_csv(S / f)
    sig = asc[asc.p < 0.05]
    print(f, "rho range %.2f..%.2f; significant %d/%d, of which positive %d" % (
        asc.spearman.min(), asc.spearman.max(), len(sig), len(asc), (sig.spearman > 0).sum()))
