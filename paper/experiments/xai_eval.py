"""Statistics for the large-scale XAI evaluation (CPU).

Reads outputs/xai/<model>_s42/shard*.jsonl, keeps the image-label pairs present for every model
(paired design) and writes outputs/summary/xai_*.csv:
  xai_main.csv        per model x method: PG, corrected energy, deletion/insertion AUC gaps, 95% CI
                      (bootstrap over images, 2000 replicates)
  xai_per_class.csv   same by defect class
  xai_tests.csv       paired Wilcoxon signed-rank tests between models (Holm-corrected)
  xai_assoc.csv       Spearman correlation between plausibility and faithfulness across pairs
  xai_sanity.csv      Pearson similarity after re-initialising head / extractor
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sys

ROOT = Path.cwd().resolve()
XAI_DIR = sys.argv[1] if len(sys.argv) > 1 else "outputs/xai"
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "xai"
OUT = ROOT / "outputs/summary"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["efficientnet_b0", "convnext_tiny", "swin_t", "variant"]
METHODS = ["gradcam", "layercam"]
rows = []
for m in MODELS:
    for f in sorted((ROOT / XAI_DIR / f"{m}_s42").glob("shard*.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
df = pd.DataFrame(rows).drop(columns=[c for c in pd.DataFrame(rows).columns if c.endswith("_curve")])
counts = df.groupby("pair_index").model.nunique()
common = counts[counts == df.model.nunique()].index
df = df[df.pair_index.isin(common)].copy()
print(f"{len(common)} pairs common to {df.model.nunique()} models")

long = []
for m in METHODS:
    t = df[["pair_index", "id", "class", "model", "probability", "predicted_positive"]].copy()
    t["method"] = m
    t["PG"] = 100 * df[f"{m}_pointing_game"]
    t["E_corr"] = df[f"{m}_energy_corrected"]
    t["dDel_mean"] = df[f"{m}_del_mean_auc"] - df["random_del_mean_auc"]  # <0: faithful
    t["dDel_blur"] = df[f"{m}_del_blur_auc"] - df["random_del_blur_auc"]  # <0: faithful
    t["dIns_mean"] = df[f"{m}_ins_mean_auc"] - df["random_ins_mean_auc"]  # >0: faithful
    for scope in ("head", "backbone", "readouts", "encoders"):
        col = f"{m}_rand_{scope}_pearson"
        if col in df:
            t[f"rand_{scope}"] = df[col]
    long.append(t)
long = pd.concat(long, ignore_index=True)
long.to_csv(OUT / f"{PREFIX}_pairs.csv", index=False)
METRICS = ["PG", "E_corr", "dDel_mean", "dDel_blur", "dIns_mean"]


def boot_ci(frame, col, reps=2000, seed=0):
    """Mean and 95% CI resampling images (pairs of the same image move together)."""
    g = frame.groupby("id")[col].agg(["sum", "count"])
    g = g[g["count"] > 0]
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(g), size=(reps, len(g)))
    means = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), *np.quantile(means, [0.025, 0.975])


main = []
for (model, method), g in long.groupby(["model", "method"]):
    row = {"model": model, "method": method, "pairs": len(g)}
    for col in METRICS:
        sub = g.dropna(subset=[col])
        mean, lo, hi = boot_ci(sub, col)
        row[col] = mean
        row[f"{col}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
    main.append(row)
main = pd.DataFrame(main)
main.to_csv(OUT / f"{PREFIX}_main.csv", index=False)
print(main[["model", "method", "pairs"] + METRICS].round(4).to_string(index=False))

per_class = long.groupby(["model", "method", "class"])[METRICS].mean().reset_index()
per_class.to_csv(OUT / f"{PREFIX}_per_class.csv", index=False)

tests = []
for method in METHODS:
    w = long[long.method == method].pivot_table(index="pair_index", columns="model", values=METRICS)
    for col in METRICS:
        for a, b in combinations(MODELS, 2):
            pair = w[col][[a, b]].dropna()
            d = pair[a] - pair[b]
            p = stats.wilcoxon(d, zero_method="zsplit").pvalue if (d != 0).any() else 1.0
            tests.append({"method": method, "metric": col, "a": a, "b": b, "n": len(pair),
                          "mean_a": pair[a].mean(), "mean_b": pair[b].mean(),
                          "mean_diff": d.mean(), "p": p})
tests = pd.DataFrame(tests)
tests["p_holm"] = np.nan
for _, idx in tests.groupby(["method", "metric"]).groups.items():
    p = tests.loc[idx, "p"].to_numpy()
    order = np.argsort(p)
    adj = np.maximum.accumulate(np.minimum(1, p[order] * (len(p) - np.arange(len(p)))))
    tests.loc[np.asarray(idx)[order], "p_holm"] = adj
tests.to_csv(OUT / f"{PREFIX}_tests.csv", index=False)
print(tests[(tests.a == "convnext_tiny") | (tests.b == "variant")]
      .query("b == 'variant' and a == 'convnext_tiny'").round(4).to_string(index=False))

assoc = []
for (model, method), g in long.groupby(["model", "method"]):
    for plaus in ("PG", "E_corr"):
        for faith in ("dDel_mean", "dDel_blur", "dIns_mean"):
            sub = g[[plaus, faith]].dropna()
            r, p = stats.spearmanr(sub[plaus], sub[faith])
            assoc.append({"model": model, "method": method, "plausibility": plaus,
                          "faithfulness": faith, "n": len(sub), "spearman": r, "p": p})
assoc = pd.DataFrame(assoc)
assoc.to_csv(OUT / f"{PREFIX}_assoc.csv", index=False)
print(assoc.round(3).to_string(index=False))

san_cols = [c for c in long.columns if c.startswith("rand_")]
sanity = long.groupby(["model", "method"])[san_cols].agg(["mean", "count"])
sanity.to_csv(OUT / f"{PREFIX}_sanity.csv")
print(sanity.round(3).to_string())
