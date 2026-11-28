"""Aggregate multi-seed results: mean ± sd tables, ensemble control and paired statistics.

Run from the project root (CPU only):
    python paper/experiments/aggregate.py
Writes outputs/summary/{runs.csv, table_mean_sd.csv, paired.csv, per_class.csv}.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from photovoltaic_xai import CLASS_NAMES
from photovoltaic_xai.metrics import compute_metrics, optimize_thresholds, paired_group_bootstrap
from photovoltaic_xai.preparation import load_preparation

ROOT = Path.cwd().resolve()
OUT = ROOT / "outputs" / "summary"
OUT.mkdir(parents=True, exist_ok=True)
prepared = load_preparation(ROOT)
test_groups = {r["id"]: r["group_id"] for r in prepared["records"] if r["split"] == "test"}


def summarize(metrics, **meta):
    o, ml = metrics["overall"], metrics["strata"]["multilabel"]
    row = dict(meta, mAP=100 * o["map"], F1_macro=100 * o["f1_macro"],
               F1_micro=100 * o["f1_micro"], subset_acc=100 * o["subset_accuracy"],
               multilabel_subset_acc=100 * ml["subset_accuracy"],
               healthy_FPR=100 * metrics["healthy"]["false_positive_rate_any_label"])
    for c in metrics["per_class"]:
        row[f"AP_{c['class']}"] = 100 * c["average_precision"]
        row[f"F1_{c['class']}"] = 100 * c["f1"]
    return row


def evaluate(val, test):
    """val/test: (labels, logits). Thresholds from validation F1, as in the thesis."""
    thr = optimize_thresholds(val[0], expit(val[1]))
    return thr, compute_metrics(test[0], expit(test[1]), thr, logits=test[1])


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


rows, preds = [], {}
# ------------------------------------------------------------- reference runs
for run_json in sorted((ROOT / "outputs/runs").glob("*/run.json")):
    run = json.loads(run_json.read_text())
    if run.get("status") != "complete":
        continue
    c = run["config"]
    key = (f"{c['model_name']}@{c['image_size']}", c["seed"])
    v, t = load_npz(run_json.parent / "val.npz"), load_npz(run_json.parent / "test.npz")
    preds[key] = (v, t)
    thr, m = evaluate((v["labels"], v["logits"]), (t["labels"], t["logits"]))
    rows.append(summarize(m, model=key[0], seed=key[1], params_M=run["parameters"] / 1e6,
                          best_epoch=run["best_epoch"],
                          train_min=run["training_cost"]["training_seconds"] / 60))

# ------------------------------------------------------------- variant runs
for run_json in sorted((ROOT / "outputs/variant").glob("s*/fusion_*/run.json")):
    run = json.loads(run_json.read_text())
    seed, name = run["seed"], run_json.parent.name.replace("fusion_", "variant_")
    v, t = load_npz(run_json.parent / "val.npz"), load_npz(run_json.parent / "test.npz")
    preds[(name, seed)] = (v, t)
    thr, m = evaluate((v["labels"], v["logits"]), (t["labels"], t["logits"]))
    rows.append(summarize(m, model=name, seed=seed, best_epoch=run["best_epoch"]))

# ------------------------------------------------------------- ensemble control (2 ConvNeXt)
cnx = sorted(s for (m, s) in preds if m == "convnext_tiny@512")
ens_pairs = list(zip(cnx, cnx[1:] + cnx[:1])) if len(cnx) > 1 else []  # (42,43),...,(46,42)
for a, b in ens_pairs:
    (va, ta), (vb, tb) = preds[("convnext_tiny@512", a)], preds[("convnext_tiny@512", b)]
    assert (va["ids"] == vb["ids"]).all() and (ta["ids"] == tb["ids"]).all()
    v = {"labels": va["labels"], "logits": (va["logits"] + vb["logits"]) / 2, "ids": va["ids"]}
    t = {"labels": ta["labels"], "logits": (ta["logits"] + tb["logits"]) / 2, "ids": ta["ids"]}
    preds[("ensemble2_convnext", a)] = (v, t)
    thr, m = evaluate((v["labels"], v["logits"]), (t["labels"], t["logits"]))
    rows.append(summarize(m, model="ensemble2_convnext", seed=a, partner_seed=b))

df = pd.DataFrame(rows)
df.to_csv(OUT / "runs.csv", index=False)
metric_cols = [c for c in df.columns if c not in {"model", "seed", "partner_seed"}]
agg = df.groupby("model")[metric_cols].agg(["mean", "std", "count"])
agg.to_csv(OUT / "table_mean_sd.csv")
main = ["mAP", "F1_macro", "multilabel_subset_acc", "healthy_FPR", "AP_crack", "AP_thick_line"]
pretty = df.groupby("model")[main].agg(lambda x: f"{x.mean():.2f} ± {x.std(ddof=1):.2f}"
                                        if len(x) > 1 else f"{x.mean():.2f}")
pretty["n_seeds"] = df.groupby("model").size()
print(pretty.to_string())

# ------------------------------------------------------------- paired comparisons
def paired(a_name, b_name, label):
    """a vs b on matching seeds: per-seed differences + t-test + group bootstrap per seed."""
    seeds = sorted(set(s for m, s in preds if m == a_name) & set(s for m, s in preds if m == b_name))
    out = []
    for s in seeds:
        (va, ta), (vb, tb) = preds[(a_name, s)], preds[(b_name, s)]
        thr_a, _ = evaluate((va["labels"], va["logits"]), (ta["labels"], ta["logits"]))
        thr_b, _ = evaluate((vb["labels"], vb["logits"]), (tb["labels"], tb["logits"]))
        groups = np.asarray([test_groups[i] for i in ta["ids"]])
        boot = paired_group_bootstrap(ta["labels"], groups, (ta["logits"], thr_a),
                                      (tb["logits"], thr_b), replicates=2000, seed=s)
        for r in boot:
            out.append(dict(r, comparison=label, seed=s))
    return out


pairs = []
for name in ("variant_trained_full", "variant_trained_noalign", "variant_trained_bce",
             "variant_imagenet_full"):
    pairs += paired(name, "convnext_tiny@512", f"{name} - convnext")
for other in ("swin_t@512", "efficientnet_b0@512"):
    pairs += paired("convnext_tiny@512", other, f"convnext - {other}")
pairs += paired("ensemble2_convnext", "convnext_tiny@512", "ensemble2 - convnext")
pairs += paired("variant_trained_full", "ensemble2_convnext", "variant_trained_full - ensemble2")
pairs += paired("variant_trained_full", "variant_imagenet_full", "variant_trained - variant_imagenet")
if pairs:
    pdf = pd.DataFrame(pairs)
    pdf.to_csv(OUT / "paired_bootstrap.csv", index=False)
    rows = []
    for (comp, metric), g in pdf.groupby(["comparison", "metric"]):
        d = g["difference_pp"].to_numpy()
        t = stats.ttest_1samp(d, 0) if len(d) > 1 else None
        rows.append({"comparison": comp, "metric": metric, "n_seeds": len(d),
                     "mean_diff_pp": d.mean(), "sd_pp": d.std(ddof=1) if len(d) > 1 else np.nan,
                     "seeds_positive": int((d > 0).sum()),
                     "t_p": t.pvalue if t is not None else np.nan,
                     "boot_ci_excl_0": int(((g.ci95_lower_pp > 0) | (g.ci95_upper_pp < 0)).sum())})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "paired_summary.csv", index=False)
    print(summ[summ.metric.isin(["map", "f1_macro", "multilabel_subset_accuracy"])].to_string())
