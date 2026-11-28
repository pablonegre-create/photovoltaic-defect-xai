"""Quantify metric inflation caused by near-duplicate leakage (CPU).

For models trained on the naive image-level split, compare test metrics on all naive-test images,
on the clean subset (no group member in train) and on the leaked subset. Group-split ConvNeXt
results are listed alongside as the leakage-free reference.

Run from the project root:  python paper/experiments/leak_eval.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from photovoltaic_xai.metrics import compute_metrics, optimize_thresholds

ROOT = Path.cwd().resolve()
naive = json.loads((ROOT / "data/prepared/pvel6-naive.json").read_text())
leaked = {r["id"]: r["leaked"] for r in naive["records"] if r["split"] == "test"}
rows = []


def metrics(labels, logits, thr):
    m = compute_metrics(labels, expit(logits), thr, logits=logits)
    return {"mAP": 100 * m["overall"]["map"], "F1_macro": 100 * m["overall"]["f1_macro"],
            **{f"AP_{c['class']}": 100 * c["average_precision"] for c in m["per_class"]}}


for run_json in sorted((ROOT / "outputs/runs_naive").glob("*/run.json")):
    run = json.loads(run_json.read_text())
    if run.get("status") != "complete":
        continue
    v, t = (np.load(run_json.parent / f"{s}.npz") for s in ("val", "test"))
    thr = optimize_thresholds(v["labels"], expit(v["logits"]))
    mask = np.asarray([leaked[i] for i in t["ids"]])
    for subset, sel in (("naive_test_all", np.ones_like(mask)), ("naive_test_clean", ~mask),
                        ("naive_test_leaked", mask)):
        rows.append({"split": "naive", "subset": subset, "seed": run["config"]["seed"],
                     "n": int(sel.sum()), **metrics(t["labels"][sel], t["logits"][sel], thr)})
for run_json in sorted((ROOT / "outputs/runs").glob("convnext_tiny_r512_s*/run.json")):
    run = json.loads(run_json.read_text())
    v, t = (np.load(run_json.parent / f"{s}.npz") for s in ("val", "test"))
    thr = optimize_thresholds(v["labels"], expit(v["logits"]))
    rows.append({"split": "group", "subset": "group_test", "seed": run["config"]["seed"],
                 "n": len(t["labels"]), **metrics(t["labels"], t["logits"], thr)})
df = pd.DataFrame(rows)
out = ROOT / "outputs/summary"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "leakage_inflation_runs.csv", index=False)
cols = [c for c in df.columns if c not in {"split", "subset", "seed"}]
summary = df.groupby(["split", "subset"])[cols].agg(["mean", "std"])
summary.to_csv(out / "leakage_inflation.csv")
print(df.groupby(["split", "subset"])[["n", "mAP", "F1_macro", "AP_short_circuit", "AP_crack"]]
      .agg(lambda x: f"{x.mean():.2f} ± {x.std(ddof=1):.2f}").to_string())
