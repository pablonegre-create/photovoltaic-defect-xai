"""Prevalence-independent leakage analysis for the naive (image-level) split (CPU).

Subset mAP/AP are not comparable between leaked and clean test images (AP depends on positive
prevalence and is set to 0 for classes absent from a subset). Instead, per class and against the
SAME negatives: AUROC and recall at the validation-F1 threshold for leaked vs clean positives, and
the observed miss rate on leaked positives vs the miss rate expected from clean per-class behaviour
under the leaked class composition.

Inputs: outputs/runs_naive/convnext_tiny_r512_s{42,43,44}/{val,test}.npz, data/prepared/pvel6-naive.json
Run from the repository root:  python paper/experiments/leak_fair.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

C = ["crack", "finger", "black_core", "thick_line", "short_circuit", "horizontal_dislocation"]
ROOT = Path.cwd().resolve()
OUT = ROOT / "outputs/summary"
OUT.mkdir(parents=True, exist_ok=True)
naive = json.loads((ROOT / "data/prepared/pvel6-naive.json").read_text())
leaked_of = {r["id"]: bool(r["leaked"]) for r in naive["records"]}
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
grid = np.linspace(0.05, 0.95, 19)
rows = []
for s in (42, 43, 44):
    run = ROOT / f"outputs/runs_naive/convnext_tiny_r512_s{s}"
    t, v = np.load(run / "test.npz"), np.load(run / "val.npz")
    y, lg = t["labels"].astype(bool), t["logits"]
    leak = np.array([leaked_of[i] for i in t["ids"]])
    vy, vp = v["labels"].astype(bool), sig(v["logits"])
    thr = np.array([grid[np.argmax([f1_score(vy[:, c], vp[:, c] >= g) for g in grid])]
                    for c in range(6)])
    pred = sig(lg) >= thr
    exp_fn = obs_fn = npos = 0
    for c in range(6):
        pl, pc, neg = y[:, c] & leak, y[:, c] & ~leak, ~y[:, c]
        if pl.sum() == 0:
            continue
        exp_fn += (~pred[pc, c]).mean() * pl.sum()
        obs_fn += (~pred[pl, c]).sum()
        npos += pl.sum()
        for sub, p in (("leaked", pl), ("clean", pc)):
            sel = p | neg
            rows.append({"seed": s, "class": C[c], "subset": sub, "n_pos": int(p.sum()),
                         "AUROC": 100 * roc_auc_score(y[sel, c], lg[sel, c]),
                         "recall": 100 * pred[p, c].mean()})
    rows.append({"seed": s, "class": "ALL", "subset": "leaked", "n_pos": int(npos),
                 "FNR_observed": 100 * obs_fn / npos, "FNR_expected_clean": 100 * exp_fn / npos})
df = pd.DataFrame(rows)
df.to_csv(OUT / "leakage_fair_runs.csv", index=False)
summary = df.groupby(["class", "subset"]).agg(["mean", "std"]).drop(columns="seed")
summary.to_csv(OUT / "leakage_fair.csv")
print(summary.round(2).to_string())
