"""Summarise UCF-EL fine-tuning: mean ± sd per (model, init, fraction) and PVEL-vs-ImageNet init.

Run from the project root (CPU):  python paper/experiments/ucf_eval.py
"""

import json
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path.cwd().resolve()
rows = [json.loads(p.read_text()) for p in sorted((ROOT / "outputs/ucf_ft").glob("*/run.json"))]
df = pd.DataFrame(rows).drop(columns=["history", "thresholds"])
out = ROOT / "outputs/summary"
df.to_csv(out / "ucf_finetune_runs.csv", index=False)
cols = ["test_mAP4", "test_mAP2", "test_F1_macro4", "AP_crack", "AP_finger", "AP_solderpad",
        "AP_interconnect"]
table = df.groupby(["model", "fraction", "init"])[cols].agg(
    lambda x: f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else f"{x.mean():.2f}")
table["n"] = df.groupby(["model", "fraction", "init"]).size()
table.to_csv(out / "ucf_finetune_table.csv")
print(table.to_string())
tests = []
for (model, frac), g in df.groupby(["model", "fraction"]):
    w = g.pivot_table(index="seed", columns="init", values=cols)
    for c in cols:
        if ("pvel" not in w[c]) or ("imagenet" not in w[c]):
            continue
        d = (w[c]["pvel"] - w[c]["imagenet"]).dropna()
        p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else float("nan")
        tests.append({"model": model, "fraction": frac, "metric": c, "n": len(d),
                      "pvel_minus_imagenet": d.mean(), "sd": d.std(ddof=1), "p": p})
tests = pd.DataFrame(tests)
tests.to_csv(out / "ucf_finetune_init_tests.csv", index=False)
print(tests[tests.metric.isin(["test_mAP4", "test_mAP2"])].round(4).to_string(index=False))
