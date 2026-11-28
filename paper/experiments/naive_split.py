"""Leakage-prone control split: image-level 70/15/15 stratification that ignores visual groups.

Reuses the curated records of the group-aware preparation (same 33,659 images, labels and
normalisation); only the train/val/test assignment changes. Each test image is flagged as
`leaked` when another member of its near-duplicate group falls in the naive training split.

Run from the project root (CPU, ~1 min):
    python paper/experiments/naive_split.py
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from photovoltaic_xai.balance import build_balance_plan
from photovoltaic_xai.preparation import load_preparation

ROOT = Path.cwd().resolve()
prepared = load_preparation(ROOT)
records = [dict(r) for r in prepared["records"]]
labels = np.asarray([r["labels"] + [int(not any(r["labels"]))] for r in records], dtype=np.int8)
X = np.zeros((len(records), 1))
first = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train, held = next(first.split(X, labels))
second = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=43)
val, test = next(second.split(X[held], labels[held]))
split = np.empty(len(records), dtype=object)
split[train], split[held[val]], split[held[test]] = "train", "val", "test"
for r, s in zip(records, split):
    r["split"] = s

members = defaultdict(list)
for r in records:
    members[r["group_id"]].append(r)
for r in records:
    r["leaked"] = r["split"] != "train" and any(
        m["split"] == "train" for m in members[r["group_id"]] if m["id"] != r["id"]
    )
records.sort(key=lambda r: (r["split"], r["source"], r["id"]))
tr = [r for r in records if r["split"] == "train"]
plan = build_balance_plan([r["labels"] for r in tr], ids=[r["id"] for r in tr])
payload = {
    "protocol_id": "pvel6-naive-image-split",
    "class_names": prepared["class_names"],
    "seed": 42,
    "records": records,
    "normalization": prepared["normalization"],  # identical pixels statistics source
    "balance": plan.to_dict(),
}
payload["data_fingerprint"] = hashlib.sha256(
    json.dumps(payload, sort_keys=True).encode()
).hexdigest()
out = ROOT / "data/prepared/pvel6-naive.json"
out.write_text(json.dumps(payload))
stats = {
    s: {
        "images": sum(r["split"] == s for r in records),
        "leaked": sum(r["split"] == s and r["leaked"] for r in records),
    }
    for s in ("train", "val", "test")
}
per_class = {
    c: int(sum(r["leaked"] and r["labels"][i] for r in records if r["split"] == "test"))
    for i, c in enumerate(prepared["class_names"])
}
print(json.dumps({"splits": stats, "leaked_test_per_class": per_class}, indent=1))
(ROOT / "outputs/prep/naive_split_stats.json").write_text(
    json.dumps({"splits": stats, "leaked_test_per_class": per_class}, indent=1)
)
