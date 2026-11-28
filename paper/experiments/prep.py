"""Reproduce notebook 01 (data preparation) and quantify leakage in the official PVEL-AD split.

Run from the project root (the folder that holds pyproject.toml):
    python paper/experiments/prep.py
"""

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from photovoltaic_xai import CLASS_NAMES, PROTOCOL_ID, SPLIT_SEED
from photovoltaic_xai.balance import build_balance_plan
from photovoltaic_xai.dataset import compute_normalization
from photovoltaic_xai.preparation import (
    build_splits,
    deduplicate_sources,
    group_visual_candidates,
    save_preparation,
    select_records,
)
from photovoltaic_xai.pvel_ad import DEFAULT_DATASET_DIR, read_sources

ROOT = Path.cwd().resolve()
assert (ROOT / "pyproject.toml").is_file(), "run from the project root"
OUT = ROOT / "outputs" / "prep"
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED_FINGERPRINT = "2f14794ccc41d8c422b984419118468c9c15db85194a658389de2465e4b99903"


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


log("reading sources")
sources = read_sources(ROOT, dataset_dir=DEFAULT_DATASET_DIR)
log(len(sources), "source files", Counter(s["origin"] for s in sources))
inventory = deduplicate_sources(sources)
inventory = group_visual_candidates(inventory)
log(len(inventory), "unique images")

# Inventory without thumbnails, for the leakage analysis and later reuse.
light = [
    {k: v for k, v in image.items() if k not in {"thumbnail", "boxes"}} | {"n_boxes": len(image["boxes"])}
    for image in inventory
]
(OUT / "inventory.json").write_text(json.dumps(light))

selected, selection = select_records(inventory)
log(len(selected), "selected,", len(selection["excluded_ids"]), "excluded")
records = build_splits(selected)
splits = {name: [r for r in records if r["split"] == name] for name in ("train", "val", "test")}
support = {
    name: np.sum([r["labels"] for r in images], axis=0).tolist() for name, images in splits.items()
}
log("split sizes", {k: len(v) for k, v in splits.items()})
log("support", support)

log("normalization")
normalization = compute_normalization(splits["train"], ROOT, image_size=512)
log(normalization)
train = splits["train"]
plan = build_balance_plan([r["labels"] for r in train], ids=[r["id"] for r in train])
payload = {
    "protocol_id": PROTOCOL_ID,
    "class_names": list(CLASS_NAMES),
    "seed": SPLIT_SEED,
    "records": records,
    "normalization": normalization,
    "balance": plan.to_dict(),
    "selection": selection,
}
path = save_preparation(payload, ROOT)
fingerprint = payload["data_fingerprint"]
log("saved", path.relative_to(ROOT), fingerprint)
log("MATCHES TFM" if fingerprint == EXPECTED_FINGERPRINT else "FINGERPRINT DIFFERS FROM TFM")

# ---------------------------------------------------------------- leakage in the official split
# Each unique image keeps the list of official folders where a byte-identical copy appears.
leak = {}
cross_exact = [im for im in inventory if {"old_trainval", "old_test"} <= set(im["origin"])]
leak["unique_images_with_copy_in_both_official_trainval_and_test"] = len(cross_exact)
leak["exact_cross_with_label_conflict"] = sum(im["label_conflict"] for im in cross_exact)

groups = defaultdict(list)
for im in inventory:
    groups[im["group_id"]].append(im)
origin_of = lambda im: set(im["origin"]) & {"old_trainval", "old_test", "good"}  # noqa: E731
test_imgs = [im for im in inventory if "old_test" in im["origin"]]
leaked_test = []
for im in test_imgs:
    members = groups[im["group_id"]]
    exact = "old_trainval" in im["origin"]
    near = any("old_trainval" in m["origin"] for m in members if m["id"] != im["id"])
    if exact or near:
        leaked_test.append({"id": im["id"], "exact": exact, "near": near and not exact,
                            "labels": im["source_labels"]})
leak["official_test_unique_images"] = len(test_imgs)
leak["official_test_images_with_exact_or_near_duplicate_in_trainval"] = len(leaked_test)
leak["of_which_exact"] = sum(x["exact"] for x in leaked_test)
leak["of_which_near_only"] = sum(x["near"] for x in leaked_test)
leak["leaked_test_label_counts"] = Counter(
    lab for x in leaked_test for lab in (x["labels"] or ["good"])
)
dup_within = Counter(len(s) for s in [im["origin"] for im in inventory])
leak["origin_multiplicity"] = {str(k): v for k, v in dup_within.items()}
raw_counts = Counter(s["origin"] for s in sources)
leak["source_files_per_origin"] = dict(raw_counts)
sha_count = Counter(s["sha256"] for s in sources)
leak["source_files_that_are_exact_copies"] = sum(c - 1 for c in sha_count.values() if c > 1)
(OUT / "leakage.json").write_text(json.dumps(leak, indent=2, default=list))
(OUT / "leaked_test_ids.json").write_text(json.dumps(leaked_test))
log("LEAKAGE", json.dumps(leak, indent=1, default=list))
sys.exit(0 if fingerprint == EXPECTED_FINGERPRINT else 3)
