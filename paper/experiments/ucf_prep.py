"""Prepare UCF-EL-Defect (Fioresi et al., IEEE J. Photovolt. 2022) as an external EL dataset.

* Official train/test lists from the repository (training/train_images.csv, test_images.csv).
* Image-level labels from AnnotationsCombined.csv (VIA format):
    crack      <- Crack_Closed / Crack_Resistive / Crack_Isolated
    finger     <- Contact_FrontGridInterruption      (front-grid finger interruption)
    solderpad  <- Contact_NearSolderPad
    interconnect <- Interconnect_*
* Boxes: rectangles as given, polygons -> their bounding box (same box-union protocol as PVEL-AD).
* Leakage audit with the SAME detectors as PVEL-AD (SHA-256, pHash<=2 + 16x16 MAE<=8). Test images
  with an exact/near duplicate in the official train list are flagged (`leaked`) and excluded
  from the clean test set.
* Validation: 15 % of official train, multilabel-stratified over near-duplicate groups.

Records carry 6-slot PVEL labels (crack, finger, 0, 0, 0, 0) for zero-shot transfer and
4 UCF labels (`ucf_labels`) for fine-tuning. Run from the project root (CPU):
    python paper/experiments/ucf_prep.py
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from photovoltaic_xai.preparation import group_visual_candidates
from photovoltaic_xai.pvel_ad import _inspect_image

ROOT = Path.cwd().resolve()
UCF = ROOT / "data/ext/ucf"
UCF_CLASSES = ("crack", "finger", "solderpad", "interconnect")


def family(name):
    if not isinstance(name, str):
        return None
    if name.startswith("Crack"):
        return "crack"
    if name == "Contact_FrontGridInterruption":
        return "finger"
    if name == "Contact_NearSolderPad":
        return "solderpad"
    if name.startswith("Interconnect"):
        return "interconnect"
    return None


ann = pd.read_csv(UCF / "AnnotationsCombined.csv")
regions = defaultdict(list)
for row in ann.itertuples():
    try:
        attr = json.loads(row.region_attributes) if isinstance(row.region_attributes, str) else {}
        shape = json.loads(row.region_shape_attributes) if isinstance(
            row.region_shape_attributes, str) else {}
    except json.JSONDecodeError:
        continue
    fam = family(attr.get("Defect_Class"))
    if fam is None or not shape:
        continue
    if shape.get("name") == "rect":
        x0, y0 = shape["x"], shape["y"]
        x1, y1 = x0 + shape["width"], y0 + shape["height"]
    elif "all_points_x" in shape:
        x0, x1 = min(shape["all_points_x"]), max(shape["all_points_x"])
        y0, y1 = min(shape["all_points_y"]), max(shape["all_points_y"])
    else:
        continue
    regions[row.filename].append((fam, x0, y0, x1, y1))

inventory, meta = [], {}
for split, csv in (("train", "train_images.csv"), ("test", "test_images.csv")):
    names = pd.read_csv(UCF / "training" / csv)["imagename"]
    for name in names:
        path = UCF / "training/data" / split / "images" / name
        info = _inspect_image(path)
        fams = sorted({r[0] for r in regions.get(name, [])})
        boxes = []
        for fam, x0, y0, x1, y1 in regions.get(name, []):
            if fam not in ("crack", "finger"):
                continue  # only the two classes shared with PVEL-AD get spatial references
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            x1, y1 = min(info.width, int(round(x1))), min(info.height, int(round(y1)))
            if x1 > x0 and y1 > y0:
                boxes.append({"class_name": fam, "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1})
        rid = f"ucf_{info.sha256}"
        if rid in meta:  # exact duplicate file: keep first, record all origins
            meta[rid]["origin"].append(split)
            continue
        meta[rid] = {"origin": [split]}
        inventory.append({
            "id": rid, "sha256": info.sha256, "phash": info.phash, "thumbnail": info.thumbnail,
            "image_path": path.relative_to(ROOT).as_posix(), "width": info.width,
            "height": info.height, "name": name, "official_split": split,
            "ucf_labels": [int(c in fams) for c in UCF_CLASSES], "boxes": boxes,
        })
inventory = group_visual_candidates(inventory)
groups = defaultdict(list)
for im in inventory:
    groups[im["group_id"]].append(im)

records = []
for im in inventory:
    origin = meta[im["id"]]["origin"]
    leaked = im["official_split"] == "test" and (
        "train" in origin
        or any(m["official_split"] == "train" for m in groups[im["group_id"]] if m is not im))
    lab6 = [im["ucf_labels"][0], im["ucf_labels"][1], 0, 0, 0, 0]
    pos = {b["class_name"] for b in im["boxes"]}
    records.append({
        "id": im["id"], "sha256": im["sha256"], "image_path": im["image_path"],
        "width": im["width"], "height": im["height"], "name": im["name"],
        "group_id": im["group_id"], "official_split": im["official_split"], "leaked": leaked,
        "labels": lab6, "ucf_labels": im["ucf_labels"],
        "source": "positive" if any(lab6) else "good",
        "boxes": im["boxes"],
        # spatial reference only when every positive shared class has at least one box
        "localization_valid": pos == {c for c, y in zip(("crack", "finger"), lab6[:2]) if y},
    })

# validation: 15 % of official-train groups, stratified on the 4 UCF labels
train_recs = [r for r in records if r["official_split"] == "train"]
gkeys = sorted({r["group_id"] for r in train_recs})
gl = defaultdict(list)
for r in train_recs:
    gl[r["group_id"]].append(r["ucf_labels"])
Y = np.asarray([np.max(gl[k], axis=0) for k in gkeys])
splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
_, val_idx = next(splitter.split(np.zeros((len(gkeys), 1)), Y))
val_groups = {gkeys[i] for i in val_idx}
for r in records:
    if r["official_split"] == "test":
        r["split"] = "test"
    else:
        r["split"] = "val" if r["group_id"] in val_groups else "train"

pvel = json.loads((ROOT / "data/prepared/pvel6-eda-v1.json").read_text())
payload = {"dataset": "UCF-EL-Defect", "ucf_classes": list(UCF_CLASSES),
           "class_names": pvel["class_names"], "normalization": pvel["normalization"],
           "records": sorted(records, key=lambda r: (r["split"], r["id"]))}
payload["data_fingerprint"] = "ucf-" + str(len(records))
(ROOT / "data/prepared/ucf.json").write_text(json.dumps(payload))

stats = {
    "official_images": int(sum(len(v["origin"]) for v in meta.values())),
    "unique_images": len(records),
    "exact_duplicate_files": int(sum(len(v["origin"]) - 1 for v in meta.values())),
    "test_images_with_exact_or_near_duplicate_in_train": int(sum(r["leaked"] for r in records)),
    "splits": dict(Counter(r["split"] for r in records)),
    "label_support": {s: dict(zip(UCF_CLASSES, np.sum([r["ucf_labels"] for r in records
                                                       if r["split"] == s], axis=0).tolist()))
                      for s in ("train", "val", "test")},
    "test_localization_valid": int(sum(r["localization_valid"] and r["source"] == "positive"
                                       for r in records if r["split"] == "test")),
    "image_sizes": dict(Counter(f"{r['width']}x{r['height']}" for r in records).most_common(5)),
}
(ROOT / "outputs/prep/ucf_stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
