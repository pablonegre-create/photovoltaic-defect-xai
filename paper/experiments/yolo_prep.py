"""Build a YOLO-format view of the SAME group-aware split (CPU, symlinks only, no image copies).

Detector training uses images with reliable boxes plus healthy images (empty label files);
positive images whose duplicate copies disagree on boxes are left out of detector training
(they would otherwise act as false negatives). Image-level evaluation later runs on ALL
val/test images. Run from the project root (main venv):  python paper/experiments/yolo_prep.py
"""

import json
from pathlib import Path

from photovoltaic_xai import CLASS_NAMES
from photovoltaic_xai.preparation import load_preparation

ROOT = Path.cwd().resolve()
OUT = ROOT / "outputs/yolo_data"
prepared = load_preparation(ROOT)
index = {name: i for i, name in enumerate(CLASS_NAMES)}
lists = {}
for split in ("train", "val", "test"):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    recs = [r for r in prepared["records"] if r["split"] == split]
    all_paths, train_paths = [], []
    for r in recs:
        link = OUT / "images" / split / f"{r['id']}.jpg"
        if not link.exists():
            link.symlink_to(ROOT / r["image_path"])
        all_paths.append({"id": r["id"], "path": str(link), "labels": r["labels"]})
        if r["source"] == "positive" and not r["localization_valid"]:
            continue  # unreliable boxes: not used to fit the detector
        lines = []
        for b in r["boxes"]:
            w, h = r["width"], r["height"]
            cx, cy = (b["xmin"] + b["xmax"]) / 2 / w, (b["ymin"] + b["ymax"]) / 2 / h
            bw, bh = (b["xmax"] - b["xmin"]) / w, (b["ymax"] - b["ymin"]) / h
            lines.append(f"{index[b['class_name']]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (OUT / "labels" / split / f"{r['id']}.txt").write_text("\n".join(lines))
        train_paths.append(str(link))
    (OUT / f"{split}_fit.txt").write_text("\n".join(train_paths) + "\n")
    lists[split] = all_paths
    print(split, "all:", len(all_paths), "used for detector fitting:", len(train_paths))
(OUT / "eval_lists.json").write_text(json.dumps(lists))
(OUT / "data.yaml").write_text(
    f"path: {OUT}\ntrain: train_fit.txt\nval: val_fit.txt\ntest: test_fit.txt\n"
    f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES))
)
