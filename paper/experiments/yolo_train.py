"""Detection baseline (Ultralytics YOLO11s) turned into an image-level multilabel classifier.

The detector is trained on the boxes of the group-aware training split. The image-level score of a
class is the maximum confidence among its detections (0 if none). Outputs follow the layout of
paper/experiments/train_ref.py (run.json, val.npz, test.npz with `logits`), so paper/experiments/aggregate.py includes it.

Run from the project root with the YOLO venv:  .venv-yolo/bin/python paper/experiments/yolo_train.py --seed 42
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--weights", default=".tools/yolo_weights/yolo11s.pt")
args = ap.parse_args()
ROOT = Path.cwd().resolve()
data = ROOT / "outputs/yolo_data"
tag = f"yolo11s_r{args.imgsz}_s{args.seed}"
out = ROOT / "outputs/runs" / tag
out.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
model = YOLO(str(ROOT / args.weights))
results = model.train(data=str(data / "data.yaml"), imgsz=args.imgsz, epochs=args.epochs,
                      batch=32, seed=args.seed, deterministic=True, workers=10, patience=10,
                      project=str(ROOT / "outputs/yolo_train"), name=tag, exist_ok=True,
                      plots=False, verbose=False)
train_seconds = time.perf_counter() - t0
best_path = ROOT / "outputs/yolo_train" / tag / "weights/best.pt"
best = YOLO(str(best_path))
lists = json.loads((data / "eval_lists.json").read_text())
eps = 1e-6
for split in ("val", "test"):
    items = lists[split]
    scores = np.zeros((len(items), 6), np.float32)
    for start in range(0, len(items), 64):
        chunk = items[start:start + 64]
        preds = best.predict([it["path"] for it in chunk], imgsz=args.imgsz, conf=0.001,
                             iou=0.6, max_det=300, verbose=False, stream=False)
        for j, p in enumerate(preds):
            cls = p.boxes.cls.cpu().numpy().astype(int)
            conf = p.boxes.conf.cpu().numpy()
            for c, s in zip(cls, conf):
                scores[start + j, c] = max(scores[start + j, c], s)
    s = np.clip(scores, eps, 1 - eps)
    np.savez_compressed(out / f"{split}.npz", ids=np.asarray([it["id"] for it in items]),
                        labels=np.asarray([it["labels"] for it in items], np.float32),
                        logits=np.log(s / (1 - s)), scores=scores)
    print(split, "scored", len(items), flush=True)
csv = ROOT / "outputs/yolo_train" / tag / "results.csv"
best_epoch = None
if csv.exists():
    import pandas as pd

    r = pd.read_csv(csv)
    r.columns = [c.strip() for c in r.columns]
    fit = 0.1 * r["metrics/mAP50(B)"] + 0.9 * r["metrics/mAP50-95(B)"]
    best_epoch = int(r.loc[fit.idxmax(), "epoch"])
run = {"status": "complete", "parameters": sum(p.numel() for p in best.model.parameters()),
       "best_epoch": best_epoch,
       "config": {"model_name": "yolo11s", "image_size": args.imgsz, "seed": args.seed,
                  "epochs": args.epochs},
       "training_cost": {"training_seconds": train_seconds}}
(out / "run.json").write_text(json.dumps(run, indent=2))
print("DONE", tag, flush=True)
