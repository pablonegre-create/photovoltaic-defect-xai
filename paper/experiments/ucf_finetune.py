"""Fine-tune on UCF-EL-Defect (4 labels: crack, finger, solderpad, interconnect).

Compares initialisation from ImageNet with initialisation from the PVEL-AD model of the same
seed (backbone transferred, new 4-output head), using 100 % or a stratified fraction of the UCF
training split. Same optimiser, augmentation and 512-px letterbox input as the PVEL-AD protocol.
Selection by validation mAP; thresholds by validation F1; evaluation on the CLEAN test set.

Run from the project root (GPU):
    python paper/experiments/ucf_finetune.py --model convnext_tiny --init pvel --fraction 0.1 --seed 42
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from photovoltaic_xai.dataset import PairedELTransform, PVELADDataset
from photovoltaic_xai.models import (
    parameter_groups,
    recalibrate_batchnorm,
    seed_everything,
    warmup_cosine,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archs import build_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--init", choices=["imagenet", "pvel"], required=True)
ap.add_argument("--fraction", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--workers", type=int, default=6)
args = ap.parse_args()
ROOT = Path.cwd().resolve()
tag = f"{args.model}_{args.init}_f{args.fraction:g}_s{args.seed}"
out = ROOT / "outputs/ucf_ft" / tag
if (out / "run.json").is_file():
    print("exists", tag)
    sys.exit(0)
out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
ucf = json.loads((ROOT / "data/prepared/ucf.json").read_text())
norm = ucf["normalization"]
K = len(ucf["ucf_classes"])


def recs(split):
    rows = [dict(r, labels=r["ucf_labels"]) for r in ucf["records"]
            if r["split"] == split and not r["leaked"]]
    for r in rows:
        r["split"] = split
    return rows


train, val, test = recs("train"), recs("val"), recs("test")
if args.fraction < 1:
    Y = np.asarray([r["labels"] for r in train])
    sss = MultilabelStratifiedShuffleSplit(n_splits=1, train_size=args.fraction,
                                           test_size=1 - args.fraction, random_state=args.seed)
    keep, _ = next(sss.split(np.zeros((len(Y), 1)), Y))
    train = [train[i] for i in sorted(keep)]
seed_everything(args.seed)
tf_train = PairedELTransform(512, mean=norm["mean"], std=norm["std"], training=True)
tf_eval = PairedELTransform(512, mean=norm["mean"], std=norm["std"])
kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=True)
tl = DataLoader(PVELADDataset(train, ROOT, tf_train), batch_size=32, shuffle=True,
                generator=torch.Generator().manual_seed(args.seed), drop_last=len(train) > 64,
                **kw)
vl = DataLoader(PVELADDataset(val, ROOT, tf_eval), batch_size=64, **kw)
te = DataLoader(PVELADDataset(test, ROOT, tf_eval, allow_test=True), batch_size=64,
                num_workers=args.workers)
# Clean (non-augmented) training images re-estimate BatchNorm statistics before every
# evaluation, as in the PVEL-AD protocol; it is a no-op for ConvNeXt and Swin (no BatchNorm).
cl = DataLoader(PVELADDataset(train, ROOT, tf_eval), batch_size=32, shuffle=False,
                num_workers=args.workers)

model = build_model(args.model, pretrained=args.init == "imagenet")
if args.init == "pvel":
    state = torch.load(ROOT / f"outputs/runs/{args.model}_r512_s{args.seed}/best.pt",
                       map_location="cpu", weights_only=True)
    model.load_state_dict(state)
if args.model.startswith("swin"):
    model.head = nn.Linear(model.head.in_features, K)
else:
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, K)
model = model.to(dev)
max_epochs, patience = (20, 4) if args.fraction >= 1 else (40, 8)
opt = AdamW(parameter_groups(model, 1e-4, 5e-4), weight_decay=0.01)
sched = warmup_cosine(opt, len(tl), max_epochs * len(tl))
scaler = torch.amp.GradScaler("cuda")
crit = nn.BCEWithLogitsLoss()


@torch.inference_mode()
def infer(loader):
    model.eval()
    lg, y = [], []
    for b in loader:
        lg.append(model(b["image"].to(dev, dtype=torch.float32)).float().cpu())
        y.append(b["labels"])
    return torch.cat(lg).numpy(), torch.cat(y).numpy()


def mean_ap(y, lg):
    return float(np.mean([average_precision_score(y[:, c], lg[:, c]) for c in range(K)]))


best, best_epoch, stale, hist, t0 = -1.0, 0, 0, [], time.perf_counter()
for epoch in range(1, max_epochs + 1):
    model.train()
    for b in tl:
        x, y = b["image"].to(dev, non_blocking=True), b["labels"].to(dev)
        with torch.autocast("cuda"):
            loss = crit(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        prev = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= prev:
            sched.step()
    recalibrate_batchnorm(model, cl, dev)
    lg, y = infer(vl)
    m = mean_ap(y, lg)
    hist.append({"epoch": epoch, "val_mAP": m})
    print(f"{tag} ep{epoch} val mAP={m:.4f}", flush=True)
    if m > best:
        best, best_epoch, stale = m, epoch, 0
        torch.save(model.state_dict(), out / "best.pt")
    else:
        stale += 1
        if stale >= patience:
            break
model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=True))
vlg, vy = infer(vl)
tlg, ty = infer(te)
vp, tp = 1 / (1 + np.exp(-vlg)), 1 / (1 + np.exp(-tlg))
grid = np.linspace(0.05, 0.95, 19)
thr = [float(grid[np.argmax([f1_score(vy[:, c], vp[:, c] >= t, zero_division=0) for t in grid])])
       for c in range(K)]
ap_c = [100 * average_precision_score(ty[:, c], tlg[:, c]) for c in range(K)]
f1_c = [100 * f1_score(ty[:, c], tp[:, c] >= thr[c], zero_division=0) for c in range(K)]
res = {"tag": tag, "model": args.model, "init": args.init, "fraction": args.fraction,
       "seed": args.seed, "train_images": len(train), "best_epoch": best_epoch,
       "best_val_mAP": best, "test_mAP4": float(np.mean(ap_c)), "test_mAP2": float(np.mean(ap_c[:2])),
       "test_F1_macro4": float(np.mean(f1_c)), "thresholds": thr,
       **{f"AP_{n}": a for n, a in zip(ucf["ucf_classes"], ap_c)},
       **{f"F1_{n}": f for n, f in zip(ucf["ucf_classes"], f1_c)},
       "seconds": time.perf_counter() - t0, "history": hist, "status": "complete"}
np.savez_compressed(out / "test.npz", labels=ty, logits=tlg)
(out / "best.pt").unlink()  # checkpoint not needed after evaluation (keeps the server lean)
(out / "run.json").write_text(json.dumps(res, indent=2))
print(f"DONE {tag}: test mAP4={res['test_mAP4']:.2f} mAP2={res['test_mAP2']:.2f}", flush=True)
