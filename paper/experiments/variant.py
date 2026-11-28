"""Global-regional variant (notebook 04/05) for one seed, end to end, plus its ablations.

Stages (all by default), outputs under outputs/variant/s{seed}/:
  regional  ConvNeXt-T regional encoder trained on annotated crops (seed-specific).
  features  Frozen global (ConvNeXt-T reference of the SAME seed) and regional features for
            train/val/test. With --regional-init imagenet the regional encoder is the plain
            ImageNet ConvNeXt-T (no box supervision at all): ablation "no regional training".
  fusion    RegionFusion trained on cached features. --fusion-mode:
              full     L = BCE + 0.25 L_reg + 0.1 L_att (balanced), as in the thesis
              noalign  L = BCE + 0.25 L_reg            (no attention supervision)
              bce      L = BCE                         (no spatial supervision in the fusion)
The final checkpoint is selected by validation mAP, thresholds by validation F1, then test.

Run from the project root:
    python paper/experiments/variant.py --seed 42
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from photovoltaic_xai import CLASS_NAMES
from photovoltaic_xai.dataset import PairedELTransform
from photovoltaic_xai.metrics import compute_metrics, optimize_thresholds
from photovoltaic_xai.models import parameter_groups, seed_everything, warmup_cosine
from photovoltaic_xai.preparation import load_preparation
from photovoltaic_xai.variant import (
    LOCAL_CLASS_NAMES,
    RegionDataset,
    RegionFusion,
    VariantDataset,
    attention_targets,
    balanced_attention_loss,
    build_regions,
    encode_features,
    masked_region_loss,
    pair_balance_weights,
    tile_geometry,
)

REGIONAL_CONFIG = {"image_size": 224, "batch_size": 32, "max_epochs": 15, "patience": 3,
                   "warmup_epochs": 1, "lr_backbone": 1e-4, "lr_head": 5e-4,
                   "weight_decay": 0.01}
FUSION_CONFIG = {"batch_size": 128, "hidden": 128, "max_epochs": 30, "patience": 5,
                 "lr": 1e-3, "weight_decay": 0.01}
MODES = {"full": (0.25, 0.1), "noalign": (0.25, 0.0), "bce": (0.0, 0.0)}


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def convnext(num_outputs, imagenet):
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if imagenet else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_outputs)
    return model


# ------------------------------------------------------------------------------- stage 1
def train_regional(seed, recs, prepared, root, out, workers, device):
    path = out / "regional" / "best.pt"
    if path.is_file() and (out / "regional" / "run.json").is_file():
        log("regional encoder exists")
        return
    (out / "regional").mkdir(parents=True, exist_ok=True)
    norm = prepared["normalization"]
    by_id = {r["id"]: r for r in recs["train"] + recs["val"]}
    regions = build_regions(recs["train"] + recs["val"])
    tr = [r for r in regions if r["split"] == "train"]
    va = [r for r in regions if r["split"] == "val"]
    counts = np.bincount([r["class_index"] for r in tr], minlength=3)
    class_weights = len(tr) / (3 * counts)
    seed_everything(seed)
    tr_tf = PairedELTransform(224, mean=norm["mean"], std=norm["std"], training=True, noise_std=0)
    va_tf = PairedELTransform(224, mean=norm["mean"], std=norm["std"])
    kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    train_loader = DataLoader(RegionDataset(tr, by_id, root, tr_tf, view="mixed"),
                              batch_size=32, shuffle=True,
                              generator=torch.Generator().manual_seed(seed), **kw)
    val_loaders = {v: DataLoader(RegionDataset(va, by_id, root, va_tf, view=v), batch_size=64,
                                 shuffle=False, **kw) for v in ("native", "reduced")}
    model = convnext(3, imagenet=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32,
                                                        device=device))
    opt = AdamW(parameter_groups(model, 1e-4, 5e-4), weight_decay=0.01)
    sched = warmup_cosine(opt, len(train_loader), 15 * len(train_loader))
    scaler = torch.amp.GradScaler("cuda")
    best, stale, history, t0 = -math.inf, 0, [], time.perf_counter()
    for epoch in range(1, REGIONAL_CONFIG["max_epochs"] + 1):
        model.train()
        loss_sum, wsum = 0.0, 0.0
        for batch in train_loader:
            x, y = batch["image"].to(device, non_blocking=True), batch["target"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            prev = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= prev:
                sched.step()
            w = float(criterion.weight[y].sum())
            loss_sum += float(loss.detach()) * w
            wsum += w
        model.eval()
        scores = {}
        for view, loader in val_loaders.items():
            lg, tg = [], []
            with torch.inference_mode():
                for batch in loader:
                    lg.append(model(batch["image"].to(device)).float().cpu())
                    tg.append(batch["target"])
            lg, tg = torch.cat(lg), torch.cat(tg)
            scores[view] = f1_score(tg, lg.argmax(1), labels=[0, 1, 2], average="macro",
                                    zero_division=0)
        score = float(np.mean(list(scores.values())))
        if score > best:
            best, stale = score, 0
            torch.save(model.state_dict(), path)
            best_epoch = epoch
        else:
            stale += 1
        history.append({"epoch": epoch, "train_loss": loss_sum / wsum, **scores, "sel": score})
        log(f"regional s{seed} ep{epoch}: CE={loss_sum / wsum:.4f} F1={score:.4f}")
        if stale >= REGIONAL_CONFIG["patience"]:
            break
    pd.DataFrame(history).to_csv(out / "regional" / "history.csv", index=False)
    (out / "regional" / "run.json").write_text(json.dumps({
        "seed": seed, "config": REGIONAL_CONFIG, "class_weights": class_weights.tolist(),
        "train_anchors": counts.tolist(), "best_epoch": best_epoch, "best_macro_f1": best,
        "seconds": time.perf_counter() - t0}, indent=2))


# ------------------------------------------------------------------------------- stage 2
@torch.inference_mode()
def extract(seed, recs, prepared, root, out, workers, device, global_dir, regional_init):
    feat_dir = out / f"features_{regional_init}"
    if (feat_dir / "done.json").is_file():
        log("features exist", feat_dir)
        return feat_dir
    feat_dir.mkdir(parents=True, exist_ok=True)
    g = convnext(6, imagenet=False)
    g.load_state_dict(torch.load(global_dir / "best.pt", map_location="cpu", weights_only=True))
    g = g.to(device).eval()
    if regional_init == "trained":
        r = convnext(3, imagenet=False)
        r.load_state_dict(torch.load(out / "regional" / "best.pt", map_location="cpu",
                                     weights_only=True))
    else:
        r = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)  # untouched ImageNet encoder
    r = r.to(device).eval()
    norm = prepared["normalization"]
    for split in ("train", "val", "test"):
        records = recs[split]
        n = len(records)
        ds = VariantDataset(records, root, norm, allow_test=True)
        loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=workers)
        arr = {"global_features": np.zeros((n, 768), np.float32),
               "global_logits": np.zeros((n, 6), np.float32),
               "local_features": np.zeros((n, 25, 768), np.float32),
               "tile_valid": np.zeros((n, 25), bool),
               "region_targets": np.zeros((n, 25, 3), np.float32),
               "region_known": np.zeros((n, 25, 3), bool)}
        ids, off, t0 = [], 0, time.perf_counter()
        with torch.autocast("cuda", enabled=False):
            for batch in loader:
                b = len(batch["ids"])
                img = batch["image"].to(device, dtype=torch.float32)
                gf = encode_features(g, img)
                arr["global_features"][off:off + b] = gf.cpu().numpy()
                arr["global_logits"][off:off + b] = g.classifier[-1](gf).cpu().numpy()
                tiles = batch["tiles"].flatten(0, 1).to(device, dtype=torch.float32)
                lf = torch.cat([encode_features(r, c) for c in tiles.split(100)])
                arr["local_features"][off:off + b] = lf.reshape(b, 25, -1).cpu().numpy()
                for k in ("tile_valid", "region_targets", "region_known"):
                    arr[k][off:off + b] = batch[k].numpy()
                ids.extend(batch["ids"])
                off += b
        assert ids == [x["id"] for x in records]
        for k, v in arr.items():
            np.save(feat_dir / f"{split}_{k}.npy", v)
        np.save(feat_dir / f"{split}_labels.npy",
                np.asarray([x["labels"] for x in records], np.float32))
        np.save(feat_dir / f"{split}_ids.npy", np.asarray(ids))
        log(f"features s{seed} {regional_init} {split}: {n} in {time.perf_counter() - t0:.0f}s")
    (feat_dir / "done.json").write_text(json.dumps({"global": str(global_dir)}))
    return feat_dir


# ------------------------------------------------------------------------------- stage 3
def load_split(feat_dir, split, device):
    keys = ("global_features", "global_logits", "local_features", "tile_valid",
            "region_targets", "region_known", "labels")
    d = {k: torch.from_numpy(np.load(feat_dir / f"{split}_{k}.npy")) for k in keys}
    d = {k: v.to(device) for k, v in d.items()}
    d["ids"] = np.load(feat_dir / f"{split}_ids.npy")
    return d


def run_fusion(d, model, positions, bs=512):
    out = []
    with torch.inference_mode():
        for i in range(0, len(d["labels"]), bs):
            o = model(d["global_features"][i:i + bs], d["global_logits"][i:i + bs],
                      d["local_features"][i:i + bs], positions, d["tile_valid"][i:i + bs])
            out.append(o["logits"].float().cpu())
    return torch.cat(out).numpy()


def train_fusion(seed, feat_dir, out_dir, mode, device):
    if (out_dir / "run.json").is_file():
        log("fusion exists", out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reg_w, att_w = MODES[mode]
    positions = tile_geometry()[1].to(device)
    tr, va, te = (load_split(feat_dir, s, device) for s in ("train", "val", "test"))
    pos_pairs, null_pairs, _ = attention_targets(tr["region_targets"].cpu(),
                                                 tr["region_known"].cpu(),
                                                 tr["tile_valid"].cpu())
    pair_w = pair_balance_weights(pos_pairs.sum(0), null_pairs.sum(0), len(tr["labels"])).to(device)
    seed_everything(seed)
    model = RegionFusion(dimension=768, hidden=FUSION_CONFIG["hidden"]).to(device)
    n, bs = len(tr["labels"]), FUSION_CONFIG["batch_size"]
    steps = math.ceil(n / bs)
    opt = AdamW(model.parameters(), lr=FUSION_CONFIG["lr"], weight_decay=0.01)
    sched = warmup_cosine(opt, steps, FUSION_CONFIG["max_epochs"] * steps)
    gen = torch.Generator().manual_seed(seed)
    best, best_epoch, stale, history = -math.inf, 0, 0, []
    for epoch in range(FUSION_CONFIG["max_epochs"] + 1):
        if epoch > 0:
            model.train()
            for idx in torch.randperm(n, generator=gen).split(bs):
                idx = idx.to(device)
                o = model(tr["global_features"][idx], tr["global_logits"][idx],
                          tr["local_features"][idx], positions, tr["tile_valid"][idx])
                loss = F.binary_cross_entropy_with_logits(o["logits"], tr["labels"][idx])
                if reg_w:
                    loss = loss + reg_w * masked_region_loss(
                        o["local_logits"], tr["region_targets"][idx], tr["region_known"][idx])
                if att_w:
                    loss = loss + att_w * balanced_attention_loss(
                        o["log_attention"], tr["region_targets"][idx], tr["region_known"][idx],
                        tr["tile_valid"][idx], pair_w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                sched.step()
        model.eval()
        logits = run_fusion(va, model, positions)
        labels = va["labels"].cpu().numpy()
        val_map = compute_metrics(labels, expit(logits), logits=logits)["overall"]["map"]
        history.append({"epoch": epoch, "val_map": val_map})
        if val_map > best:
            best, best_epoch, stale = val_map, epoch, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            stale += 1
        if stale >= FUSION_CONFIG["patience"]:
            break
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True))
    model.eval()
    res = {}
    for split, d in (("val", va), ("test", te)):
        lg = run_fusion(d, model, positions)
        np.savez_compressed(out_dir / f"{split}.npz", ids=d["ids"], labels=d["labels"].cpu().numpy(),
                            logits=lg, global_logits=d["global_logits"].cpu().numpy())
        res[split] = (d["labels"].cpu().numpy(), lg)
    thr = optimize_thresholds(res["val"][0], expit(res["val"][1]))
    metrics = {s: compute_metrics(y, expit(lg), thr, logits=lg) for s, (y, lg) in res.items()}
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    (out_dir / "run.json").write_text(json.dumps({
        "seed": seed, "mode": mode, "features": str(feat_dir), "best_epoch": best_epoch,
        "best_val_map": best, "metrics": metrics, "status": "complete"}, indent=2))
    t = metrics["test"]["overall"]
    log(f"DONE fusion s{seed} {feat_dir.name} {mode}: ep={best_epoch} test mAP={t['map']:.5f} "
        f"F1={t['f1_macro']:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stages", default="regional,features,fusion")
    ap.add_argument("--regional-init", default="trained", choices=["trained", "imagenet"])
    ap.add_argument("--fusion-modes", default="full,noalign,bce")
    args = ap.parse_args()
    root = Path.cwd().resolve()
    device = torch.device("cuda")
    prepared = load_preparation(root)
    recs = {s: [r for r in prepared["records"] if r["split"] == s] for s in ("train", "val", "test")}
    out = root / "outputs" / "variant" / f"s{args.seed}"
    global_dir = root / "outputs" / "runs" / f"convnext_tiny_r512_s{args.seed}"
    assert json.loads((global_dir / "run.json").read_text())["status"] == "complete"
    stages = args.stages.split(",")
    if "regional" in stages and args.regional_init == "trained":
        train_regional(args.seed, recs, prepared, root, out, args.workers, device)
    feat_dir = out / f"features_{args.regional_init}"
    if "features" in stages:
        feat_dir = extract(args.seed, recs, prepared, root, out, args.workers, device, global_dir,
                           args.regional_init)
    if "fusion" in stages:
        for mode in args.fusion_modes.split(","):
            train_fusion(args.seed, feat_dir, out / f"fusion_{args.regional_init}_{mode}", mode,
                         device)


if __name__ == "__main__":
    main()
