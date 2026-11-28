"""Large-scale, paired XAI evaluation on the TEST split (reuses the thesis XAI implementation).

Same image-label pairs for every model: a class-stratified sample of positive test pairs with
reliable boxes (cap per class). For each pair and for Grad-CAM / Layer-CAM:
  * plausibility: Pointing Game, energy, area-corrected energy (thesis definitions);
  * faithfulness: deletion with mean replacement, deletion with blurred-image replacement
    (out-of-distribution control) and insertion from the mean image, each against a random
    pixel order sharing the same replacement -> AUC differences;
  * sanity checks (first --nrand pairs): Pearson correlation between the original map and the map
    after re-initialising the classifier head or the feature extractor(s).

Run from the project root (GPU):
    python paper/experiments/xai_scale.py --model convnext_tiny --seed 42 [--shard 0 --nshards 2]
Outputs: outputs/xai/<model>_s<seed>/shard<k>.jsonl
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from PIL import ImageFilter
from torch import nn
from torchvision.models import convnext_tiny

from photovoltaic_xai import CLASS_NAMES
from photovoltaic_xai.dataset import PairedELTransform, PVELADDataset, read_grayscale
from photovoltaic_xai.preparation import load_preparation
from photovoltaic_xai.variant import (
    GlobalRegionalClassifier,
    RegionFusion,
    canvas_content_box,
    variant_views,
)
from photovoltaic_xai.variant_xai import MultiViewAdapter, randomized_variant, variant_cam
from photovoltaic_xai.xai import cam, localization_metrics, perturbation_curve, randomized_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archs import build_model  # noqa: E402

METHODS = ("gradcam", "layercam")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def select_pairs(records, cap, seed=0):
    by_class = defaultdict(list)
    for r in records:
        if r["source"] != "positive" or not r["localization_valid"]:
            continue
        for c, y in enumerate(r["labels"]):
            if y:
                by_class[c].append((r["id"], c))
    rng = np.random.default_rng(seed)
    pairs = []
    for c in range(6):
        items = sorted(by_class[c])
        take = rng.permutation(len(items))[: min(cap, len(items))]
        pairs += [items[i] for i in sorted(take)]
    order = rng.permutation(len(pairs))  # interleave classes so the first nrand pairs are mixed
    return [pairs[i] for i in order]


def blurred_image(record, root):
    image = read_grayscale(record, root)
    return image.filter(ImageFilter.GaussianBlur(radius=12 * max(image.size) / 512))


def pearson(a, b, valid):
    a, b = a[valid].flatten(), b[valid].flatten()
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cap", type=int, default=300)
    ap.add_argument("--nrand", type=int, default=200)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: stop after N pairs")
    ap.add_argument("--out", default="outputs/xai")
    ap.add_argument("--prepared", default=None, help="e.g. data/prepared/ucf.json (external set)")
    args = ap.parse_args()
    root = Path.cwd().resolve()
    dev = torch.device(args.device)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    prepared = (json.loads((root / args.prepared).read_text()) if args.prepared
                else load_preparation(root))
    norm = prepared["normalization"]
    test = [r for r in prepared["records"] if r["split"] == "test" and not r.get("leaked", False)]
    by_id = {r["id"]: r for r in test}
    pairs = select_pairs(test, args.cap)
    my = [(k, p) for k, p in enumerate(pairs) if k % args.nshards == args.shard][: args.limit]
    out_dir = root / args.out / f"{args.model}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"shard{args.shard}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["pair_index"] for line in out_path.read_text().splitlines()}
    (out_dir / "pairs.json").write_text(json.dumps(pairs))
    tf = PairedELTransform(512, mean=norm["mean"], std=norm["std"])

    # ---------------------------------------------------------------- models
    variant = args.model == "variant"
    if variant:
        g = convnext_tiny(weights=None)
        g.classifier[-1] = nn.Linear(768, 6)
        g.load_state_dict(torch.load(root / f"outputs/runs/convnext_tiny_r512_s{args.seed}/best.pt",
                                     map_location="cpu", weights_only=True))
        rg = convnext_tiny(weights=None)
        rg.classifier[-1] = nn.Linear(768, 3)
        rg.load_state_dict(torch.load(root / f"outputs/variant/s{args.seed}/regional/best.pt",
                                      map_location="cpu", weights_only=True))
        fu = RegionFusion(768, 128)
        fdir = root / f"outputs/variant/s{args.seed}/fusion_trained_full"
        fu.load_state_dict(torch.load(fdir / "best.pt", map_location="cpu", weights_only=True))
        model = GlobalRegionalClassifier(g, rg, fu).to(dev).eval()
        thresholds = json.loads((fdir / "run.json").read_text())["metrics"]["val"]["thresholds"]
        controls = {s: randomized_variant(model, scope=s, seed=43).to(dev)
                    for s in ("readouts", "encoders")}
    else:
        rdir = root / f"outputs/runs/{args.model}_r512_s{args.seed}"
        model = build_model(args.model, pretrained=False)
        model.load_state_dict(torch.load(rdir / "best.pt", map_location="cpu", weights_only=True))
        model = model.to(dev).eval()
        thresholds = json.loads((rdir / "run.json").read_text())["metrics"]["val"]["thresholds"]
        controls = {s: randomized_model(model, scope=s, seed=43).to(dev).eval()
                    for s in ("head", "backbone")}

    def views(record, rmodel):
        """Return (explained model, input x, valid mask, class masks, blur/insertion helpers)."""
        image = read_grayscale(record, root)
        ds = PVELADDataset([record], root, tf, return_masks=True, allow_test=True)
        ref = ds.sample(0, image)
        valid = ref["valid_mask"].to(dev)
        if not variant:
            x = ref["image"].to(dev)
            xb, _ = tf(blurred_image(record, root))
            xb = xb.to(dev)
            mean_start = torch.where(valid[None], torch.zeros_like(x), x)
            return dict(model=rmodel, x=x, valid=valid, masks=ref["masks"],
                        del_mean=(rmodel, x, None), del_blur=(rmodel, x, xb),
                        ins_mean=(rmodel, mean_start, x),
                        cam=lambda c, m: cam(rmodel, x, c, method=m))
        sample = variant_views(image, norm)
        left, top, rw, rh = canvas_content_box(image)
        cv = torch.zeros(1024, 1024, dtype=torch.bool, device=dev)
        cv[top:top + rh, left:left + rw] = True
        ad = MultiViewAdapter(rmodel, sample["image"].to(dev), sample["tiles"].to(dev),
                              sample["tile_valid"].to(dev), valid, canvas_valid_mask=cv)
        bl = variant_views(blurred_image(record, root), norm)
        ad_blur = ad.with_baseline(bl["image"].to(dev), bl["tiles"].to(dev))
        ones = ad.mask_image
        return dict(model=ad, x=ones, valid=ad.valid_mask, masks=ref["masks"],
                    del_mean=(ad, ones, None), del_blur=(ad_blur, ones, None),
                    ins_mean=(ad, torch.zeros_like(ones), ones),
                    cam=lambda c, m: variant_cam(ad, c, method=m)["fused"])

    log(f"{args.model} s{args.seed}: {len(pairs)} pairs total, shard {args.shard}: {len(my)}, "
        f"{len(done)} done")
    t0 = time.perf_counter()
    with out_path.open("a") as fh:
        for n, (k, (rid, c)) in enumerate(my, 1):
            if k in done:
                continue
            rec = by_id[rid]
            v = views(rec, model)
            with torch.inference_mode():
                if variant:
                    prob = float(v["model"](v["x"][None])[0, c].sigmoid())
                else:
                    prob = float(model(v["x"][None])[0, c].sigmoid())
            row = {"pair_index": k, "id": rid, "class": CLASS_NAMES[c], "model": args.model,
                   "seed": args.seed, "probability": prob,
                   "predicted_positive": prob >= thresholds[c],
                   "multilabel": sum(rec["labels"]) > 1}
            valid_np = v["valid"].cpu().numpy()
            rand_cache = {}
            for m in METHODS:
                sal = v["cam"](c, m).detach()
                loc = localization_metrics(sal, v["masks"][c].to(dev), valid_mask=v["valid"])
                row.update({f"{m}_{key}": loc[key] for key in
                            ("pointing_game", "energy", "energy_corrected", "area_fraction")})
                for name in ("del_mean", "del_blur", "ins_mean"):
                    mod, start, base = v[name]
                    guided = perturbation_curve(mod, start, c, sal, valid_mask=v["valid"],
                                                baseline=base)
                    if name not in rand_cache:  # random order does not depend on the map
                        rand_cache[name] = perturbation_curve(
                            mod, start, c, sal, valid_mask=v["valid"], random_order=True,
                            baseline=base)
                    rnd = rand_cache[name]
                    row[f"{m}_{name}_auc"] = guided["auc_probability"]
                    row[f"{m}_{name}_curve"] = guided["probabilities"]
                    row[f"random_{name}_auc"] = rnd["auc_probability"]
                    row[f"random_{name}_curve"] = rnd["probabilities"]
                if k < args.nrand:
                    s0 = sal.cpu().numpy()
                    for scope, ctrl in controls.items():  # noqa: B007
                        if variant:
                            ctrl_v = views(rec, ctrl)
                            s1 = ctrl_v["cam"](c, m).detach().cpu().numpy()
                        else:
                            s1 = cam(ctrl, v["x"], c, method=m).detach().cpu().numpy()
                        row[f"{m}_rand_{scope}_pearson"] = pearson(s0, s1, valid_np)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if n % 50 == 0:
                el = time.perf_counter() - t0
                log(f"{n}/{len(my)} pairs, {el / n:.2f}s/pair, eta {(len(my) - n) * el / n / 60:.0f} min")
    log("DONE xai", args.model, args.seed, args.shard)


if __name__ == "__main__":
    main()
