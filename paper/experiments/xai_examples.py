"""Qualitative CAM examples for the paper figure (CPU).

For a short list of PVEL-AD test image-label pairs, computes Grad-CAM and Layer-CAM of the four
seed-42 models (EfficientNet-B0, ConvNeXt-T, Swin-T and the global-regional variant) with the
same code as paper/experiments/xai_scale.py, and stores the 512-px input, the valid mask, the class boxes and
the maps in one compressed file per pair. Plotting is done locally (figuras/fig_cams.py).

Run from the project root:
    python paper/experiments/xai_examples.py --pairs paper/experiments/xai_examples_pairs.json --device cpu
Output: outputs/xai_examples/<pair_index>.npz
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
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
from photovoltaic_xai.variant_xai import MultiViewAdapter, variant_cam
from photovoltaic_xai.xai import cam

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archs import build_model  # noqa: E402

MODELS = ("efficientnet_b0", "convnext_tiny", "swin_t", "variant")
METHODS = ("gradcam", "layercam")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_reference(root, name, seed):
    model = build_model(name, pretrained=False)
    model.load_state_dict(torch.load(root / f"outputs/runs/{name}_r512_s{seed}/best.pt",
                                     map_location="cpu", weights_only=True))
    return model.eval()


def load_variant(root, seed):
    g = convnext_tiny(weights=None)
    g.classifier[-1] = nn.Linear(768, 6)
    g.load_state_dict(torch.load(root / f"outputs/runs/convnext_tiny_r512_s{seed}/best.pt",
                                 map_location="cpu", weights_only=True))
    rg = convnext_tiny(weights=None)
    rg.classifier[-1] = nn.Linear(768, 3)
    rg.load_state_dict(torch.load(root / f"outputs/variant/s{seed}/regional/best.pt",
                                  map_location="cpu", weights_only=True))
    fu = RegionFusion(768, 128)
    fu.load_state_dict(torch.load(root / f"outputs/variant/s{seed}/fusion_trained_full/best.pt",
                                  map_location="cpu", weights_only=True))
    return GlobalRegionalClassifier(g, rg, fu).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="JSON list of [pair_index, id, class_name]")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="outputs/xai_examples")
    args = ap.parse_args()
    root = Path.cwd().resolve()
    dev = torch.device(args.device)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    prepared = load_preparation(root)
    norm = prepared["normalization"]
    by_id = {r["id"]: r for r in prepared["records"] if r["split"] == "test"}
    pairs = json.loads((root / args.pairs).read_text())
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    tf = PairedELTransform(512, mean=norm["mean"], std=norm["std"])
    models = {m: (load_variant(root, args.seed) if m == "variant"
                  else load_reference(root, m, args.seed)).to(dev) for m in MODELS}
    log("models loaded:", ", ".join(models))

    for k, rid, cname in pairs:
        c = CLASS_NAMES.index(cname)
        rec = by_id[rid]
        image = read_grayscale(rec, root)
        ref = PVELADDataset([rec], root, tf, return_masks=True, allow_test=True).sample(0, image)
        x = ref["image"].to(dev)
        valid = ref["valid_mask"].to(dev)
        sample = variant_views(image, norm)
        left, top, rw, rh = canvas_content_box(image)
        cv = torch.zeros(1024, 1024, dtype=torch.bool, device=dev)
        cv[top:top + rh, left:left + rw] = True
        ad = MultiViewAdapter(models["variant"], sample["image"].to(dev), sample["tiles"].to(dev),
                              sample["tile_valid"].to(dev), valid, canvas_valid_mask=cv)
        res = {"image": ref["image"][0].numpy().astype(np.float16),
               "valid": ref["valid_mask"].numpy(), "box": ref["masks"][c].numpy().astype(bool),
               "labels": np.asarray(rec["labels"]), "mean": np.asarray(norm["mean"]),
               "std": np.asarray(norm["std"])}
        for m, model in models.items():
            with torch.inference_mode():
                logit = (ad(ad.mask_image[None]) if m == "variant" else model(x[None]))[0, c]
            res[f"{m}_prob"] = float(torch.sigmoid(logit))
            for meth in METHODS:
                sal = (variant_cam(ad, c, method=meth)["fused"] if m == "variant"
                       else cam(model, x, c, method=meth))
                res[f"{m}_{meth}"] = sal.detach().cpu().numpy().astype(np.float16)
        np.savez_compressed(out / f"{k}.npz", **res)
        (out / f"{k}.json").write_text(json.dumps({"pair_index": k, "id": rid, "class": cname}))
        log(f"pair {k} ({cname}) done:",
            {m: round(res[f"{m}_prob"], 3) for m in models})
    log("DONE")


if __name__ == "__main__":
    main()
