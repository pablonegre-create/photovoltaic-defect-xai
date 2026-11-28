"""Zero-shot transfer of PVEL-AD models to UCF-EL-Defect (crack and finger only).

Every PVEL-trained model (3 architectures x 5 seeds, the 2-ConvNeXt ensembles and the variant)
scores the CLEAN UCF test set (official test minus images with a near-duplicate in train).
Threshold-free metrics: AP and AUROC for crack and finger. Run from the project root (GPU):
    python paper/experiments/ucf_zeroshot.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import convnext_tiny

from photovoltaic_xai.dataset import PairedELTransform, PVELADDataset
from photovoltaic_xai.models import predict
from photovoltaic_xai.variant import GlobalRegionalClassifier, RegionFusion, VariantDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archs import build_model  # noqa: E402

ROOT = Path.cwd().resolve()
dev = torch.device("cuda")
ucf = json.loads((ROOT / "data/prepared/ucf.json").read_text())
norm = ucf["normalization"]
test = [r for r in ucf["records"] if r["split"] == "test" and not r["leaked"]]
labels = np.asarray([r["labels"][:2] for r in test])
loader = DataLoader(PVELADDataset(test, ROOT, PairedELTransform(512, mean=norm["mean"],
                                                                std=norm["std"]),
                                  allow_test=True), batch_size=64, num_workers=8)
logits = {}
SEEDS = (42, 43, 44, 45, 46)
for name in ("efficientnet_b0", "convnext_tiny", "swin_t"):
    for s in SEEDS:
        rdir = ROOT / f"outputs/runs/{name}_r512_s{s}"
        m = build_model(name, pretrained=False)
        m.load_state_dict(torch.load(rdir / "best.pt", map_location="cpu", weights_only=True))
        p = predict(m.to(dev), loader, device=dev)
        assert p["ids"] == [r["id"] for r in test]
        logits[(name, s)] = p["logits"]
        print(name, s, flush=True)
for a, b in zip(SEEDS, SEEDS[1:] + SEEDS[:1]):
    logits[("ensemble2_convnext", a)] = (logits[("convnext_tiny", a)] +
                                         logits[("convnext_tiny", b)]) / 2
vloader = DataLoader(VariantDataset(test, ROOT, norm, allow_test=True), batch_size=16,
                     num_workers=8)
for s in SEEDS:
    g = convnext_tiny(weights=None)
    g.classifier[-1] = nn.Linear(768, 6)
    g.load_state_dict(torch.load(ROOT / f"outputs/runs/convnext_tiny_r512_s{s}/best.pt",
                                 map_location="cpu", weights_only=True))
    rg = convnext_tiny(weights=None)
    rg.classifier[-1] = nn.Linear(768, 3)
    rg.load_state_dict(torch.load(ROOT / f"outputs/variant/s{s}/regional/best.pt",
                                  map_location="cpu", weights_only=True))
    fu = RegionFusion(768, 128)
    fu.load_state_dict(torch.load(ROOT / f"outputs/variant/s{s}/fusion_trained_full/best.pt",
                                  map_location="cpu", weights_only=True))
    model = GlobalRegionalClassifier(g, rg, fu).to(dev).eval()
    out = []
    with torch.inference_mode():
        for batch in vloader:
            out.append(model(*(batch[k].to(dev) for k in ("image", "tiles", "tile_valid")))
                       ["logits"].float().cpu().numpy())
    logits[("variant", s)] = np.concatenate(out)
    print("variant", s, flush=True)

rows = []
for (name, s), lg in logits.items():
    row = {"model": name, "seed": s}
    for c, cls in enumerate(("crack", "finger")):
        row[f"AP_{cls}"] = 100 * average_precision_score(labels[:, c], lg[:, c])
        row[f"AUROC_{cls}"] = 100 * roc_auc_score(labels[:, c], lg[:, c])
    row["mAP2"] = (row["AP_crack"] + row["AP_finger"]) / 2
    rows.append(row)
df = pd.DataFrame(rows)
out = ROOT / "outputs/summary"
df.to_csv(out / "ucf_zeroshot_runs.csv", index=False)
np.savez_compressed(out / "ucf_zeroshot_logits.npz", ids=np.asarray([r["id"] for r in test]),
                    labels=labels, **{f"{k[0]}_s{k[1]}": v for k, v in logits.items()})
cols = ["mAP2", "AP_crack", "AP_finger", "AUROC_crack", "AUROC_finger"]
print(f"clean UCF test: {len(test)} images, crack+ {labels[:, 0].sum()}, finger+ {labels[:, 1].sum()}")
print(df.groupby("model")[cols].agg(lambda x: f"{x.mean():.2f} ± {x.std(ddof=1):.2f}").to_string())
