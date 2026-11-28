"""Inference cost on the GPU with the thesis protocol (FP32, batch 1, 10 warm-up, 50 timed).

Must run alone on the GPU. Run from the project root:  python paper/experiments/cost.py
"""

import json
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision.models import convnext_tiny

from photovoltaic_xai.models import time_cuda
from photovoltaic_xai.variant import GlobalRegionalClassifier, RegionFusion

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archs import build_model  # noqa: E402

ROOT = Path.cwd().resolve()
dev = torch.device("cuda")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
img = torch.zeros(1, 3, 512, 512, device=dev)
tiles = torch.zeros(1, 25, 3, 224, 224, device=dev)
valid = torch.ones(1, 25, dtype=torch.bool, device=dev)
res = {}


def params(*models):
    return sum(p.numel() for m in models for p in m.parameters()) / 1e6


for name in ("efficientnet_b0", "convnext_tiny", "swin_t"):
    m = build_model(name, pretrained=False).to(dev).eval()
    res[name] = {"params_M": params(m), **time_cuda(lambda: m(img), dev)}
    del m
    torch.cuda.empty_cache()

a = build_model("convnext_tiny", pretrained=False).to(dev).eval()
b = build_model("convnext_tiny", pretrained=False).to(dev).eval()
res["ensemble2_convnext"] = {"params_M": params(a, b),
                             **time_cuda(lambda: (a(img) + b(img)) / 2, dev)}
del a, b
torch.cuda.empty_cache()

g = convnext_tiny(weights=None)
g.classifier[-1] = nn.Linear(768, 6)
r = convnext_tiny(weights=None)
r.classifier[-1] = nn.Linear(768, 3)
v = GlobalRegionalClassifier(g, r, RegionFusion(768, 128)).to(dev).eval()
res["variant"] = {"params_M": params(v), **time_cuda(lambda: v(img, tiles, valid), dev)}
res["device"] = torch.cuda.get_device_name(dev)
(ROOT / "outputs/summary").mkdir(parents=True, exist_ok=True)
(ROOT / "outputs/summary/cost.json").write_text(json.dumps(res, indent=2))
for k, x in res.items():
    if isinstance(x, dict):
        print(f"{k:22s} {x['params_M']:6.2f}M  median {x['latency_median_ms']:6.2f} ms  "
              f"p90 {x['latency_p90_ms']:6.2f} ms  peak {x['peak_allocated_bytes'] / 2**30:.3f} GiB")
