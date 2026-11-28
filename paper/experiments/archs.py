"""Model builders: the three TFM references plus extra backbones for the paper."""

from torch import nn
from torchvision import models as tvm

from photovoltaic_xai import CLASS_NAMES
from photovoltaic_xai.models import create_model

TFM = {
    "efficientnet_b0": tvm.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "convnext_tiny": tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
    "swin_t": tvm.Swin_T_Weights.IMAGENET1K_V1,
}
# Extra ImageNet-1K backbones (torchvision), all with a classifier[-1] or fc head.
EXTRA = {
    "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2),
    "convnext_small": (tvm.convnext_small, tvm.ConvNeXt_Small_Weights.IMAGENET1K_V1),
    "efficientnet_v2_s": (tvm.efficientnet_v2_s, tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1),
    "swin_s": (tvm.swin_s, tvm.Swin_S_Weights.IMAGENET1K_V1),
}


def build_model(name, *, pretrained=True):
    if name in TFM:
        return create_model(name, weights=TFM[name] if pretrained else None)
    if name not in EXTRA:
        raise ValueError(f"unknown model {name}")
    builder, weights = EXTRA[name]
    model = builder(weights=weights if pretrained else None)
    k = len(CLASS_NAMES)
    if name == "resnet50":
        # Expose the head as `classifier` so parameter_groups() finds it.
        model.classifier = nn.Sequential(nn.Linear(model.fc.in_features, k))
        model.fc = nn.Identity()
        forward = model.forward
        model.forward = lambda x: model.classifier(forward(x))
    elif name.startswith("swin"):
        model.head = nn.Linear(model.head.in_features, k)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, k)
    model.model_name = name
    return model
