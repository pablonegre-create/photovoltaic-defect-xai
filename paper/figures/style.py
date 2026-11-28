"""Shared figure style: validated categorical palette (fixed slot order) and print settings."""

import matplotlib as mpl

# Reference categorical palette, light mode, used in its validated slot order.
# Colour follows the entity (model), never its rank.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
TEXT, TEXT2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
NEUTRAL = "#8a8984"
BOX = ORANGE  # annotation boxes on grey-scale EL images

MODEL = {  # entity -> (label, colour, marker)
    "convnext_tiny": ("ConvNeXt-T", BLUE, "o"),
    "ensemble2_convnext": ("2×ConvNeXt-T ensemble", ORANGE, "D"),
    "variant": ("Global–regional variant", AQUA, "s"),
    "efficientnet_b0": ("EfficientNet-B0", YELLOW, "^"),
    "swin_t": ("Swin-T", MAGENTA, "v"),
    "yolo11s": ("YOLO11s (detector)", GREEN, "P"),
}


def apply_style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "text.color": TEXT,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })
