import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BG = "#0e1117"
PANEL = "#161b24"
EDGE = "#2a3240"
TEXT = "#e2e6ec"
MUTED = "#8c94a0"
ENCODER = "#5b8def"
CONTEXT = "#8b6cf0"
SEG = "#e0679a"
DEPTH = "#f0a24a"


def block(ax, x, y, w, h, title, lines=(), color=ENCODER):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=PANEL, ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="center", color=color if color != MUTED else TEXT, fontsize=11.5, weight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.68 - 0.3 * i, line, ha="center", va="center", color=MUTED, fontsize=9)


def arrow(ax, start, end, color=MUTED, rad=0.0, label=None, label_offset=(0, 0.14)):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.4, connectionstyle=f"arc3,rad={rad}")
    )
    if label:
        mx, my = (start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", color=MUTED, fontsize=8.5, style="italic")


def draw(out_dir):
    fig = plt.figure(figsize=(16, 6.6), dpi=150, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    ax.text(0.4, 6.15, "Hybrid model: one image in, semantic labels and metric depth out", color=TEXT, fontsize=14, weight="bold", va="center")

    row_y, row_h = 3.35, 1.6
    mid = row_y + row_h / 2
    block(ax, 0.4, row_y + 0.25, 1.6, 1.1, "RGB image", ["H x W x 3"], color=MUTED)
    block(ax, 2.5, row_y, 2.4, row_h, "ResNet encoder", ["dilated last stage", "output stride 16", "ImageNet init"], ENCODER)
    block(ax, 5.4, row_y, 2.3, row_h, "ASPP", ["1x1 + atrous 6 / 12 / 18", "+ image pooling", "-> 256 ch"], CONTEXT)
    block(ax, 8.2, row_y, 2.3, row_h, "Skip decoder", ["upsample to stride 4", "fuse stride-4 skip", "-> 256 ch"], CONTEXT)

    seg_y, seg_h = 4.25, 1.3
    dep_y, dep_h = 1.2, 2.2
    block(ax, 11.2, seg_y, 2.5, seg_h, "Segmentation head", ["conv 3x3 -> conv 1x1", "19 class logits"], SEG)
    block(ax, 11.2, dep_y, 2.5, dep_h, "Adaptive depth bins", ["16 x 16 latent tokens", "3 x transformer block", "bin centers (softplus, m)", "pixel queries . latents", "softmax -> sum p * c"], DEPTH)
    block(ax, 14.25, seg_y + 0.1, 1.4, 1.1, "labels", ["x4 upsample"], SEG)
    block(ax, 14.25, dep_y + dep_h / 2 - 0.55, 1.4, 1.1, "depth [m]", ["x4 upsample"], DEPTH)

    arrow(ax, (2.0, mid), (2.5, mid))
    arrow(ax, (4.9, mid), (5.4, mid))
    arrow(ax, (7.7, mid), (8.2, mid))
    arrow(ax, (3.7, row_y), (9.35, row_y), color=ENCODER, rad=0.22, label="stride-4 skip", label_offset=(0, -0.82))
    arrow(ax, (10.5, mid + 0.3), (11.2, seg_y + seg_h / 2), color=SEG)
    arrow(ax, (10.5, mid - 0.3), (11.2, dep_y + dep_h / 2), color=DEPTH)
    arrow(ax, (13.7, seg_y + seg_h / 2), (14.25, seg_y + seg_h / 2), color=SEG)
    arrow(ax, (13.7, dep_y + dep_h / 2), (14.25, dep_y + dep_h / 2), color=DEPTH)

    variants = [
        ("deeplabv3p", "shared ASPP + decoder, one 1x1 conv for all tasks"),
        ("deeplabv3p_multitask", "shared encoder, one ASPP + decoder per task"),
        ("adaptive_depth", "depth only, adaptive bins on decoder features"),
        ("multitask_transformer", "shared latents, one transformer per task"),
    ]
    ax.text(0.4, 1.95, "Other variants", color=TEXT, fontsize=10.5, weight="bold")
    for i, (name, desc) in enumerate(variants):
        ax.text(0.4, 1.55 - 0.32 * i, name, color=TEXT, fontsize=9, family="monospace")
        ax.text(2.75, 1.55 - 0.32 * i, desc, color=MUTED, fontsize=9)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(out_dir / f"architecture.{suffix}", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    draw(sys.argv[1] if len(sys.argv) > 1 else "media")
