import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from .data import list_frames, normalize_rgb
from .module import DensePerceptionModule
from .vis import compose_panel, write_gif, write_video


def load_module(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = OmegaConf.create(ckpt["hyper_parameters"]["config"])
    cfg.model.pretrained = False
    module = DensePerceptionModule(cfg)
    module.load_state_dict(ckpt["state_dict"])
    return module.to(device).eval()


@torch.no_grad()
def predict(module, rgb_uint8, device):
    """HxWx3 uint8 -> (train-id labels HxW, depth in meters HxW); missing tasks come back as None."""
    out = module(normalize_rgb(rgb_uint8)[None].to(device))
    labels = out["semseg"].argmax(1)[0].cpu().numpy().astype(np.uint8) if "semseg" in out else None
    depth = out["depth"][0, 0].float().cpu().numpy() if "depth" in out else None
    return labels, depth


def load_frame(path, size):
    image = Image.open(path).convert("RGB")
    H, W = size
    return np.array(image.resize((W, H), Image.BILINEAR))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Render RGB | segmentation | depth panels from a trained checkpoint.")
    p.add_argument("--checkpoint", required=True, help="Lightning .ckpt written by dense_perception.train")
    p.add_argument("--input", required=True, help="image file, directory of frames, or glob pattern")
    p.add_argument("--out", default="outputs/panels", help="directory for per-frame panel PNGs")
    p.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), help="network input size (default: training size)")
    p.add_argument("--video", help="also encode the panels into this .mp4")
    p.add_argument("--gif", help="also write a looping .gif")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    module = load_module(args.checkpoint, args.device)
    size = tuple(args.size or module.cfg.data.image_size)
    if size[0] % 8 or size[1] % 8:
        raise ValueError("input size must be divisible by 8")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    panels = []
    for i, path in enumerate(list_frames(args.input)):
        rgb = load_frame(path, size)
        labels, depth = predict(module, rgb, args.device)
        labels = labels if labels is not None else np.full(size, 255, np.uint8)
        depth = depth if depth is not None else np.zeros(size, np.float32)
        panel = compose_panel(rgb, labels, depth)
        Image.fromarray(panel).save(out_dir / f"{i:05d}_{path.stem}.png")
        panels.append(panel)
    print(f"wrote {len(panels)} panels to {out_dir}")

    if args.video:
        write_video(panels, args.video, args.fps)
        print(f"wrote {args.video}")
    if args.gif:
        write_gif(panels, args.gif, args.fps)
        print(f"wrote {args.gif}")


if __name__ == "__main__":
    main()
