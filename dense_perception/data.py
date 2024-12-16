import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SemanticClass:
    name: str
    label_id: int
    color: tuple


CLASSES = (
    SemanticClass("road", 7, (128, 64, 128)),
    SemanticClass("sidewalk", 8, (244, 35, 232)),
    SemanticClass("building", 11, (70, 70, 70)),
    SemanticClass("wall", 12, (102, 102, 156)),
    SemanticClass("fence", 13, (190, 153, 153)),
    SemanticClass("pole", 17, (153, 153, 153)),
    SemanticClass("traffic light", 19, (250, 170, 30)),
    SemanticClass("traffic sign", 20, (220, 220, 0)),
    SemanticClass("vegetation", 21, (107, 142, 35)),
    SemanticClass("terrain", 22, (152, 251, 152)),
    SemanticClass("sky", 23, (70, 130, 180)),
    SemanticClass("person", 24, (220, 20, 60)),
    SemanticClass("rider", 25, (255, 0, 0)),
    SemanticClass("car", 26, (0, 0, 142)),
    SemanticClass("truck", 27, (0, 0, 70)),
    SemanticClass("bus", 28, (0, 60, 100)),
    SemanticClass("train", 31, (0, 80, 100)),
    SemanticClass("motorcycle", 32, (0, 0, 230)),
    SemanticClass("bicycle", 33, (119, 11, 32)),
)
NUM_CLASSES = len(CLASSES)
IGNORE_INDEX = 255
CLASS_COLORS = np.array([c.color for c in CLASSES], dtype=np.uint8)

LABEL_ID_TO_TRAIN_ID = np.full(256, IGNORE_INDEX, dtype=np.uint8)
for train_id, cls in enumerate(CLASSES):
    LABEL_ID_TO_TRAIN_ID[cls.label_id] = train_id

RGB_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
RGB_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# stereo rig defaults, used when a sample has no camera json
DEFAULT_BASELINE_M = 0.209313
DEFAULT_FOCAL_PX = 2262.52


def normalize_rgb(rgb_uint8):
    """HxWx3 uint8 array -> normalized 3xHxW float tensor."""
    rgb = torch.from_numpy(np.ascontiguousarray(rgb_uint8)).permute(2, 0, 1).float() / 255
    return (rgb - RGB_MEAN) / RGB_STD


def denormalize_rgb(rgb):
    """Normalized 3xHxW tensor -> HxWx3 uint8 array."""
    rgb = (rgb.cpu() * RGB_STD + RGB_MEAN).clamp(0, 1)
    return (rgb.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def disparity_to_depth(disparity_png, baseline_m, focal_px, max_depth_m=300.0):
    """16-bit disparity png (value = 256 * disparity + 1, 0 = invalid) -> metric depth, 0 where invalid."""
    raw = disparity_png.astype(np.float32)
    disparity = (raw - 1.0) / 256.0
    valid = (raw > 0) & (disparity > 0)
    depth = np.zeros_like(disparity)
    depth[valid] = baseline_m * focal_px / disparity[valid]
    depth[depth > max_depth_m] = 0.0
    return depth


def read_camera(path):
    if path is None or not path.is_file():
        return DEFAULT_BASELINE_M, DEFAULT_FOCAL_PX
    camera = json.loads(path.read_text())
    return camera["extrinsic"]["baseline"], camera["intrinsic"]["fx"]


@dataclass
class Augmentation:
    crop_size: tuple = (256, 512)
    scale_range: tuple = (0.75, 1.5)
    hflip: bool = True


def resize(x, size, mode):
    """Resize a CxHxW tensor; labels and depth must use 'nearest'."""
    kwargs = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(x[None].float(), size=size, mode=mode, **kwargs)[0]


def augment(sample, aug):
    rgb, semseg, depth = sample["rgb"], sample.get("semseg"), sample.get("depth")
    H, W = rgb.shape[-2:]
    scale = random.uniform(*aug.scale_range)
    crop_h, crop_w = aug.crop_size
    size = (max(crop_h, round(H * scale)), max(crop_w, round(W * scale)))
    top, left = random.randint(0, size[0] - crop_h), random.randint(0, size[1] - crop_w)
    flip = aug.hflip and random.random() < 0.5

    def apply(x, mode):
        x = resize(x, size, mode)[:, top : top + crop_h, left : left + crop_w]
        return x.flip(-1) if flip else x

    out = dict(sample, rgb=apply(rgb, "bilinear"))
    if semseg is not None:
        out["semseg"] = apply(semseg[None], "nearest")[0].long()
    if depth is not None:
        out["depth"] = apply(depth, "nearest")
    return out


class CityscapesDepthSeg(Dataset):
    """
    Cityscapes-format folders:
      leftImg8bit/<split>/<city>/<frame>_leftImg8bit.png
      gtFine/<split>/<city>/<frame>_gtFine_labelIds.png  (or _labelTrainIds.png)
      disparity/<split>/<city>/<frame>_disparity.png
      camera/<split>/<city>/<frame>_camera.json          (optional)
    Returns normalized rgb, train-id labels (255 = ignore) and metric depth (0 = invalid).
    """

    def __init__(self, root, split, image_size=(256, 512), augmentation=None, tasks=("semseg", "depth")):
        self.root = Path(root)
        self.split = split
        self.image_size = tuple(image_size) if image_size else None
        self.augmentation = augmentation
        self.tasks = tuple(tasks)
        self.images = sorted((self.root / "leftImg8bit" / split).glob("*/*_leftImg8bit.png"))
        if not self.images:
            raise FileNotFoundError(f"no images under {self.root / 'leftImg8bit' / split}")

    def __len__(self):
        return len(self.images)

    def sibling(self, image_path, folder, suffix):
        frame = image_path.name.removesuffix("_leftImg8bit.png")
        return self.root / folder / self.split / image_path.parent.name / f"{frame}_{suffix}"

    def load_semseg(self, image_path):
        train_ids = self.sibling(image_path, "gtFine", "gtFine_labelTrainIds.png")
        if train_ids.is_file():
            return np.array(Image.open(train_ids), dtype=np.uint8)
        label_ids = np.array(Image.open(self.sibling(image_path, "gtFine", "gtFine_labelIds.png")), dtype=np.uint8)
        return LABEL_ID_TO_TRAIN_ID[label_ids]

    def load_depth(self, image_path):
        disparity = np.array(Image.open(self.sibling(image_path, "disparity", "disparity.png")))
        baseline, focal = read_camera(self.sibling(image_path, "camera", "camera.json"))
        return disparity_to_depth(disparity, baseline, focal)

    def __getitem__(self, index):
        image_path = self.images[index]
        sample = {"rgb": normalize_rgb(np.array(Image.open(image_path).convert("RGB"))), "index": index}
        if "semseg" in self.tasks:
            sample["semseg"] = torch.from_numpy(self.load_semseg(image_path)).long()
        if "depth" in self.tasks:
            sample["depth"] = torch.from_numpy(self.load_depth(image_path))[None]
        if self.image_size:
            sample["rgb"] = resize(sample["rgb"], self.image_size, "bilinear")
            if "semseg" in sample:
                sample["semseg"] = resize(sample["semseg"][None], self.image_size, "nearest")[0].long()
            if "depth" in sample:
                sample["depth"] = resize(sample["depth"], self.image_size, "nearest")
        if self.augmentation is not None:
            sample = augment(sample, self.augmentation)
        return sample


class RandomTensorDataset(Dataset):
    """Random inputs and labels with the same layout as CityscapesDepthSeg; only for wiring checks."""

    def __init__(self, length=8, image_size=(64, 128), tasks=("semseg", "depth")):
        self.length = length
        self.image_size = tuple(image_size)
        self.tasks = tuple(tasks)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        g = torch.Generator().manual_seed(index)
        H, W = self.image_size
        sample = {"rgb": torch.randn(3, H, W, generator=g), "index": index}
        if "semseg" in self.tasks:
            sample["semseg"] = torch.randint(0, NUM_CLASSES, (H, W), generator=g)
        if "depth" in self.tasks:
            sample["depth"] = torch.rand(1, H, W, generator=g) * 80 + 1
        return sample


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def list_frames(source):
    """A directory (sorted, recursive) or a glob pattern -> list of image paths."""
    path = Path(source)
    if path.is_dir():
        frames = sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    elif path.is_file():
        frames = [path]
    else:
        frames = sorted(Path().glob(source)) if not path.is_absolute() else sorted(Path("/").glob(str(path)[1:]))
    if not frames:
        raise FileNotFoundError(f"no frames found at {source}")
    return frames
