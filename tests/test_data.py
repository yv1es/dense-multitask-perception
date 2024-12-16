import json

import numpy as np
import torch
from PIL import Image

from dense_perception.data import Augmentation, CityscapesDepthSeg, RandomTensorDataset, disparity_to_depth, list_frames


def write_fake_cityscapes(root, split="val", city="aachen", frames=2, size=(64, 128)):
    H, W = size
    for i in range(frames):
        stem = f"{city}_000000_{i:06d}"
        for folder in ("leftImg8bit", "gtFine", "disparity", "camera"):
            (root / folder / split / city).mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(root / "leftImg8bit" / split / city / f"{stem}_leftImg8bit.png")
        label_ids = np.full((H, W), 7, np.uint8)  # road
        label_ids[: H // 2] = 23  # sky
        label_ids[0, 0] = 0  # unlabeled
        Image.fromarray(label_ids).save(root / "gtFine" / split / city / f"{stem}_gtFine_labelIds.png")
        disparity = np.full((H, W), 256 * 20 + 1, np.uint16)
        disparity[:, :4] = 0
        Image.fromarray(disparity).save(root / "disparity" / split / city / f"{stem}_disparity.png")
        camera = {"extrinsic": {"baseline": 0.2}, "intrinsic": {"fx": 2000.0}}
        (root / "camera" / split / city / f"{stem}_camera.json").write_text(json.dumps(camera))


def test_disparity_to_depth():
    depth = disparity_to_depth(np.array([[0, 1, 256 * 10 + 1]], np.uint16), baseline_m=0.2, focal_px=1000.0)
    np.testing.assert_allclose(depth, [[0.0, 0.0, 20.0]])


def test_cityscapes_loader(tmp_path):
    write_fake_cityscapes(tmp_path)
    ds = CityscapesDepthSeg(tmp_path, "val", image_size=(32, 64))
    sample = ds[0]
    assert len(ds) == 2
    assert sample["rgb"].shape == (3, 32, 64)
    assert set(sample["semseg"].unique().tolist()) <= {0, 10, 255}
    assert sample["semseg"][-1, -1] == 0 and sample["semseg"][0, -1] == 10
    assert torch.isclose(sample["depth"][0, 0, -1], torch.tensor(0.2 * 2000.0 / 20))
    assert sample["depth"][0, 0, 0] == 0


def test_augmentation_shapes(tmp_path):
    write_fake_cityscapes(tmp_path, split="train")
    ds = CityscapesDepthSeg(tmp_path, "train", image_size=(64, 128), augmentation=Augmentation((32, 48)))
    for _ in range(5):
        s = ds[0]
        assert s["rgb"].shape == (3, 32, 48) and s["semseg"].shape == (32, 48) and s["depth"].shape == (1, 32, 48)
        assert s["semseg"].dtype == torch.long


def test_random_tensor_dataset():
    s = RandomTensorDataset(2, (16, 32))[1]
    assert s["rgb"].shape == (3, 16, 32) and s["depth"].min() > 0


def test_list_frames(tmp_path):
    write_fake_cityscapes(tmp_path, frames=3)
    assert len(list_frames(tmp_path / "leftImg8bit")) == 3
