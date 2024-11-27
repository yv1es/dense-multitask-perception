import math

import torch

from dense_perception.losses import MultiTaskLoss, SILogLoss
from dense_perception.metrics import DepthMetrics, SegmentationMetrics, depth_errors


def test_silog_is_scale_invariant_with_gamma_zero():
    torch.manual_seed(0)
    gt = torch.rand(2, 1, 8, 8) * 50 + 1
    loss = SILogLoss(gamma=0.0)
    assert loss(gt * 3.0, gt).item() < 2e-3
    assert loss(gt * torch.rand_like(gt), gt).item() > 0.1


def test_silog_known_value():
    gt = torch.ones(1, 1, 1, 2)
    pred = torch.tensor([[[[1.0, math.e]]]])  # d = [0, -1]
    expected = math.sqrt(0.5 + (0.15 - 1) * 0.25)
    assert abs(SILogLoss(0.15)(pred, gt).item() - expected) < 1e-5


def test_silog_ignores_invalid_pixels():
    gt = torch.tensor([[[[10.0, 0.0]]]])
    pred = torch.tensor([[[[10.0, 123.0]]]])
    assert SILogLoss()(pred, gt).item() < 1e-4


def test_multitask_loss_weights_and_ignore():
    logits = torch.zeros(1, 3, 2, 2, requires_grad=True)
    labels = torch.tensor([[[0, 1], [255, 255]]])
    depth = torch.full((1, 1, 2, 2), 5.0)
    losses = MultiTaskLoss({"semseg": 0.5, "depth": 0.5})({"semseg": logits, "depth": depth}, {"semseg": labels, "depth": depth})
    assert abs(losses["semseg"].item() - math.log(3)) < 1e-5
    assert abs(losses["total"].item() - 0.5 * math.log(3)) < 1e-4
    losses["total"].backward()


def test_miou():
    metrics = SegmentationMetrics(num_classes=3)
    gt = torch.tensor([[0, 0, 1, 1, 2, 255]])
    pred = torch.tensor([[0, 1, 1, 1, 2, 0]])
    metrics.update(pred, gt)
    iou = metrics.compute()["iou_per_class"]
    assert [round(v, 4) for v in iou] == [50.0, round(200 / 3, 4), 100.0]
    assert abs(metrics.compute()["miou"] - (50 + 200 / 3 + 100) / 3) < 1e-6


def test_depth_errors():
    gt = torch.tensor([[10.0, 20.0, 0.0]])
    perfect = depth_errors(gt.clone(), gt)
    assert perfect["abs_rel"] == 0 and perfect["si_log"] < 1e-6 and perfect["delta1"] == 100
    scaled = depth_errors(gt * 2, gt)
    assert abs(scaled["abs_rel"] - 1.0) < 1e-9
    assert scaled["si_log"] < 1e-5 and scaled["delta1"] == 0
    metrics = DepthMetrics()
    metrics.update(torch.stack([gt * 2, gt])[:, None], torch.stack([gt, gt])[:, None])
    assert abs(metrics.compute()["abs_rel"] - 0.5) < 1e-9
