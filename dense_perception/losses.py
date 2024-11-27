import torch
import torch.nn.functional as F
from torch import nn


class SILogLoss(nn.Module):
    """Scale-invariant log loss: sqrt(mean(d^2) - (1 - gamma) * mean(d)^2) with d = log(gt) - log(pred)."""

    def __init__(self, gamma=0.15, eps=1e-5):
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def forward(self, pred, target):
        pred, target = pred.float().squeeze(1), target.float().squeeze(1)
        valid = (target > self.eps) & (pred > self.eps)
        if not valid.any():
            return pred.sum() * 0.0
        d = target[valid].log() - pred[valid].log()
        return torch.sqrt((d**2).mean() + (self.gamma - 1) * d.mean() ** 2 + 1e-12)


class MultiTaskLoss(nn.Module):
    def __init__(self, weights, ignore_index=255, silog_gamma=0.15):
        super().__init__()
        self.weights = dict(weights)
        self.ignore_index = ignore_index
        self.silog = SILogLoss(silog_gamma)

    def forward(self, predictions, batch):
        terms = {}
        if "semseg" in predictions:
            terms["semseg"] = F.cross_entropy(predictions["semseg"].float(), batch["semseg"], ignore_index=self.ignore_index)
        if "depth" in predictions:
            terms["depth"] = self.silog(predictions["depth"], batch["depth"])
        terms["total"] = sum(self.weights.get(task, 1.0) * value for task, value in terms.items())
        return terms
