import torch


class SegmentationMetrics:
    """Accumulates a confusion matrix over batches; reports per-class and mean IoU in percent."""

    def __init__(self, num_classes, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.confusion = torch.zeros(self.num_classes, self.num_classes, dtype=torch.long)

    @torch.no_grad()
    def update(self, pred_labels, gt_labels):
        valid = gt_labels != self.ignore_index
        pairs = gt_labels[valid].long() * self.num_classes + pred_labels[valid].long()
        counts = torch.bincount(pairs.cpu(), minlength=self.num_classes**2)
        self.confusion += counts.view(self.num_classes, self.num_classes)

    def compute(self):
        conf = self.confusion.double()
        tp = conf.diag()
        union = conf.sum(0) + conf.sum(1) - tp
        present = union > 0
        iou = 100 * tp / union.clamp(min=1)
        return {"miou": iou[present].mean().item() if present.any() else 0.0, "iou_per_class": iou.tolist()}


def depth_errors(pred, gt, min_depth=1e-3):
    """Standard monocular depth errors for one image, over pixels with valid ground truth."""
    valid = gt > min_depth
    if not valid.any():
        return None
    pred = pred[valid].double().clamp(min=0.01)
    gt = gt[valid].double().clamp(min=0.01)
    log_diff = gt.log() - pred.log()
    ratio = torch.maximum(gt / pred, pred / gt)
    return {
        "si_log": 100 * torch.sqrt((log_diff**2).mean() - log_diff.mean() ** 2).item(),
        "abs_rel": ((gt - pred).abs() / gt).mean().item(),
        "sq_rel": ((gt - pred) ** 2 / gt).mean().item(),
        "rmse": torch.sqrt(((gt - pred) ** 2).mean()).item(),
        "log_rmse": torch.sqrt((log_diff**2).mean()).item(),
        "delta1": 100 * (ratio < 1.25).double().mean().item(),
        "delta2": 100 * (ratio < 1.25**2).double().mean().item(),
        "delta3": 100 * (ratio < 1.25**3).double().mean().item(),
    }


class DepthMetrics:
    """Per-image depth errors averaged over the dataset."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sums = {}
        self.count = 0

    @torch.no_grad()
    def update(self, pred, gt):
        for p, g in zip(pred.squeeze(1), gt.squeeze(1)):
            errors = depth_errors(p, g)
            if errors is None:
                continue
            for key, value in errors.items():
                self.sums[key] = self.sums.get(key, 0.0) + value
            self.count += 1

    def compute(self):
        return {key: value / max(self.count, 1) for key, value in self.sums.items()}
