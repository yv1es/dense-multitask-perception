import lightning as L
import torch
from omegaconf import OmegaConf

from .data import IGNORE_INDEX, NUM_CLASSES
from .losses import MultiTaskLoss
from .metrics import DepthMetrics, SegmentationMetrics
from .models import build_model


def model_from_config(cfg):
    m = cfg.model
    return build_model(
        m.name, cfg.tasks, NUM_CLASSES,
        encoder=m.encoder, pretrained=m.pretrained, num_bins=m.num_bins, num_heads=m.num_heads, expansion=m.expansion,
    )  # fmt: skip


class DensePerceptionModule(L.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters({"config": OmegaConf.to_container(OmegaConf.create(config), resolve=True)})
        self.cfg = OmegaConf.create(self.hparams.config)
        self.tasks = tuple(self.cfg.tasks)
        self.net = model_from_config(self.cfg)
        self.loss = MultiTaskLoss(self.cfg.loss.weights, IGNORE_INDEX, self.cfg.loss.silog_gamma)
        self.seg_metrics = SegmentationMetrics(NUM_CLASSES, IGNORE_INDEX)
        self.depth_metrics = DepthMetrics()

    def forward(self, rgb):
        return self.net(rgb)

    def training_step(self, batch, _):
        losses = self.loss(self(batch["rgb"]), batch)
        self.log_dict({f"train/{k}": v for k, v in losses.items()}, prog_bar=True, batch_size=len(batch["rgb"]))
        return losses["total"]

    def validation_step(self, batch, _):
        predictions = self(batch["rgb"])
        losses = self.loss(predictions, batch)
        self.log_dict({f"val/loss_{k}": v for k, v in losses.items()}, batch_size=len(batch["rgb"]))
        if "semseg" in predictions:
            self.seg_metrics.update(predictions["semseg"].argmax(1), batch["semseg"])
        if "depth" in predictions:
            self.depth_metrics.update(predictions["depth"], batch["depth"])

    def on_validation_epoch_end(self):
        metrics = {}
        if "semseg" in self.tasks:
            metrics["val/miou"] = self.seg_metrics.compute()["miou"]
        if "depth" in self.tasks:
            metrics.update({f"val/{k}": v for k, v in self.depth_metrics.compute().items()})
        metrics["val/score"] = metrics.get("val/miou", 0.0) - metrics.get("val/si_log", 0.0)
        self.log_dict(metrics, prog_bar=True)
        self.seg_metrics.reset()
        self.depth_metrics.reset()

    def configure_optimizers(self):
        o = self.cfg.optim
        if o.name == "sgd":
            optimizer = torch.optim.SGD(self.parameters(), lr=o.lr, momentum=o.momentum, weight_decay=o.weight_decay)
        else:
            optimizer = torch.optim.Adam(self.parameters(), lr=o.lr, weight_decay=o.weight_decay)
        epochs = max(1, self.cfg.trainer.max_epochs)
        poly = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda ep: max(1e-6, (1 - ep / epochs) ** o.poly_power))
        return {"optimizer": optimizer, "lr_scheduler": poly}
