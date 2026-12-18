import sys
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .data import Augmentation, CityscapesDepthSeg, RandomTensorDataset
from .module import DensePerceptionModule

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(argv):
    """`python -m dense_perception.train [configs/x.yaml ...] key=value ...`: yaml files merge left to right, then overrides."""
    files = [a for a in argv if a.endswith((".yaml", ".yml"))]
    overrides = [a for a in argv if a not in files]
    cfg = OmegaConf.load(DEFAULT_CONFIG)
    for path in files:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))


def make_datasets(cfg):
    d = cfg.data
    if d.random_tensors:
        return RandomTensorDataset(8, d.image_size, cfg.tasks), RandomTensorDataset(4, d.image_size, cfg.tasks)
    aug = Augmentation(tuple(d.crop_size), tuple(d.scale_range), d.hflip)
    train = CityscapesDepthSeg(d.root, d.train_split, d.image_size, aug, cfg.tasks)
    val = CityscapesDepthSeg(d.root, d.val_split, d.image_size, None, cfg.tasks)
    return train, val


def main(argv=None):
    cfg = load_config(sys.argv[1:] if argv is None else argv)
    L.seed_everything(cfg.trainer.seed)
    train_set, val_set = make_datasets(cfg)
    loader = dict(batch_size=cfg.data.batch_size, num_workers=cfg.data.workers, persistent_workers=cfg.data.workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader)
    val_loader = DataLoader(val_set, shuffle=False, **loader)

    module = DensePerceptionModule(cfg)
    run_name = cfg.trainer.run_name or f"{cfg.model.name}_{'_'.join(cfg.tasks)}"
    logger = CSVLogger(cfg.trainer.out_dir, name=run_name)
    checkpoint = ModelCheckpoint(monitor="val/score", mode="max", save_last=True, filename="best-{epoch:02d}")
    trainer = L.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=cfg.trainer.accelerator,
        precision=cfg.trainer.precision,
        fast_dev_run=cfg.trainer.fast_dev_run,
        default_root_dir=cfg.trainer.out_dir,
        logger=logger,
        callbacks=[checkpoint, LearningRateMonitor("epoch")],
        log_every_n_steps=10,
    )
    print(OmegaConf.to_yaml(cfg))
    trainer.fit(module, train_loader, val_loader)
    return trainer


if __name__ == "__main__":
    main()
