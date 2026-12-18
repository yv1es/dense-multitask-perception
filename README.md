<h1 align="center">Dense Multitask Perception</h1>

<p align="center"><b>Semantic segmentation and metric depth from a single driving image, with one network.</b></p>

<!-- DEMO GIF PLACEHOLDER: replace with media/demo.gif once a trained checkpoint exists.
     Render it with: pixi run infer --checkpoint <ckpt> --input <frame dir> --gif media/demo.gif -->
> **Demo GIF: coming soon.** It will show RGB | segmentation | depth panels on a driving sequence,
> rendered by `pixi run infer` from a trained checkpoint. No checkpoint is published yet.

![Hybrid architecture](media/architecture.png)

A shared ResNet encoder with a dilated last stage feeds DeepLabv3+ style context modules (ASPP plus a
stride-4 skip decoder) and two task heads. Semantic labels come from a small convolutional head. Depth
comes from an **adaptive-bins head**: the decoder features are pooled into a 16x16 grid of latent tokens,
a few transformer blocks mix them, each token becomes a depth bin center in meters, and every pixel picks
a soft mixture of bins by query-token similarity. Depth is trained with the scale-invariant log loss
(SI-log), segmentation with cross-entropy, both on Cityscapes-format data.

## Models

| name | what it is |
| --- | --- |
| `deeplabv3p` | DeepLabv3+: ASPP + skip decoder, one 1x1 conv predicts every task's channels |
| `deeplabv3p_multitask` | shared encoder, a separate ASPP + decoder per task |
| `adaptive_depth` | depth only, adaptive-bins head on top of the skip decoder |
| `hybrid` | shared ASPP + decoder, conv segmentation head next to the adaptive-bins depth head |
| `multitask_transformer` | shared latent tokens, one transformer per task; pixel-token similarity drives both heads |

## Install

```bash
git clone https://github.com/yv1es/dense-multitask-perception && cd dense-multitask-perception
pixi install            # CPU
pixi install -e cuda    # CUDA 12 build of PyTorch (Linux)
```

## Quick start

```bash
pixi run test           # forward/backward for every model, loss + metric unit tests, data loader, panels
pixi run train-check    # two training steps on random tensors: checks the loop, trains nothing
pixi run diagram        # redraw media/architecture.png
```

## Data

Any dataset in Cityscapes layout works: `leftImg8bit/` images, `gtFine/` label ids (mapped to the
19 evaluation classes, everything else ignored), `disparity/` 16-bit stereo disparity and optionally
`camera/` json. Depth in meters is `baseline * fx / disparity`; pixels without disparity are ignored by
the loss and the metrics.

```
data/cityscapes/
  leftImg8bit/{train,val}/<city>/<frame>_leftImg8bit.png
  gtFine/{train,val}/<city>/<frame>_gtFine_labelIds.png
  disparity/{train,val}/<city>/<frame>_disparity.png
  camera/{train,val}/<city>/<frame>_camera.json
```

## Train

Config is plain YAML ([configs/default.yaml](configs/default.yaml)); extra yaml files and `key=value`
overrides are merged on top.

```bash
pixi run train data.root=data/cityscapes model.name=hybrid model.encoder=resnet34
pixi run -e cuda train data.root=data/cityscapes trainer.precision=16-mixed
```

Checkpoints and a CSV log land in `runs/<model>_<tasks>/`. Validation reports mIoU, SI-log, abs-rel,
RMSE and the delta thresholds.

## Inference

```bash
pixi run infer --checkpoint runs/hybrid_semseg_depth/version_0/checkpoints/last.ckpt \
               --input path/to/frames --video demo.mp4 --gif demo.gif
```

Writes one RGB | segmentation overlay | depth colormap panel per frame and, optionally, an mp4 and a
looping GIF of the sequence.

## Results

Validation numbers from the original training runs, on a held-out 2,500-image split of synthetic street
scenes in Cityscapes label format (19 classes), ResNet-18 encoder, ImageNet init. mIoU in percent;
SI-log is `100 * sqrt(mean(d^2) - mean(d)^2)` with `d = log(gt) - log(pred)`, averaged over images.

| model | mIoU (%) ↑ | SI-log ↓ |
| --- | ---: | ---: |
| DeepLabv3+ baseline, segmentation only | 76.95 | |
| + dilated last encoder stage | 83.75 | |
| + ASPP (rates 6/12/18) and skip decoder | 85.46 | |
| `deeplabv3p`, joint segmentation + depth | 85.36 | 17.98 |
| `deeplabv3p_multitask` | **85.71** | 17.75 |
| `adaptive_depth`, depth only | | 16.71 |
| `hybrid` | 84.60 | **16.31** |

The adaptive-bins head gives the clearest gain on depth; the hybrid keeps segmentation within about a
point of the best model while having the lowest depth error. These runs predate the port to this
codebase (current PyTorch / Lightning, small head cleanups), so no checkpoint here reproduces them yet.

## Layout

```
dense_perception/
  layers.py     encoder, ASPP, skip decoder, transformer blocks, adaptive-bins head
  models.py     the five model variants + build_model
  losses.py     SI-log and the weighted multitask loss
  metrics.py    mIoU, SI-log / abs-rel / RMSE / delta
  data.py       Cityscapes-format loader, disparity -> depth, augmentation
  module.py     Lightning module
  train.py      training entry point
  infer.py      panels, mp4 and GIF from a checkpoint
  vis.py        colormaps, panel composition, ffmpeg encoding
  diagram.py    renders media/architecture.png
configs/        default.yaml (full training setup), smoke.yaml (tiny CPU run on random tensors)
tests/          models, losses and metrics, data loading, train/infer wiring
```

Began as a course project and extended.

## License

MIT
