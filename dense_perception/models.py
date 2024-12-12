import torch
import torch.nn.functional as F
from torch import nn

from .layers import ASPP, AdaptiveBinsHead, LatentGrid, ResNetEncoder, SkipDecoder, TransformerBlock, conv_bn_relu, encoder_channels

SEMSEG = "semseg"
DEPTH = "depth"
DEPTH_RANGE_M = (0.1, 300.0)


def upsample_to(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def log_depth_to_meters(log_depth):
    return log_depth.exp().clamp(*DEPTH_RANGE_M)


class DenseModel(nn.Module):
    """Base: shared ResNet encoder, subclasses map the feature pyramid to {task: prediction}."""

    def __init__(self, outputs, encoder="resnet18", pretrained=False):
        super().__init__()
        self.outputs = dict(outputs)
        self.encoder = ResNetEncoder(encoder, pretrained)
        self.bottleneck_ch, self.skip_ch = encoder_channels(encoder)

    def forward(self, rgb):
        pyramid = self.encoder(rgb)
        bottleneck = pyramid[max(pyramid)]
        predictions = self.decode(bottleneck, pyramid[4])
        return {task: upsample_to(pred, rgb.shape[-2:]) for task, pred in predictions.items()}

    def decode(self, bottleneck, skip_4x):
        raise NotImplementedError


class DeepLabV3Plus(DenseModel):
    """One ASPP + decoder; all task channels are predicted by a single 1x1 conv."""

    def __init__(self, outputs, encoder="resnet18", pretrained=False, **_):
        super().__init__(outputs, encoder, pretrained)
        self.aspp = ASPP(self.bottleneck_ch, 256)
        self.decoder = SkipDecoder(256, self.skip_ch, 256)
        self.predict = nn.Conv2d(256, sum(self.outputs.values()), 1)

    def decode(self, bottleneck, skip_4x):
        stacked = self.predict(self.decoder(self.aspp(bottleneck), skip_4x))
        chunks = torch.split(stacked, list(self.outputs.values()), dim=1)
        out = dict(zip(self.outputs, chunks))
        if DEPTH in out:
            out[DEPTH] = log_depth_to_meters(out[DEPTH])
        return out


class DeepLabV3PlusMultiTask(DenseModel):
    """Shared encoder, a separate ASPP + decoder per task."""

    def __init__(self, outputs, encoder="resnet18", pretrained=False, **_):
        super().__init__(outputs, encoder, pretrained)
        self.aspp = nn.ModuleDict({task: ASPP(self.bottleneck_ch, 256) for task in self.outputs})
        self.decoder = nn.ModuleDict({task: SkipDecoder(256, self.skip_ch, 256) for task in self.outputs})
        self.predict = nn.ModuleDict({task: nn.Conv2d(256, ch, 1) for task, ch in self.outputs.items()})

    def decode(self, bottleneck, skip_4x):
        out = {}
        for task in self.outputs:
            features = self.decoder[task](self.aspp[task](bottleneck), skip_4x)
            out[task] = self.predict[task](features)
        if DEPTH in out:
            out[DEPTH] = log_depth_to_meters(out[DEPTH])
        return out


class AdaptiveDepth(DenseModel):
    """Depth only: decoder features -> transformer over latent tokens -> image-adaptive depth bins."""

    def __init__(self, outputs, encoder="resnet18", pretrained=False, num_bins=256, num_heads=4, expansion=4, **_):
        assert set(outputs) == {DEPTH}, "AdaptiveDepth predicts depth only"
        super().__init__(outputs, encoder, pretrained)
        self.decoder = SkipDecoder(self.bottleneck_ch, self.skip_ch, 256)
        self.bins = AdaptiveBinsHead(256, num_bins, num_heads, expansion)

    def decode(self, bottleneck, skip_4x):
        return {DEPTH: self.bins(self.decoder(bottleneck, skip_4x))}


class Hybrid(DenseModel):
    """Shared ASPP + decoder; convolutional segmentation head next to an adaptive-bins depth head."""

    def __init__(self, outputs, encoder="resnet18", pretrained=False, num_bins=256, num_heads=4, expansion=4, **_):
        super().__init__(outputs, encoder, pretrained)
        self.aspp = ASPP(self.bottleneck_ch, 256)
        self.decoder = SkipDecoder(256, self.skip_ch, 256)
        self.semseg_head = nn.Sequential(conv_bn_relu(256, 256, 3), nn.Conv2d(256, self.outputs[SEMSEG], 1))
        self.depth_head = AdaptiveBinsHead(256, num_bins, num_heads, expansion)

    def decode(self, bottleneck, skip_4x):
        features = self.decoder(self.aspp(bottleneck), skip_4x)
        return {SEMSEG: self.semseg_head(features), DEPTH: self.depth_head(features)}


class MultiTaskTransformer(DenseModel):
    """Shared latent tokens, one transformer per task; pixel-latent similarity drives both heads."""

    def __init__(self, outputs, encoder="resnet18", pretrained=False, num_bins=256, num_heads=4, expansion=4, **_):
        super().__init__(outputs, encoder, pretrained)
        dim = 256
        self.decoder = SkipDecoder(self.bottleneck_ch, self.skip_ch, dim)
        self.latents = LatentGrid(num_bins)
        self.query_conv = nn.ModuleDict({task: nn.Conv2d(dim, dim, 3, padding=1) for task in self.outputs})
        self.blocks = nn.ModuleDict(
            {task: nn.Sequential(*[TransformerBlock(dim, num_heads, expansion) for _ in range(3)]) for task in self.outputs}
        )
        self.bin_value = nn.Linear(dim, 1)
        self.semseg_from_similarity = nn.Conv2d(num_bins, self.outputs[SEMSEG], 3, padding=1)

    def decode(self, bottleneck, skip_4x):
        features = self.decoder(bottleneck, skip_4x)
        shared_latents = self.latents(features)
        out = {}
        for task in self.outputs:
            queries = self.query_conv[task](features)
            latents = self.blocks[task](shared_latents)
            similarity = torch.einsum("bchw,bnc->bnhw", queries, latents)
            if task == DEPTH:
                bin_centers = F.softplus(self.bin_value(latents)).unsqueeze(-1)
                out[task] = (similarity.softmax(dim=1) * bin_centers).sum(dim=1, keepdim=True)
            else:
                out[task] = self.semseg_from_similarity(similarity)
        return out


MODELS = {
    "deeplabv3p": DeepLabV3Plus,
    "deeplabv3p_multitask": DeepLabV3PlusMultiTask,
    "adaptive_depth": AdaptiveDepth,
    "hybrid": Hybrid,
    "multitask_transformer": MultiTaskTransformer,
}
TASKS_OF = {"adaptive_depth": (DEPTH,), "hybrid": (SEMSEG, DEPTH), "multitask_transformer": (SEMSEG, DEPTH)}


def build_model(name, tasks, num_classes, **kwargs):
    if name in TASKS_OF and tuple(tasks) != TASKS_OF[name]:
        raise ValueError(f"model '{name}' needs tasks {list(TASKS_OF[name])}, got {list(tasks)}")
    outputs = {task: num_classes if task == SEMSEG else 1 for task in tasks}
    return MODELS[name](outputs, **kwargs)
