import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet

BASIC_BLOCK_LAYOUTS = {"resnet18": (2, 2, 2, 2), "resnet34": (3, 4, 6, 3)}
PRETRAINED_WEIGHTS = {
    "resnet18": resnet.ResNet18_Weights.IMAGENET1K_V1,
    "resnet34": resnet.ResNet34_Weights.IMAGENET1K_V1,
    "resnet50": resnet.ResNet50_Weights.IMAGENET1K_V2,
    "resnet101": resnet.ResNet101_Weights.IMAGENET1K_V2,
}


class DilatedBasicBlock(nn.Module):
    """torchvision's BasicBlock refuses dilation > 1; this one allows it."""

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1, norm_layer=None):
        super().__init__()
        norm_layer = norm_layer or nn.BatchNorm2d
        self.conv1 = resnet.conv3x3(inplanes, planes, stride=stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = resnet.conv3x3(planes, planes, dilation=dilation)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


def encoder_channels(name):
    """(bottleneck channels, stride-4 skip channels) of a ResNet encoder."""
    if name in BASIC_BLOCK_LAYOUTS:
        return 512, 64
    return 2048, 256


def build_resnet(name, pretrained, dilate_last_stage):
    dilation = (False, False, dilate_last_stage)
    if name in BASIC_BLOCK_LAYOUTS:
        net = resnet.ResNet(DilatedBasicBlock, BASIC_BLOCK_LAYOUTS[name])
        for block in net.modules():
            if isinstance(block, DilatedBasicBlock):
                nn.init.zeros_(block.bn2.weight)
        if pretrained:
            net.load_state_dict(PRETRAINED_WEIGHTS[name].get_state_dict(progress=True))
        if dilate_last_stage:
            # keep stride 2 in the first conv of layer4 but widen its receptive field
            net.layer4[0].conv2.padding = (2, 2)
            net.layer4[0].conv2.dilation = (2, 2)
    else:
        weights = PRETRAINED_WEIGHTS[name] if pretrained else None
        net = getattr(resnet, name)(weights=weights, replace_stride_with_dilation=dilation)
    del net.avgpool, net.fc
    return net


class ResNetEncoder(nn.Module):
    """Returns a feature pyramid {downscale factor: features}."""

    def __init__(self, name="resnet18", pretrained=False, dilate_last_stage=True):
        super().__init__()
        self.net = build_resnet(name, pretrained, dilate_last_stage)

    def forward(self, x):
        width = x.shape[-1]
        pyramid = {1: x}
        net = self.net
        stages = [nn.Sequential(net.conv1, net.bn1, net.relu), net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4]
        for stage in stages:
            x = stage(x)
            assert width % x.shape[-1] == 0, "input size must be divisible by the encoder stride"
            pyramid[width // x.shape[-1]] = x
        return pyramid


def conv_bn_relu(in_ch, out_ch, kernel_size=1, dilation=1):
    padding = dilation * (kernel_size // 2)
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch=256, rates=(6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList(
            [conv_bn_relu(in_ch, out_ch, 1)] + [conv_bn_relu(in_ch, out_ch, 3, rate) for rate in rates]
        )
        self.image_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), conv_bn_relu(in_ch, out_ch, 1))
        self.project = conv_bn_relu(out_ch * (len(rates) + 2), out_ch, 1)

    def forward(self, x):
        pooled = F.interpolate(self.image_pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat([branch(x) for branch in self.branches] + [pooled], dim=1))


class SkipDecoder(nn.Module):
    """DeepLabv3+ decoder: upsample bottleneck to stride 4 and fuse with the stride-4 skip."""

    def __init__(self, bottleneck_ch, skip_ch, out_ch):
        super().__init__()
        self.skip_proj = conv_bn_relu(skip_ch, skip_ch, 1)
        self.fuse = conv_bn_relu(bottleneck_ch + skip_ch, out_ch, 3)

    def forward(self, bottleneck, skip):
        up = F.interpolate(bottleneck, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([up, self.skip_proj(skip)], dim=1))


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, tokens, pos_embed=None):
        B, N, C = tokens.shape
        x = self.norm(tokens)
        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
        if pos_embed is not None:
            q = q + pos_embed
        q, k, v = (t.view(B, N, self.num_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        weights = torch.softmax(q @ k.transpose(-2, -1) / self.head_dim**0.5, dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(B, N, C)
        return self.to_out(out)


class MLP(nn.Sequential):
    def __init__(self, dim, expansion=4):
        hidden = int(dim * expansion)
        super().__init__(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block over (B, N, C) tokens."""

    def __init__(self, dim, num_heads=4, expansion=4):
        super().__init__()
        self.attn = SelfAttention(dim, num_heads)
        self.mlp = MLP(dim, expansion)

    def forward(self, tokens, pos_embed=None):
        tokens = tokens + self.attn(tokens, pos_embed)
        return tokens + self.mlp(tokens)


class LatentGrid(nn.Module):
    """Pools a feature map to a sqrt(N) x sqrt(N) grid and flattens it into N latent tokens."""

    def __init__(self, num_latents=256):
        super().__init__()
        edge = round(num_latents**0.5)
        assert edge * edge == num_latents, "num_latents must be a perfect square, e.g. 256"
        self.edge = edge

    def forward(self, features):
        pooled = F.interpolate(features, size=(self.edge, self.edge), mode="bilinear", align_corners=False)
        return pooled.flatten(2).transpose(1, 2)


class AdaptiveBinsHead(nn.Module):
    """Image-adaptive depth bins: latent tokens become bin centers, pixels softly assign to them."""

    def __init__(self, dim=256, num_bins=256, num_heads=4, expansion=4, depth=3):
        super().__init__()
        self.query_conv = nn.Conv2d(dim, dim, 3, padding=1)
        self.latents = LatentGrid(num_bins)
        self.blocks = nn.Sequential(*[TransformerBlock(dim, num_heads, expansion) for _ in range(depth)])
        self.bin_value = nn.Linear(dim, 1)

    def forward(self, features):
        queries = self.query_conv(features)
        latents = self.blocks(self.latents(features))
        bin_centers = F.softplus(self.bin_value(latents)).unsqueeze(-1)  # (B, N, 1, 1), positive meters
        assignment = torch.softmax(torch.einsum("bchw,bnc->bnhw", queries, latents), dim=1)
        return (assignment * bin_centers).sum(dim=1, keepdim=True)
