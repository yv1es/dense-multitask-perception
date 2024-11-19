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
