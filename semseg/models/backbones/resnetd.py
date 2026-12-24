import torch
from torch import nn, Tensor
from torch.nn import functional as F


class BasicBlock(nn.Module):
    """2 Layer No Expansion Block
    """
    expansion: int = 1
    def __init__(self, c1, c2, s=1, d=1, downsample= None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c1, c2, 3, s, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c2)
        self.conv2 = nn.Conv2d(c2, c2, 3, 1, d, d, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        return F.relu(out)


class Bottleneck(nn.Module):
    """3 Layer 4x Expansion Block
    """
    expansion: int = 4
    def __init__(self, c1, c2, s=1, d=1, downsample=None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c1, c2, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(c2)
        self.conv2 = nn.Conv2d(c2, c2, 3, s, d, d, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c2 * self.expansion, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(c2 * self.expansion)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        return F.relu(out)


resnetd_settings = {
    '18': [BasicBlock, [2, 2, 2, 2], [64, 128, 256, 512]],
    '50': [Bottleneck, [3, 4, 6, 3], [256, 512, 1024, 2048]],
    '101': [Bottleneck, [3, 4, 23, 3], [256, 512, 1024, 2048]]
}


class ResNetD(nn.Module):
    """timm-compatible ResNet-D backbone (e.g. checkpoint `resnet50d.pth`).
    Stem: 3x3 deep stem (32 -> 32 -> 64) named `conv1` + external `bn1` + ReLU + MaxPool.
    Downsample: AvgPool -> 1x1 Conv(stride=1) -> BN (the defining trait of ResNet-D).
    """
    def __init__(self, model_name: str = '50') -> None:
        super().__init__()
        assert model_name in resnetd_settings.keys(), f"ResNetD model name should be in {list(resnetd_settings.keys())}"
        block, depths, channels = resnetd_settings[model_name]

        self.inplanes = 64
        self.channels = channels

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 1, 1, bias=False),
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)

        self.layer1 = self._make_layer(block, 64, depths[0], s=1)
        self.layer2 = self._make_layer(block, 128, depths[1], s=2)
        self.layer3 = self._make_layer(block, 256, depths[2], s=2, d=2)
        self.layer4 = self._make_layer(block, 512, depths[3], s=2, d=4)


    def _make_layer(self, block, planes, depth, s=1, d=1) -> nn.Sequential:
        downsample = None

        if s != 1 or self.inplanes != planes * block.expansion:
            avg = nn.AvgPool2d(s, s, ceil_mode=True, count_include_pad=False) if s > 1 else nn.Identity()
            downsample = nn.Sequential(
                avg,
                nn.Conv2d(self.inplanes, planes * block.expansion, 1, 1, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = nn.Sequential(
            block(self.inplanes, planes, s, d, downsample=downsample),
            *[block(planes * block.expansion, planes, d=d) for _ in range(1, depth)]
        )
        self.inplanes = planes * block.expansion
        return layers


    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.relu(self.bn1(x))
        x = self.maxpool(x)        # [1, 64, H/4, W/4]
        x1 = self.layer1(x)        # [1, 256, H/4, W/4]
        x2 = self.layer2(x1)       # [1, 512, H/8, W/8]
        x3 = self.layer3(x2)       # [1, 1024, H/16, W/16]
        x4 = self.layer4(x3)       # [1, 2048, H/32, W/32]
        return x1, x2, x3, x4


if __name__ == '__main__':
    model = ResNetD('50')
    sd = torch.load('weights/resnet50d.pth', map_location='cpu')
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f'Missing: {len(missing)}, Unexpected: {len(unexpected)}')
    x = torch.zeros(1, 3, 224, 224)
    outs = model(x)
    for y in outs:
        print(y.shape)
