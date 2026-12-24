import torch
from torch import nn, Tensor
from torch.nn import functional as F
from semseg.models.base import BaseModel


class FCNHead(nn.Module):
    def __init__(self, in_channels, channels, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(0.1)
        self.classifier = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.relu(self.bn(self.conv(x)))
        return self.classifier(self.dropout(x))


class FCN(BaseModel):
    """FCN with the repo's BaseModel/backbone API.

    Uses only the deepest feature map produced by the backbone, so it works
    with any backbone that exposes a `channels` list (ResNet, MiT, PVTv2,
    UniFormer, SwinTransformer, ConvNeXt, ...).
    """

    def __init__(
        self,
        backbone: str = "ResNet-50",
        num_classes: int = 19,
        head_channels: int = 128,
    ) -> None:
        super().__init__(backbone, num_classes)

        in_channels = getattr(self.backbone, "channels", None)
        if in_channels is None:
            raise AttributeError(
                f"Backbone '{backbone}' must expose a `channels` attribute."
            )
        last_channel = in_channels[-1] if isinstance(in_channels, (list, tuple)) else in_channels

        self.decode_head = FCNHead(last_channel, head_channels, num_classes)
        self.decode_head.apply(self._init_weights)

    def forward(self, x: Tensor) -> Tensor:
        feats = self.backbone(x)
        if isinstance(feats, (list, tuple)):
            feats = feats[-1]
        y = self.decode_head(feats)
        return F.interpolate(y, size=x.shape[2:], mode="bilinear", align_corners=False)
