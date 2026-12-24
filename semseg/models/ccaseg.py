import torch.nn.functional as F
from torch import Tensor

from semseg.models.base import BaseModel
from semseg.models.heads.ccaseg import CCASegHead


class CCASeg(BaseModel):
    """CCASeg model wrapper following this repo's BaseModel/backbone API."""

    def __init__(
        self,
        backbone: str = "ResNet-50",
        num_classes: int = 19,
        embed_dim: int = 256,
    ) -> None:
        super().__init__(backbone, num_classes)

        in_channels = getattr(self.backbone, "channels", None)
        if in_channels is None:
            raise AttributeError("Backbone must expose `channels` like [c1,c2,c3,c4].")

        self.decode_head = CCASegHead(
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
        )

        self.decode_head.apply(self._init_weights)

    def init_pretrained(self, pretrained: str = None) -> None:
        super().init_pretrained(pretrained)

    def forward(self, x: Tensor) -> Tensor:
        feats = self.backbone(x)
        logits = self.decode_head(feats)
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)
