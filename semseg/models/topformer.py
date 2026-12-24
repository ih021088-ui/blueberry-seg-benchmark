from torch import Tensor
from torch.nn import functional as F

from semseg.models.base import BaseModel
from semseg.models.heads import TopFormerHead


class TopFormer(BaseModel):
    def __init__(self, backbone: str = "ResNet-50", num_classes: int = 19, head_channels: int = 256) -> None:
        super().__init__(backbone, num_classes)
        self.decode_head = TopFormerHead(self.backbone.channels, num_classes, head_channels)
        self.decode_head.apply(self._init_weights)

    def forward(self, x: Tensor) -> Tensor:
        feats = self.backbone(x)
        logits = self.decode_head(feats)
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)
