import torch
import torch.nn.functional as F
from torch import Tensor

from semseg.models.base import BaseModel
from semseg.models.heads.birefnet import BiRefHead


class BiRefNet(BaseModel):
    """BiRef-style model — pluggable-backbone adaptation of bilateral reference.

    NOT a faithful port of official BiRefNet (Zheng et al., 2024). The original
    is a self-contained model with a default Swin-Large backbone, deep
    supervision, and BCE+IoU+SSIM loss — distributed as a single integrated
    checkpoint. This wrapper only borrows the bilateral-reference idea and
    plugs it onto this repo's BaseModel/backbone API so it can be benchmarked
    head-to-head with UPerNet / CCASeg / Mask2Former / OneFormer.

    Bilateral reference, per upsampling stage:
      * source reference: image-gradient features re-scaled to the stage
      * inner reference: skip connection from the matching backbone level
    """

    def __init__(
        self,
        backbone: str = "ResNet-50",
        num_classes: int = 2,
        embed_dim: int = 128,
    ) -> None:
        super().__init__(backbone, num_classes)

        in_channels = getattr(self.backbone, "channels", None)
        if in_channels is None:
            with torch.no_grad():
                dummy = torch.randn(1, 3, 512, 512)
                feats = self.backbone(dummy)
                if not isinstance(feats, (list, tuple)):
                    feats = [feats]
                in_channels = [f.shape[1] for f in feats]

        self.decode_head = BiRefHead(
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
        )
        self.decode_head.apply(self._init_weights)

    def init_pretrained(self, pretrained: str = None) -> None:
        super().init_pretrained(pretrained)

    def forward(self, x: Tensor) -> Tensor:
        feats = self.backbone(x)
        if not isinstance(feats, (list, tuple)):
            feats = [feats]
        logits = self.decode_head(feats, x)
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)
