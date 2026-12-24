import torch
import torch.nn.functional as F
from torch import Tensor

from semseg.models.base import BaseModel
from semseg.models.heads.mask2former_semantic import Mask2FormerSemanticHead


class Mask2Former(BaseModel):
    """
    Semantic-only Mask2Former-style model that fits this repo's BaseModel/backbone API.
    """

    def __init__(
        self,
        backbone: str = "ResNet-50",
        num_classes: int = 19,
        hidden_dim: int = 256,
        num_queries: int = 100,
        num_decoder_layers: int = 6,
    ) -> None:
        super().__init__(backbone, num_classes)

        in_channels = getattr(self.backbone, "channels", None)
        if in_channels is None:
            raise AttributeError("Backbone must expose `channels` list like [c1,c2,c3,c4].")

        self.decode_head = Mask2FormerSemanticHead(
            in_channels=in_channels,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            num_decoder_layers=num_decoder_layers,
            use_task_token=False,
        )

        self.decode_head.apply(self._init_weights)

    def init_pretrained(self, pretrained: str = None) -> None:
        # Keep the repo's default behavior for backbone-only loading
        super().init_pretrained(pretrained)

    def forward(self, x: Tensor) -> Tensor:
        feats = self.backbone(x)
        logits = self.decode_head(feats)
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)
