from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class GradientExtractor(nn.Module):
    """Sobel-based gradient magnitude. Outputs a 1-channel edge map per image."""

    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
        self.register_buffer('kernel', torch.cat([kx, ky], dim=0))

    def forward(self, x: Tensor) -> Tensor:
        gray = x.mean(dim=1, keepdim=True)
        grad = F.conv2d(gray, self.kernel, padding=1)
        return grad.abs().sum(dim=1, keepdim=True)


class SourceRef(nn.Module):
    """Source-reference branch: gradient → embedding at a target scale."""

    def __init__(self, channel: int) -> None:
        super().__init__()
        self.extract = GradientExtractor()
        self.proj = nn.Sequential(
            nn.Conv2d(1, channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(channel),
            nn.GELU(),
            nn.Conv2d(channel, channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(channel),
            nn.GELU(),
        )

    def forward(self, image: Tensor, size) -> Tensor:
        g = self.extract(image)
        g = F.interpolate(g, size=size, mode='bilinear', align_corners=False)
        return self.proj(g)


class RefineBlock(nn.Module):
    """Fuse (decoder_feat, skip_feat, source_ref) then refine with a residual conv block."""

    def __init__(self, channel: int) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(channel * 3, channel, 1, bias=False),
            nn.BatchNorm2d(channel),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channel, channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(channel),
            nn.GELU(),
            nn.Conv2d(channel, channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(channel),
        )
        self.act = nn.GELU()

    def forward(self, x: Tensor, skip: Tensor, sref: Tensor) -> Tensor:
        f = self.fuse(torch.cat([x, skip, sref], dim=1))
        return self.act(f + self.refine(f))


class BiRefHead(nn.Module):
    """BiRef-style pluggable decoder head (bilateral source + inner reference).

    NOT a faithful port of official BiRefNet. The official model
    (Zheng et al., 2024) is a *self-contained* architecture: encoder + decoder
    are tightly coupled, default Swin-Large backbone, ships as a single
    integrated checkpoint, trained with deep supervision and BCE+IoU+SSIM loss.

    This head only borrows the bilateral-reference idea (source-ref = image
    gradient, inner-ref = backbone skip) and adapts it to this repo's
    pluggable backbone interface (4-level pyramid, highest-res first), so it
    can be compared with UPerNet / CCASeg / Mask2Former / OneFormer on the
    same backbone × CV matrix under BCEDice loss.
    """

    def __init__(
        self,
        in_channels: List[int],
        num_classes: int,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        assert len(in_channels) >= 4, "BiRefHead expects a 4-level pyramid"

        self.lateral = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, embed_dim, 1, bias=False),
                nn.BatchNorm2d(embed_dim),
                nn.GELU(),
            ) for c in in_channels[:4]
        ])

        self.top = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

        self.sref = nn.ModuleList([SourceRef(embed_dim) for _ in range(3)])
        self.refine = nn.ModuleList([RefineBlock(embed_dim) for _ in range(3)])

        self.cls = nn.Sequential(
            nn.Dropout2d(0.1),
            nn.Conv2d(embed_dim, num_classes, 1),
        )

    def forward(self, features: List[Tensor], image: Tensor) -> Tensor:
        c1, c2, c3, c4 = features[:4]
        p1, p2, p3, p4 = (self.lateral[i](c) for i, c in enumerate([c1, c2, c3, c4]))

        x = self.top(p4)
        for i, p in enumerate([p3, p2, p1]):
            x = F.interpolate(x, size=p.shape[-2:], mode='bilinear', align_corners=False)
            s = self.sref[i](image, p.shape[-2:])
            x = self.refine[i](x, p, s)

        return self.cls(x)


if __name__ == '__main__':
    head = BiRefHead([64, 128, 256, 512], num_classes=2, embed_dim=128)
    feats = [
        torch.randn(2, 64, 128, 128),
        torch.randn(2, 128, 64, 64),
        torch.randn(2, 256, 32, 32),
        torch.randn(2, 512, 16, 16),
    ]
    img = torch.randn(2, 3, 512, 512)
    out = head(feats, img)
    print(out.shape)
