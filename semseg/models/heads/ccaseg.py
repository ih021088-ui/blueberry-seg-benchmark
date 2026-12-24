from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiKernelDWConv(nn.Module):
    def __init__(self, dim: int, kernels: Sequence[int] = (3, 5, 7)) -> None:
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim, bias=False)
            for k in kernels
        ])
        self.pw = nn.Conv2d(dim, dim, 1, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = 0.0
        for conv in self.convs:
            y = y + conv(x)
        y = y / max(1, len(self.convs))
        y = self.pw(y)
        y = self.bn(y)
        return self.act(y)


class CCABlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ctx_x = MultiKernelDWConv(dim)
        self.ctx_y = MultiKernelDWConv(dim)

        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cx = self.ctx_x(x)
        cy = self.ctx_y(y)
        g = self.gate(torch.cat([cx, cy], dim=1))
        z = x + g * y
        return self.out(z)


class CCASegHead(nn.Module):
    def __init__(
        self,
        in_channels: List[int],
        num_classes: int,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        assert isinstance(in_channels, (list, tuple)) and len(in_channels) >= 4

        self.proj = nn.ModuleList([
            nn.Conv2d(in_channels[i], embed_dim, 1, bias=False) for i in range(4)
        ])

        self.fuse43 = CCABlock(embed_dim)
        self.fuse32 = CCABlock(embed_dim)
        self.fuse21 = CCABlock(embed_dim)

        self.cls = nn.Conv2d(embed_dim, num_classes, 1)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        c1, c2, c3, c4 = features[:4]

        p1 = self.proj[0](c1)
        p2 = self.proj[1](c2)
        p3 = self.proj[2](c3)
        p4 = self.proj[3](c4)

        p4u = F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        x3 = self.fuse43(p3, p4u)

        x3u = F.interpolate(x3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        x2 = self.fuse32(p2, x3u)

        x2u = F.interpolate(x2, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        x1 = self.fuse21(p1, x2u)

        return self.cls(x1)
