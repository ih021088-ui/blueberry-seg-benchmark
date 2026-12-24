import torch
from torch import nn, Tensor
from semseg.models.layers import DropPath


class Stem(nn.Module):
    """timm key: stem.conv. 7x7 stride-4 patch embed."""
    def __init__(self, in_ch=3, out_ch=64, kernel=7, stride=4, padding=2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, padding)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Downsample(nn.Module):
    """timm key: stages.X.downsample.conv. 3x3 stride-2 patch embed."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Pooling(nn.Module):
    def __init__(self, pool_size=3) -> None:
        super().__init__()
        self.pool = nn.AvgPool2d(pool_size, 1, pool_size // 2, count_include_pad=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.pool(x) - x


class Mlp(nn.Module):
    """1x1-conv MLP. timm keys: mlp.fc1, mlp.fc2."""
    def __init__(self, dim, hidden_dim, out_dim=None) -> None:
        super().__init__()
        out_dim = out_dim or dim
        self.fc1 = nn.Conv2d(dim, hidden_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_dim, out_dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class LayerScale(nn.Module):
    """timm key: layer_scaleN.scale (1D parameter, applied channel-wise)."""
    def __init__(self, dim, init_value=1e-5):
        super().__init__()
        self.scale = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.scale.view(1, -1, 1, 1) * x


class PoolFormerBlock(nn.Module):
    """timm key layout: norm1, token_mixer(no params), layer_scale1.scale, norm2, mlp.fc1/fc2, layer_scale2.scale."""
    def __init__(self, dim, pool_size=3, dpr=0., layer_scale_init_value=1e-5):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.token_mixer = Pooling(pool_size)
        self.layer_scale1 = LayerScale(dim, layer_scale_init_value)
        self.norm2 = nn.GroupNorm(1, dim)
        self.mlp = Mlp(dim, int(dim * 4))
        self.layer_scale2 = LayerScale(dim, layer_scale_init_value)
        self.drop_path = DropPath(dpr) if dpr > 0. else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path(self.layer_scale1(self.token_mixer(self.norm1(x))))
        x = x + self.drop_path(self.layer_scale2(self.mlp(self.norm2(x))))
        return x


class PoolFormerStage(nn.Module):
    """One stage: optional downsample + blocks. Keys: downsample (X>=1), blocks.0..N-1."""
    def __init__(self, in_ch, out_ch, depth, dpr, downsample=True):
        super().__init__()
        self.downsample = Downsample(in_ch, out_ch) if downsample else nn.Identity()
        self.blocks = nn.Sequential(*[PoolFormerBlock(out_ch, 3, dpr[j]) for j in range(depth)])

    def forward(self, x: Tensor) -> Tensor:
        x = self.downsample(x)
        x = self.blocks(x)
        return x


poolformer_settings = {
    'S24': [[4, 4, 12, 4], [64, 128, 320, 512], 0.1],
    'S36': [[6, 6, 18, 6], [64, 128, 320, 512], 0.2],
    'M36': [[6, 6, 18, 6], [96, 192, 384, 768], 0.3],
}


class PoolFormer(nn.Module):
    """PoolFormer backbone, key-compatible with timm `poolformer_*.pth`.
    Per-stage `norm{0..3}` are extra GroupNorms for segmentation heads, absent from ImageNet ckpts.
    """
    def __init__(self, model_name: str = 'S24') -> None:
        super().__init__()
        assert model_name in poolformer_settings, f"PoolFormer model name should be in {list(poolformer_settings.keys())}"
        layers, embed_dims, drop_path_rate = poolformer_settings[model_name]
        self.channels = embed_dims

        self.stem = Stem(3, embed_dims[0])

        dpr_all = [x.item() for x in torch.linspace(0, drop_path_rate, sum(layers))]
        self.stages = nn.ModuleList()
        cur = 0
        for i in range(4):
            in_ch = embed_dims[i - 1] if i > 0 else embed_dims[0]
            out_ch = embed_dims[i]
            stage_dpr = dpr_all[cur:cur + layers[i]]
            self.stages.append(PoolFormerStage(in_ch, out_ch, layers[i], stage_dpr, downsample=(i > 0)))
            cur += layers[i]

        for i in range(4):
            self.add_module(f"norm{i}", nn.GroupNorm(1, embed_dims[i]))

    def forward(self, x: Tensor):
        outs = []
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            outs.append(getattr(self, f"norm{i}")(x))
        return outs


if __name__ == '__main__':
    model = PoolFormer('S36')
    sd = torch.load('weights/poolformer_s36.pth', map_location='cpu')
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Missing: {len(missing)} | Unexpected: {len(unexpected)}")
    x = torch.randn(1, 3, 224, 224)
    for f in model(x):
        print(f.shape)
