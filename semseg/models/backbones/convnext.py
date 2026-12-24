import torch
from torch import nn, Tensor
from semseg.models.layers import DropPath


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm (matches timm's `LayerNorm2d`).
    Used in stem and per-stage downsample. Keys: weight, bias (shape: [num_channels]).
    """
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class Mlp(nn.Module):
    """timm key naming: mlp.fc1 / mlp.fc2 (Linear, applied in NHWC)."""
    def __init__(self, dim, mult=4):
        super().__init__()
        hidden = int(dim * mult)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """ConvNeXt V1 block (timm key naming).
    Keys per block: conv_dw, norm, mlp.fc1, mlp.fc2, gamma.
    """
    def __init__(self, dim, dpr=0., init_value=1e-6):
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, mult=4)
        self.gamma = nn.Parameter(init_value * torch.ones(dim), requires_grad=True) if init_value > 0 else None
        self.drop_path = DropPath(dpr) if dpr > 0. else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.mlp(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        return shortcut + self.drop_path(x)


class ConvNeXtStage(nn.Module):
    """One stage: optional downsample (LayerNorm2d -> 2x2 Conv stride 2) + blocks Sequential.
    Keys: downsample.0/.1 (if downsample=True), blocks.0..N-1.
    """
    def __init__(self, in_ch, out_ch, depth, dpr, downsample=True):
        super().__init__()
        if downsample:
            self.downsample = nn.Sequential(
                LayerNorm2d(in_ch),
                nn.Conv2d(in_ch, out_ch, 2, 2),
            )
        else:
            self.downsample = nn.Identity()
        self.blocks = nn.Sequential(*[Block(out_ch, dpr[j]) for j in range(depth)])

    def forward(self, x: Tensor) -> Tensor:
        x = self.downsample(x)
        x = self.blocks(x)
        return x


convnext_settings = {
    'T': [[3, 3, 9, 3], [96, 192, 384, 768], 0.1],
    'S': [[3, 3, 27, 3], [96, 192, 384, 768], 0.4],
    'B': [[3, 3, 27, 3], [128, 256, 512, 1024], 0.5],
    'L': [[3, 3, 27, 3], [192, 384, 768, 1536], 0.5],
}


class ConvNeXt(nn.Module):
    """ConvNeXt V1 backbone (timm key-compatible).
    Loads cleanly from `convnext_{tiny,small,base,large}.pth` produced by timm.
    The per-stage `norm{0..3}` modules are extra LayerNorm2d layers for segmentation
    heads and are absent from ImageNet checkpoints (initialized fresh, as intended).
    """
    def __init__(self, model_name: str = 'T') -> None:
        super().__init__()
        if '-' in model_name:
            model_name = model_name.split('-')[-1]
        assert model_name in convnext_settings, f"ConvNeXt model name should be in {list(convnext_settings.keys())}"
        depths, embed_dims, drop_path_rate = convnext_settings[model_name]
        self.channels = embed_dims

        self.stem = nn.Sequential(
            nn.Conv2d(3, embed_dims[0], 4, 4),
            LayerNorm2d(embed_dims[0]),
        )

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.stages = nn.ModuleList()
        cur = 0
        for i in range(4):
            in_ch = embed_dims[i - 1] if i > 0 else embed_dims[0]
            out_ch = embed_dims[i]
            stage_dpr = dpr[cur:cur + depths[i]]
            self.stages.append(ConvNeXtStage(in_ch, out_ch, depths[i], stage_dpr, downsample=(i > 0)))
            cur += depths[i]

        for i in range(4):
            self.add_module(f"norm{i}", LayerNorm2d(embed_dims[i]))

    def forward(self, x: Tensor):
        outs = []
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            outs.append(getattr(self, f"norm{i}")(x))
        return outs

    def init_weights(self, pretrained=None):
        if pretrained:
            print(f"Loading ConvNeXt weights from: {pretrained}")
            state_dict = torch.load(pretrained, map_location='cpu')
            if isinstance(state_dict, dict) and 'model' in state_dict:
                state_dict = state_dict['model']
            if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            self.load_state_dict(state_dict, strict=False)


def convnext_tiny(pretrained=None, **kwargs):
    model = ConvNeXt('T')
    if pretrained: model.init_weights(pretrained)
    return model

def convnext_small(pretrained=None, **kwargs):
    model = ConvNeXt('S')
    if pretrained: model.init_weights(pretrained)
    return model

def convnext_base(pretrained=None, **kwargs):
    model = ConvNeXt('B')
    if pretrained: model.init_weights(pretrained)
    return model


if __name__ == '__main__':
    model = ConvNeXt('T')
    sd = torch.load('weights/convnext_tiny.pth', map_location='cpu')
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Missing: {len(missing)} | Unexpected: {len(unexpected)}")
    x = torch.randn(1, 3, 512, 512)
    for i, f in enumerate(model(x)):
        print(f"Stage {i} Output: {f.shape}")
