import torch
from torch import nn, Tensor
from torch.nn import functional as F
from semseg.models.layers import DropPath

# [수정 1] LayerNorm을 외부에서 import하지 않고 여기서 직접 정의합니다.
class LayerNorm(nn.Module):
    """Channel first layer norm (N, C, H, W)"""
    def __init__(self, normalized_shape, eps=1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x

class Block(nn.Module):
    def __init__(self, dim, dpr=0., init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6) # 여기서는 PyTorch 내장 LayerNorm 사용
        self.pwconv1 = nn.Linear(dim, 4*dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4*dim, dim)
        self.gamma = nn.Parameter(init_value * torch.ones((dim)), requires_grad=True) if init_value > 0 else None
        self.drop_path = DropPath(dpr) if dpr > 0. else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)   # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)   # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x

class Stem(nn.Sequential):
    def __init__(self, c1, c2, k, s):
        super().__init__(
            nn.Conv2d(c1, c2, k, s),
            LayerNorm(c2) # 위에서 정의한 Custom LayerNorm 사용
        )

class Downsample(nn.Sequential):
    def __init__(self, c1, c2, k, s):
        super().__init__(
            LayerNorm(c1), # 위에서 정의한 Custom LayerNorm 사용
            nn.Conv2d(c1, c2, k, s)
        )

convnext_settings = {
    'T': [[3, 3, 9, 3], [96, 192, 384, 768], 0.1],
    'S': [[3, 3, 27, 3], [96, 192, 384, 768], 0.4],
    'B': [[3, 3, 27, 3], [128, 256, 512, 1024], 0.5],
    'L': [[3, 3, 27, 3], [192, 384, 768, 1536], 0.5]
}

class ConvNeXt(nn.Module):      
    def __init__(self, model_name: str = 'T') -> None:
        super().__init__()
        if '-' in model_name:
            model_name = model_name.split('-')[-1]
            
        assert model_name in convnext_settings.keys(), f"ConvNeXt model name should be in {list(convnext_settings.keys())}"
        depths, embed_dims, drop_path_rate = convnext_settings[model_name]
        self.channels = embed_dims
        
        self.downsample_layers = nn.ModuleList([
            Stem(3, embed_dims[0], 4, 4),
            *[Downsample(embed_dims[i], embed_dims[i+1], 2, 2) for i in range(3)]
        ])

        self.stages = nn.ModuleList()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0

        for i in range(4):
            stage = nn.Sequential(*[
                Block(embed_dims[i], dpr[cur+j])
            for j in range(depths[i])])
            self.stages.append(stage)
            cur += depths[i]

        for i in range(4):
            self.add_module(f"norm{i}", LayerNorm(embed_dims[i]))

    def forward(self, x: Tensor):
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            norm_layer = getattr(self, f"norm{i}")
            outs.append(norm_layer(x))
        return outs

    def init_weights(self, pretrained=None):
        if pretrained:
            print(f"Loading ConvNeXt weights from: {pretrained}")
            state_dict = torch.load(pretrained, map_location='cpu')
            if 'model' in state_dict:
                state_dict = state_dict['model']
            self.load_state_dict(state_dict, strict=False)

# [수정 2] upernet.py 등 다른 파일과의 호환성을 위한 래퍼 함수 추가
def convnext_tiny(pretrained=False, **kwargs):
    model = ConvNeXt('T')
    # 여기에 pretrained 로직을 넣거나, 위 init_weights를 사용
    return model

def convnext_small(pretrained=False, **kwargs):
    model = ConvNeXt('S')
    return model

def convnext_base(pretrained=False, **kwargs):
    model = ConvNeXt('B')
    return model