import torch
import math
from torch import nn
from semseg.models.backbones import *
from semseg.models.layers import trunc_normal_


class BaseModel(nn.Module):
    def __init__(self, backbone: str = 'MiT-B0', num_classes: int = 19) -> None:
        super().__init__()
        backbone, variant = backbone.split('-',1)
        self.backbone = eval(backbone)(variant)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out // m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def init_pretrained(self, pretrained: str = None) -> None:
        if not pretrained:
            return
        # Defer to backbone-specific loader if defined (e.g. Swin/MambaVision wrap a timm/HF model
        # in `self.backbone.model` and need custom key remapping).
        backbone_loader = getattr(self.backbone, 'init_pretrained', None)
        if callable(backbone_loader):
            backbone_loader(pretrained)
            return
        state = torch.load(pretrained, map_location='cpu')
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        if isinstance(state, dict):
            cleaned = {}
            for k, v in state.items():
                if k.startswith('module.'):
                    k = k[len('module.'):]
                if k.startswith('backbone.'):
                    k = k[len('backbone.'):]
                cleaned[k] = v
            state = cleaned
        model_state = self.backbone.state_dict()
        # Skip keys with shape mismatch (e.g., different downsample ordering in checkpoints).
        filtered = {k: v for k, v in state.items() if k in model_state and model_state[k].shape == v.shape}
        msg = self.backbone.load_state_dict(filtered, strict=False)
        print(f"[BaseModel] Loaded {len(filtered)}/{len(model_state)} backbone keys from {pretrained}")
        print(f"[BaseModel] missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")
