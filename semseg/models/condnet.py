import torch
from torch import nn
from torch.nn import functional as F
from semseg.models.backbones import * 
from semseg.models.heads import *
from .backbones.swin import SwinTransformer 
from .backbones.mambavision import MambaVision
class CondNet(nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()
        backbone_lower = backbone.lower()
        # --------------------------------------------------------
        # 1. 백본 설정
        # --------------------------------------------------------
        if backbone == 'MicroNet-M3':
            self.backbone = MicroNet(version='M3')
            self.channels = self.backbone.channels
        elif 'swin' in backbone_lower:
            version = 'microsoft/swin-tiny-patch4-window7-224'
            
            if 'tiny' in backbone_lower:
                version = 'microsoft/swin-tiny-patch4-window7-224'
            elif 'small' in backbone_lower:
                version = 'microsoft/swin-small-patch4-window7-224'
            elif 'base' in backbone_lower:
                version = 'microsoft/swin-base-patch4-window7-224'
            
            print(f"Loading Swin Transformer: {version}")
            self.backbone = SwinTransformer(version=version)
            self.channels = self.backbone.channels
        
        elif backbone == 'ConvNeXt-B': 
            self.backbone = ConvNeXt('B')
            self.channels = self.backbone.channels
        elif 'mambavision' in backbone_lower or 'mamba' in backbone_lower:
            variant = 'T'
            if '-' in backbone:
                variant = backbone.split('-')[-1].upper()
            
            print(f"Loading MambaVision: variant={variant}")
            self.backbone = MambaVision(variant=variant)
            self.channels = self.backbone.channels
        else:
            raise ValueError(f"지원하지 않는 백본 이름입니다: {backbone}")
        # --------------------------------------------------------
        # 2. 헤드(Decoder) 설정
        # --------------------------------------------------------
        if isinstance(self.channels, list):
            in_channels = self.channels[-1]
        else:
            in_channels = self.channels
        # MambaVision과 같은 작은 채널의 백본을 위한 적응적 channel 설정
        if in_channels <= 640:
            head_channel = 256
        elif in_channels <= 1024:
            head_channel = 384
        else:
            head_channel = 512
        
        self.decode_head = CondHead(in_channels, channel=head_channel, num_classes=num_classes)
    def init_pretrained(self, pretrained: str = None):
        """train.py에서 호출하는 가중치 초기화 함수"""
        if not pretrained:
            return
        if hasattr(self.backbone, 'init_weights'):
            self.backbone.init_weights(pretrained)
        elif hasattr(self.backbone, 'load_pretrained'):
            self.backbone.load_pretrained(pretrained)
        else:
            print(f"Loading backbone weights from: {pretrained}")
            try:
                state_dict = torch.load(pretrained, map_location='cpu')
                if 'model' in state_dict: 
                    state_dict = state_dict['model']
                self.backbone.load_state_dict(state_dict, strict=False)
            except Exception as e:
                print(f"Warning: Failed to load weights: {e}")
    def forward(self, x):
        """데이터 흐름 정의"""
        # 1. 백본 통과
        features = self.backbone(x)
        
        # 2. 헤드 통과
        out = self.decode_head(features)
        # Training mode에서 CondHead는 (cond_logit, seg_logit) 튜플을 반환
        # seg_logit (마지막 요소)를 사용
        if isinstance(out, (tuple, list)):
            out = out[-1]
        
        # 3. 업샘플링
        out = F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)
        return out