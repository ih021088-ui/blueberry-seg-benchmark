import torch
from torch import nn
from torch.nn import functional as F
from semseg.models.base import BaseModel
from semseg.models.heads import FPNHead 

class FPN(BaseModel):
    def __init__(self, backbone: str = 'ResNet-50', num_classes: int = 19):
        super().__init__(backbone, num_classes)
        
        if hasattr(self.backbone, 'channels'):
            # 백본에 channels 정보가 있으면 그대로 사용
            in_channels = self.backbone.channels
        else:
            # UniFormer처럼 정보가 없으면, 가짜 이미지를 넣어서 직접 확인
            print(f"⚠️ Backbone '{backbone}' has no 'channels' attribute. Auto-detecting...")
            with torch.no_grad():
                dummy = torch.randn(1, 3, 224, 224)
                features = self.backbone(dummy)
                # 리스트인지 튜플인지 확인해서 처리
                if isinstance(features, (list, tuple)):
                    in_channels = [f.shape[1] for f in features]
                else:
                    in_channels = [features.shape[1]]
            print(f"✅ Auto-detected channels: {in_channels}")

        # 2. FPNHead 연결 (감지된 in_channels 사용)
        self.decode_head = FPNHead(in_channels, 256, num_classes)
        
        self.decode_head.apply(self._init_weights)

    def forward(self, x):
        features = self.backbone(x)
        y = self.decode_head(features)
        y = F.interpolate(y, size=x.shape[2:], mode='bilinear', align_corners=False)
        return y