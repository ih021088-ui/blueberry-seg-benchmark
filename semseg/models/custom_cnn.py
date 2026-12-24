import torch
from torch import nn
from semseg.models.backbones import ConvNeXt
from semseg.models.heads import UPerHead

class CustomCNN(nn.Module):
    def __init__(self, backbone: str, num_classes: int):
        super().__init__()
        
        # 1. 백본 생성
        self.backbone = ConvNeXt(backbone)
        
        # 2. 백본 종류에 따른 채널 수 자동 설정 (Base/Tiny 구분)
        # ConvNeXt-Base('B')나 Large('L')가 포함되어 있으면 큰 채널 사용
        if 'B' in backbone or 'L' in backbone:
            channels = [128, 256, 512, 1024] # Base 모델 채널
        else:
            channels = [96, 192, 384, 768]   # Tiny/Small 모델 채널

        # 3. 디코더 헤드 설정 (UPerHead)
        self.decode_head = UPerHead(
            in_channels=channels,      # 위에서 설정한 채널 변수 사용
            channel=128,               # 디코더 내부 채널 (메모리 부족 시 줄일 수 있음)
            num_classes=num_classes,
            scales=(1, 2, 3, 6)
        )
        
        self.apply(self._init_weights)

    def forward(self, x):
        features = self.backbone(x)
        out = self.decode_head(features)
        
        # 이미지 크기로 복원 (Bilinear Upsampling)
        out = nn.functional.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return out

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # [중요] 에러 해결을 위해 추가된 함수
    def init_pretrained(self, pretrained_path=None):
        if pretrained_path:
            # 백본(ConvNeXt)에 구현된 init_weights 함수 호출
            if hasattr(self.backbone, 'init_weights'):
                self.backbone.init_weights(pretrained_path)
            else:
                # 만약 백본에 init_weights가 없다면 직접 로드
                print(f"Loading weights directly from {pretrained_path}")
                state_dict = torch.load(pretrained_path, map_location='cpu')
                if 'model' in state_dict:
                    state_dict = state_dict['model']
                self.backbone.load_state_dict(state_dict, strict=False)