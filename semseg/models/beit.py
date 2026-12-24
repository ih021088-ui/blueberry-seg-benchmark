import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BeitForSemanticSegmentation

class BEiT(nn.Module):
    def __init__(self, backbone: str, num_classes: int = 19) -> None:
        super().__init__()
        
        print(f"Loading Hugging Face BEiT Model: {backbone}...")
        
        # Hugging Face에서 BEiT 모델 불러오기
        # (이미 UPerNet 헤드가 내장되어 있습니다)
        self.model = BeitForSemanticSegmentation.from_pretrained(
            backbone,
            num_labels=num_classes,
            ignore_mismatched_sizes=True # 기존 150개 클래스 헤드를 버리고 내 클래스 개수에 맞춤
        )

    def init_pretrained(self, pretrained: str = None) -> None:
        # Hugging Face는 from_pretrained에서 이미 로드하므로 패스
        pass

    def forward(self, x):
        # 1. 모델 통과
        # Hugging Face 모델은 딕셔너리 형태나 객체를 반환하므로 logits만 뽑아야 함
        outputs = self.model(pixel_values=x)
        logits = outputs.logits # [Batch, num_classes, H/4, W/4]

        # 2. 크기 복원 (Upsampling)
        # BEiT는 보통 1/4 크기로 결과를 내보내므로, 원본 이미지 크기(x.shape)로 키워줍니다.
        logits = F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)
        
        return logits