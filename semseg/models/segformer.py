import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from semseg.models.base import BaseModel

# -----------------------------------------------------------------------
# 1. 백본 라이브러리 임포트 (없으면 넘어가도록 처리)
# -----------------------------------------------------------------------
try:
    from semseg.models.backbones.swin import SwinTransformer
except ImportError:
    SwinTransformer = None

try:
    from semseg.models.backbones.convnext import ConvNeXt
except ImportError:
    ConvNeXt = None

try:
    from semseg.models.backbones.mit import MiT
except ImportError:
    MiT = None


# -----------------------------------------------------------------------
# 2. 유연한 SegFormer 헤드 (Robust Head)
#    - 기본 SegFormerHead는 채널 개수가 딱 맞아야 하지만,
#    - 이 버전은 3개든 4개든 들어오는 대로 맞춰줍니다.
# -----------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, dim, embed_dim):
        super().__init__()
        self.proj = nn.Linear(dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x

class ConvModule(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.activate = nn.ReLU(True)

    def forward(self, x: Tensor) -> Tensor:
        return self.activate(self.bn(self.conv(x)))

class RobustSegFormerHead(nn.Module):
    def __init__(self, dims: list, embed_dim: int = 256, num_classes: int = 19):
        super().__init__()
        self.dims = dims
        for i, dim in enumerate(dims):
            self.add_module(f"linear_c{i+1}", MLP(dim, embed_dim))

        # 입력 개수(len(dims))에 따라 퓨전 레이어 크기 자동 조절
        self.linear_fuse = ConvModule(embed_dim * len(dims), embed_dim)
        self.linear_pred = nn.Conv2d(embed_dim, num_classes, 1)
        self.dropout = nn.Dropout2d(0.1)

    def forward(self, features: list) -> Tensor:
        B, _, H, W = features[0].shape
        outs = []

        for i, feature in enumerate(features):
            mlp_layer = getattr(self, f"linear_c{i+1}")
            # (B, C, H, W) -> (B, Embed, H, W) 변환
            cf = mlp_layer(feature).permute(0, 2, 1).reshape(B, -1, *feature.shape[-2:])
            # 가장 큰 크기(H, W)로 강제 업샘플링
            if cf.shape[-2:] != (H, W):
                cf = F.interpolate(cf, size=(H, W), mode='bilinear', align_corners=False)
            outs.append(cf)

        fused = torch.cat(outs[::-1], dim=1)
        seg = self.linear_fuse(fused)
        seg = self.linear_pred(self.dropout(seg))
        return seg


# -----------------------------------------------------------------------
# 3. 메인 SegFormer 클래스 (이름 자동 수정 기능 추가)
# -----------------------------------------------------------------------
class SegFormer(BaseModel):
    def __init__(self, backbone: str = 'MiT-B2', num_classes: int = 19, dims=None) -> None:
        # 부모 클래스(BaseModel)가 제멋대로 초기화하지 않도록 차단
        nn.Module.__init__(self)
        
        backbone_lower = backbone.lower()
        self.backbone = None
        
        # ------------------------------------------
        # A. 백본 설정 (여기가 핵심!)
        # ------------------------------------------
        if 'swin' in backbone_lower:
            # (Swin 로직 생략 없이 유지)
            if SwinTransformer is None: raise ImportError("Swin module missing.")
            if 'tiny' in backbone_lower:   version = 'microsoft/swin-tiny-patch4-window7-224'
            elif 'small' in backbone_lower: version = 'microsoft/swin-small-patch4-window7-224'
            else:                          version = 'microsoft/swin-base-patch4-window7-224'
            print(f"Loading Swin: {version}")
            try:
                self.backbone = SwinTransformer(version=version, out_indices=(0, 1, 2, 3))
            except TypeError:
                self.backbone = SwinTransformer(version=version)

        elif 'mit' in backbone_lower:
            # [수정] Config에 "MiT-B2"라고 적혀있으면 "B2"만 잘라서 넘겨줌
            # 이렇게 하면 AssertionError가 해결됩니다.
            if '-' in backbone:
                variant = backbone.split('-')[-1] # 예: MiT-B2 -> B2
            else:
                variant = backbone
            
            print(f"Loading MiT Backbone: {variant}")
            self.backbone = MiT(variant)
            
        elif 'convnext' in backbone_lower:
            if dims is None:
                dims = [96, 192, 384, 768] if 'tiny' in backbone_lower else [128, 256, 512, 1024]
            self.backbone = ConvNeXt(backbone, dims=dims)
        else:
            raise NotImplementedError(f"Backbone {backbone} not supported.")

        # ------------------------------------------
        # B. 채널 자동 감지 (Auto-Detect)
        # ------------------------------------------
        # 백본이 실제로 몇 채널을 뱉는지 확인해서 헤드와 연결
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            try:
                features = self.backbone(dummy)
                if isinstance(features, (list, tuple)):
                    features = list(features)
                else:
                    features = [features]
                self.actual_channels = [f.shape[1] for f in features]
            except Exception as e:
                print(f"Warning: Auto-detect failed ({e}). Using MiT default channels.")
                self.actual_channels = [64, 128, 320, 512]

        # ------------------------------------------
        # C. 헤드 연결
        # ------------------------------------------
        embed_dim = 256
        if 'b2' in backbone_lower or 'b3' in backbone_lower or 'base' in backbone_lower:
            embed_dim = 768
            
        self.decode_head = RobustSegFormerHead(self.actual_channels, embed_dim, num_classes)
        self.decode_head.apply(self._init_weights)

    def forward(self, x: Tensor) -> Tensor:
        features = self.backbone(x)
        if not isinstance(features, (list, tuple)):
            features = [features]
        
        y = self.decode_head(features)
        y = F.interpolate(y, size=x.shape[2:], mode='bilinear', align_corners=False)
        return y

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    def init_pretrained(self, pretrained: str = None) -> None:
        if pretrained:
            print(f"Loading weights from: {pretrained}")
            try:
                checkpoint = torch.load(pretrained, map_location='cpu')
                state_dict = checkpoint.get('model', checkpoint)
                self.backbone.load_state_dict(state_dict, strict=False)
            except Exception as e:
                print(f"Error loading weights: {e}")

if __name__ == '__main__':
    # 테스트 코드
    model = SegFormer('MiT-B2')
    x = torch.zeros(1, 3, 512, 512)
    y = model(x)
    print(f"Output shape: {y.shape}")