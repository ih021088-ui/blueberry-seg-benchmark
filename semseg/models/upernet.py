import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from semseg.models.base import BaseModel
from semseg.models.heads import UPerHead
class UPerNet(BaseModel):
    """
    UPerNet with Unified Parsing Network decoder head.
    
    Follows the standard BaseModel pattern for backbone initialization,
    ensuring compatibility with all supported backbones (ResNet, ConvNeXt, 
    SwinTransformer, etc.) through the unified architecture.
    """
    
    def __init__(
        self, 
        backbone: str = 'ResNet-50', 
        num_classes: int = 2,
        head_channels: int = 128
    ) -> None:
        # Initialize backbone through BaseModel's standard initialization
        super().__init__(backbone, num_classes)
        
        # Auto-detect backbone output channels
        self.actual_channels = self._detect_channels()
        
        # Initialize UPerHead decoder
        self.decode_head = UPerHead(
            self.actual_channels, 
            head_channels, 
            num_classes
        )
        
        # Initialize decoder head weights (not backbone - it's already pretrained)
        self.decode_head.apply(self._init_weights)
    def _detect_channels(self) -> list:
        """
        Auto-detect backbone output channels by passing a dummy tensor.
        
        Returns:
            List of channel counts for each feature level (e.g., [96, 192, 384, 768] for Swin-Tiny)
        """
        with torch.no_grad():
            # Use 512x512 to match training image size and avoid timm dynamic_img_size issues
            dummy = torch.randn(1, 3, 512, 512)
            try:
                features = self.backbone(dummy)
                if not isinstance(features, (list, tuple)):
                    features = [features]
                channels = [f.shape[1] for f in features]
                print(f"✅ Detected backbone output channels: {channels}")
                return channels
            except Exception as e:
                print(f"⚠️ Warning: Auto-detect failed ({e}). Using fallback [256, 512, 1024, 2048].")
                return [256, 512, 1024, 2048]  # ResNet-50 default
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through backbone and decoder.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            Segmentation logits [B, num_classes, H, W]
        """
        # Extract multi-scale features from backbone
        features = self.backbone(x)
        if not isinstance(features, (list, tuple)):
            features = [features]
        
        # Decode features to segmentation map
        y = self.decode_head(features)
        
        # Upsample to input resolution
        y = F.interpolate(y, size=x.shape[2:], mode='bilinear', align_corners=False)
        return y
    def _init_weights(self, m: nn.Module) -> None:
        """Initialize decoder head weights (BaseModel pattern)."""
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)