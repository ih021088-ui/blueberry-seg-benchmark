import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from semseg.models.base import BaseModel

class SMPUnetPlusPlus(nn.Module):
    def __init__(self, backbone: str = 'efficientnet-b4', num_classes: int = 2):
        super().__init__()
        # SMP
        # encoder_weigh.
        self.model = smp.UnetPlusPlus(
            encoder_name=backbone,      # efficientnet-b4, resnet34
            encoder_weights="imagenet", # ImageNet
            in_channels=3,
            classes=num_classes
        )

    def forward(self, x):
        
        return self.model(x)

    def init_pretrained(self, pretrained: str = None):
      
        pass