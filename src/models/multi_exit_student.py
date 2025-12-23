import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class MultiExitStudent(nn.Module):
    """
    Multi-Exit Architecture: BranchyNet-style Early Exits.
    Easy samples exit early, hard samples go through full network.
    - Exit 1: After layer 1 (Very Fast, Low Accuracy)
    - Exit 2: After layer 2 (Medium Speed, Medium Accuracy)
    - Exit 3: Final output (Slow, High Accuracy)
    """
    def __init__(self, num_classes=10):
        super(MultiExitStudent, self).__init__()
        
        # Base: MobileNetV2 features split into stages
        base = models.mobilenet_v2(pretrained=False)
        features = list(base.features.children())
        
        # Stage 1: First 4 layers
        self.stage1 = nn.Sequential(*features[:4])
        self.exit1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(24, num_classes)  # MobileNetV2 layer 4 has 24 channels
        )
        
        # Stage 2: Layers 4-10
        self.stage2 = nn.Sequential(*features[4:10])
        self.exit2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, num_classes)  # Layer 10 has 64 channels
        )
        
        # Stage 3: Remaining layers
        self.stage3 = nn.Sequential(*features[10:])
        self.exit3 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1280, num_classes)  # Final layer: 1280 channels
        )
        
        # Confidence thresholds for early exit
        self.threshold1 = 0.9
        self.threshold2 = 0.8
        
    def forward(self, x, training=True):
        """
        During training: returns all exits for loss calculation.
        During inference: exits early if confident.
        """
        # Stage 1
        x1 = self.stage1(x)
        out1 = self.exit1(x1)
        
        if not training:
            conf1 = F.softmax(out1, dim=1).max().item()
            if conf1 > self.threshold1:
                return out1, 1, conf1  # Exit 1
        
        # Stage 2
        x2 = self.stage2(x1)
        out2 = self.exit2(x2)
        
        if not training:
            conf2 = F.softmax(out2, dim=1).max().item()
            if conf2 > self.threshold2:
                return out2, 2, conf2  # Exit 2
        
        # Stage 3 (Final)
        x3 = self.stage3(x2)
        out3 = self.exit3(x3)
        
        if training:
            return out1, out2, out3  # All exits for training loss
        else:
            conf3 = F.softmax(out3, dim=1).max().item()
            return out3, 3, conf3  # Exit 3
