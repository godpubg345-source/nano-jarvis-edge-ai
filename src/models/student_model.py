import torch
import torch.nn as nn
from torchvision import models

class StudentModel(nn.Module):
    """
    The 'Student' - A lightweight model optimized for Edge.
    MobileNetV2 is standard for mobile/RPi.
    """
    def __init__(self, num_classes=10):
        super(StudentModel, self).__init__()
        # MobileNetV2 is much smaller than ResNet50
        self.backbone = models.mobilenet_v2(pretrained=False) # Train from scratch/distillation
        
        # Modify Classifier
        # MobileNetV2 classifier is a Sequential block. Last layer is [1]
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Linear(num_features, num_classes)

    def forward(self, x):
        # MobileNetV2 structure: features -> pooling -> classifier
        # We need intermediate features for Attention Transfer.
        
        # 1. Extract Features (Batch, 1280, 7, 7)
        feat_map = self.backbone.features(x)
        
        # 2. Standard Classification Path
        x = nn.functional.adaptive_avg_pool2d(feat_map, (1, 1))
        x = torch.flatten(x, 1)
        logits = self.backbone.classifier(x)
        
        return logits, feat_map
