import torch
import torch.nn as nn
from torchvision import models

class TeacherModel(nn.Module):
    """
    The 'Teacher' - A heavy, high-performance model.
    We use ResNet50 as a proxy for a large VLM backbone.
    """
    def __init__(self, num_classes=10):
        super(TeacherModel, self).__init__()
        # Load Pretrained ResNet50
        self.backbone = models.resnet50(pretrained=True)
        
        # Modify Classifier
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        
        # Freeze params
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Hook for Attention Transfer
        self.features = None
        def hook_fn(module, input, output):
            self.features = output
        self.backbone.layer4.register_forward_hook(hook_fn)
            
    def forward(self, x):
        logits = self.backbone(x)
        return logits, self.features # Return both logits and attention maps
