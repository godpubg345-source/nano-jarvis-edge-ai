import torch
import torch.nn as nn
import torch.nn.functional as F

class DistillationLoss(nn.Module):
    """
    The secret sauce: Combined Knowledge Distillation (KD) Loss.
    Loss = alpha * HardLabelLoss + (1-alpha) * SoftTargetLoss
    """
    def __init__(self, temperature=3.0, alpha=0.5):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.hard_criterion = nn.CrossEntropyLoss()
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits, teacher_logits, labels, student_map=None, teacher_map=None):
        """
        Extended forward pass with Attention Transfer.
        """
        # 1. Hard Loss (Ground Truth)
        hard_loss = self.hard_criterion(student_logits, labels)
        
        # 2. Soft Loss (KD)
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        kd_loss = self.kl_div(soft_student, soft_teacher) * (self.temperature ** 2)
        
        # 3. Attention Transfer Loss (Research Grade Innovation)
        # "Paying Attention to Attention" (Zagoruyko et al.)
        at_loss = torch.tensor(0.0).to(student_logits.device)
        if student_map is not None and teacher_map is not None:
            # Flatten channels to create a 2D spatial attention map (Sum of absolute values)
            # Shapes: (B, C, H, W) -> (B, H, W)
            at_student = torch.sum(torch.abs(student_map), dim=1)
            at_teacher = torch.sum(torch.abs(teacher_map), dim=1)
            
            # Normalize (Critical for stability)
            at_student = F.normalize(at_student.view(at_student.size(0), -1), p=2, dim=1)
            at_teacher = F.normalize(at_teacher.view(at_teacher.size(0), -1), p=2, dim=1)
            
            # MSE between attention maps
            at_loss = F.mse_loss(at_student, at_teacher)
        
        # Combined Loss: Hard + Soft + Attention
        # Beta is the weight for attention loss (usually 1000.0 due to small MSE values)
        beta = 1000.0
        total_loss = self.alpha * hard_loss + (1 - self.alpha) * kd_loss + beta * at_loss
        return total_loss, hard_loss.item(), kd_loss.item(), at_loss.item()
