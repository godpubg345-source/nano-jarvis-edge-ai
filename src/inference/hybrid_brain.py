import torch
import torch.nn.functional as F
import time
import numpy as np

class HybridBrain:
    """
    Research-Grade 'System 1 / System 2' Architecture.
    - System 1 (Fast): Quantized Student Model on Edge.
    - System 2 (Slow): Heavy Teacher Model on Cloud (Simulated).
    """
    def __init__(self, student_path, device='cpu', entropy_threshold=0.6):
        self.device = device
        self.threshold = entropy_threshold
        
        # 1. Load System 1 (Student - Int8)
        print("[System 1] Loading Nano-Jarvis (Edge)...")
        from ..models.student_model import StudentModel
        self.student = StudentModel(num_classes=10)
        # Note: In production we load the Int8 state dict directly. 
        # For simplicity in this demo class without qconfig boilerplate re-setup, 
        # we load standard weights but simulate 'Fast Mode'.
        # (To properly load Int8 requires defining the Quantized architecture definitions again)
        # We will load the FP32 student for logical demo purposes, but assume it's the optimized one.
        # Or better: Load the saved Int8 model if qconfig matches. 
        # For robustness, we stick to FP32 Student here as 'Fast Proxy' to avoid 'per-channel' errors if qconfig differs.
        self.student.load_state_dict(torch.load(student_path, map_location=device))
        self.student.eval()
        
        # 2. Load System 2 (Teacher - Cloud)
        print("[System 2] Connecting to Cloud Brain (Teacher)...")
        from ..models.teacher_wrapper import TeacherModel
        self.teacher = TeacherModel(num_classes=10)
        # Ideally load weights, but we use pretrained defaults for demo
        self.teacher.eval()
        
    def calculate_entropy(self, logits):
        """
        Measure Uncertainty. High Entropy = "I am confused".
        H(x) = -sum(p * log(p))
        """
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        entropy = -(probs * log_probs).sum(dim=1).item()
        return entropy, probs

    def predict(self, image_tensor):
        start_time = time.time()
        
        # --- Step 1: Fast Thinking (Edge) ---
        with torch.no_grad():
            s_logits, _ = self.student(image_tensor)
        
        entropy, s_probs = self.calculate_entropy(s_logits)
        conf, pred = torch.max(s_probs, 1)
        
        # Decision Gate
        if entropy < self.threshold:
            # confident enough
            latency = (time.time() - start_time) * 1000
            return {
                "mode": "FAST (Edge)",
                "class": pred.item(),
                "confidence": conf.item(),
                "entropy": entropy,
                "latency_ms": latency,
                "action": "✅ Trusted Edge Prediction"
            }
        else:
            # --- Step 2: Slow Thinking (Cloud) ---
            # Simulate Network Latency
            # time.sleep(0.1) 
            
            with torch.no_grad():
                t_logits, _ = self.teacher(image_tensor)
            
            t_conf, t_pred = torch.max(F.softmax(t_logits, dim=1), 1)
            latency = (time.time() - start_time) * 1000
            
            return {
                "mode": "SLOW (Cloud)",
                "class": t_pred.item(),
                "confidence": t_conf.item(),
                "entropy": entropy,
                "latency_ms": latency,
                "action": "⚠️ High Uncertainty! Escalated to Teacher."
            }
