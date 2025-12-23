import torch
import torch.nn as nn
import torch.nn.functional as F

class MCDropoutWrapper(nn.Module):
    """
    Monte Carlo Dropout for Bayesian Uncertainty Estimation.
    Reference: Gal & Ghahramani, "Dropout as a Bayesian Approximation"
    
    Instead of single prediction, we run N forward passes with dropout enabled.
    Variance of predictions = Epistemic Uncertainty (Model doesn't know)
    """
    def __init__(self, base_model, dropout_rate=0.1, n_samples=10):
        super(MCDropoutWrapper, self).__init__()
        self.base_model = base_model
        self.n_samples = n_samples
        
        # Add dropout to all layers (or specific ones)
        self.dropout = nn.Dropout(p=dropout_rate)
        
    def forward(self, x, return_uncertainty=False):
        """
        Run multiple stochastic forward passes.
        """
        if not return_uncertainty:
            # Standard inference
            return self.base_model(x)
        
        # MC Dropout: Multiple passes with dropout ON
        self.train()  # Enable dropout during inference
        outputs = []
        
        for _ in range(self.n_samples):
            with torch.no_grad():
                logits, feat = self.base_model(x)
                probs = F.softmax(logits, dim=1)
                outputs.append(probs)
        
        # Stack all predictions: (N, Batch, Classes)
        outputs = torch.stack(outputs, dim=0)
        
        # Mean prediction
        mean_pred = outputs.mean(dim=0)
        
        # Predictive Uncertainty (Variance of predictions)
        variance = outputs.var(dim=0)
        uncertainty = variance.sum(dim=1)  # Total uncertainty per sample
        
        # Confidence
        confidence, predicted = mean_pred.max(dim=1)
        
        return {
            'mean_probs': mean_pred,
            'prediction': predicted,
            'confidence': confidence,
            'uncertainty': uncertainty,
            'all_samples': outputs
        }

def interpret_uncertainty(uncertainty_value):
    """
    Human-readable interpretation of uncertainty.
    """
    if uncertainty_value < 0.01:
        return "🟢 Very Confident (Model is sure)"
    elif uncertainty_value < 0.05:
        return "🟡 Moderate Confidence"
    elif uncertainty_value < 0.1:
        return "🟠 Some Doubt (Model unsure)"
    else:
        return "🔴 High Uncertainty (Don't trust this prediction!)"
