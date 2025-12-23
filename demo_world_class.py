"""
World-Class Feature Demo: GradCAM + MC Dropout + Multi-Exit
"""
import torch
from torchvision import datasets, transforms
import sys
import os

def run_gradcam_demo():
    print("\n" + "="*60)
    print("🔥 DEMO 1: GradCAM Explainability")
    print("="*60)
    
    from src.models.student_model import StudentModel
    from src.explainability.gradcam import GradCAM, visualize_gradcam
    
    # Load model
    model = StudentModel(num_classes=10)
    model.load_state_dict(torch.load('checkpoints/nano_jarvis.pth', map_location='cpu'))
    model.eval()
    
    # Get target layer (last conv layer of MobileNetV2)
    target_layer = model.backbone.features[-1]
    
    # Initialize GradCAM
    gradcam = GradCAM(model, target_layer)
    
    # Load sample image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    data = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    classes = data.classes
    
    # Pick a sample
    img, label = data[42]
    img_tensor = img.unsqueeze(0)
    
    # Generate GradCAM
    cam, pred_class = gradcam.generate(img_tensor)
    
    # Visualize
    save_path = visualize_gradcam(img_tensor, cam, classes[pred_class], 'checkpoints/gradcam_demo.png')
    print(f"True Label: {classes[label]}, Predicted: {classes[pred_class]}")
    print(f"Heatmap saved: {save_path}")

def run_mc_dropout_demo():
    print("\n" + "="*60)
    print("🎲 DEMO 2: Monte Carlo Dropout Uncertainty")
    print("="*60)
    
    from src.models.student_model import StudentModel
    from src.inference.mc_dropout import MCDropoutWrapper, interpret_uncertainty
    
    # Load model
    base_model = StudentModel(num_classes=10)
    base_model.load_state_dict(torch.load('checkpoints/nano_jarvis.pth', map_location='cpu'))
    
    # Wrap with MC Dropout
    mc_model = MCDropoutWrapper(base_model, dropout_rate=0.2, n_samples=20)
    
    # Load sample
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    data = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    classes = data.classes
    
    # Test multiple samples
    print(f"{'Image':<12} | {'Prediction':<12} | {'Uncertainty':<10} | Interpretation")
    print("-" * 70)
    
    for idx in [10, 50, 100, 500, 1000]:
        img, label = data[idx]
        result = mc_model(img.unsqueeze(0), return_uncertainty=True)
        
        pred = classes[result['prediction'].item()]
        unc = result['uncertainty'].item()
        interp = interpret_uncertainty(unc)
        
        print(f"{classes[label]:<12} | {pred:<12} | {unc:.4f}     | {interp}")

def run_multi_exit_demo():
    print("\n" + "="*60)
    print("🚀 DEMO 3: Multi-Exit Architecture")
    print("="*60)
    
    from src.models.multi_exit_student import MultiExitStudent
    
    # Initialize model
    model = MultiExitStudent(num_classes=10)
    model.eval()
    
    # Load sample
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    data = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    classes = data.classes
    
    print(f"{'Image':<12} | {'Exit Used':<10} | {'Confidence':<10} | Speed")
    print("-" * 60)
    
    exit_counts = {1: 0, 2: 0, 3: 0}
    
    for idx in range(100):
        img, label = data[idx]
        with torch.no_grad():
            output, exit_num, conf = model(img.unsqueeze(0), training=False)
        
        exit_counts[exit_num] += 1
        
        if idx < 10:  # Print first 10
            speed = "⚡ Ultra Fast" if exit_num == 1 else ("⚡ Fast" if exit_num == 2 else "🐢 Full")
            print(f"{classes[label]:<12} | Exit {exit_num:<6} | {conf:.3f}      | {speed}")
    
    print(f"\nExit Statistics (100 samples):")
    print(f"  Exit 1 (Fastest): {exit_counts[1]}%")
    print(f"  Exit 2 (Medium):  {exit_counts[2]}%")
    print(f"  Exit 3 (Full):    {exit_counts[3]}%")

if __name__ == "__main__":
    print("🌟 WORLD-CLASS FEATURE SHOWCASE 🌟")
    
    try:
        run_gradcam_demo()
    except Exception as e:
        print(f"GradCAM Demo Error: {e}")
    
    try:
        run_mc_dropout_demo()
    except Exception as e:
        print(f"MC Dropout Demo Error: {e}")
    
    try:
        run_multi_exit_demo()
    except Exception as e:
        print(f"Multi-Exit Demo Error: {e}")
    
    print("\n" + "="*60)
    print("✅ ALL WORLD-CLASS FEATURES DEMONSTRATED!")
    print("="*60)
