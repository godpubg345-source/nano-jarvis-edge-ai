import torch
from torchvision import transforms, datasets
from src.inference.hybrid_brain import HybridBrain
import matplotlib.pyplot as plt
import random

def run_demo():
    print("--- Hybrid Intelligence Demo ---\n")
    
    # Initialize Brain
    brain = HybridBrain(
        student_path='checkpoints/nano_jarvis.pth', 
        entropy_threshold=1.0 # Tune this: Lower = more cloud calls, Higher = trust edge
    )
    
    # Load Data
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    try:
        data = datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)
    except:
        print("Dataset not found, downloading...")
        data = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
        
    classes = data.classes
    
    # Simulate Real-World Requests
    print("\nProcessing Incoming Images...")
    print(f"{'IMAGE':<15} | {'MODE':<15} | {'ENTROPY':<10} | {'ACTION'}")
    print("-" * 70)
    
    # Pick random samples
    indices = random.sample(range(len(data)), 10)
    
    for idx in indices:
        img, label = data[idx]
        img_batch = img.unsqueeze(0) # Batch size 1
        
        result = brain.predict(img_batch)
        
        predicted_class = classes[result['class']]
        true_label = classes[label]
        
        # Visual log
        icon = "⚡" if "FAST" in result['mode'] else "☁️"
        print(f"{true_label:<15} | {icon} {result['mode']:<12} | {result['entropy']:.3f}      | {result['action']}")

if __name__ == "__main__":
    run_demo()
