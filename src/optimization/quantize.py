import torch
import torch.quantization
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import copy
import sys
import traceback

# Fix for OMP Error on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def print_model_size(model, label=""):
    torch.save(model.state_dict(), "temp.p")
    size = os.path.getsize("temp.p")/1e6
    print(f"{label} - Size (MB): {size:.2f}")
    if os.path.exists('temp.p'):
        os.remove('temp.p')
    return size

def run_quantization():
    print("\n--- Starting Quantization Pipeline ---")
    device = 'cpu'
    
    # 1. Load FP32 Model
    from ..models.student_model import StudentModel
    model_fp32 = StudentModel(num_classes=10)
    model_fp32.load_state_dict(torch.load('checkpoints/nano_jarvis.pth', map_location='cpu'))
    model_fp32.eval()
    
    print("Model loaded.")
    size_fp32 = print_model_size(model_fp32, "FP32 Base")

    # 2. Try Static Quantization (Preferred for CNNs)
    try:
        print("\nAttempting Static Quantization (PTQ)...")
        model_int8 = copy.deepcopy(model_fp32)
        model_int8.eval()
        
        # Determine Backend
        backend = 'fbgemm'
        model_int8.qconfig = torch.quantization.get_default_qconfig(backend)
        print(f"Backend set to: {backend}")
        
        # Prepare
        print("Preparing model...")
        torch.quantization.prepare(model_int8, inplace=True)
        
        # Calibrate
        print("Calibrating (1 batch)...")
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        # Using a dummy wrapper to avoid re-download/dataset issues if any
        # Real calibration:
        try:
             data = datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)
        except:
             print("Warning: CIFAR10 not found. Using Random Data for calibration.")
             data = [(torch.randn(3, 224, 224), 0) for _ in range(10)]
             
        loader = DataLoader(data, batch_size=8, shuffle=True)
        
        with torch.no_grad():
            for i, (imgs, _) in enumerate(loader):
                if i >= 1: break
                model_int8(imgs)
        
        # Convert
        print("Converting to INT8...")
        torch.quantization.convert(model_int8, inplace=True)
        
        print("Static Quantization Successful!")
        print_model_size(model_int8, "INT8 Static")
        torch.save(model_int8.state_dict(), 'checkpoints/nano_jarvis_int8.pth')
        
    except Exception as e:
        print(f"\n[!] Static Quantization Failed: {e}")
        # traceback.print_exc()
        
        # 3. Fallback: Dynamic Quantization
        print("\nFallback: Performing Dynamic Quantization...")
        model_dynamic = torch.quantization.quantize_dynamic(
            model_fp32, 
            {torch.nn.Linear}, 
            dtype=torch.qint8
        )
        print("Dynamic Quantization Successful!")
        print_model_size(model_dynamic, "INT8 Dynamic")
        torch.save(model_dynamic.state_dict(), 'checkpoints/nano_jarvis_int8.pth') 
        
    print("\nQuantization Complete. Saved to checkpoints/nano_jarvis_int8.pth")

if __name__ == "__main__":
    run_quantization()
