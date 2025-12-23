import torch
import torch.onnx
import sys
import os
from ..models.student_model import StudentModel

def run():
    print("Starting ONNX Export...")
    try:
        model = StudentModel(num_classes=10)
        # Load weights
        checkpoint_path = 'checkpoints/nano_jarvis.pth'
        if not os.path.exists(checkpoint_path):
            print(f"Error: {checkpoint_path} not found!")
            return
            
        model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        model.eval()
        
        # Dummy Input
        dummy_input = torch.randn(1, 3, 224, 224)
        
        # Export
        output_path = "checkpoints/nano_jarvis.onnx"
        torch.onnx.export(
            model, 
            dummy_input, 
            output_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
            opset_version=12
        )
        print(f"ONNX Model exported to: {output_path}")
        
    except Exception as e:
        print(f"ONNX Export Failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run()
