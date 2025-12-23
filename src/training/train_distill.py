import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import os
import time

def run_distillation():
    # Lazy imports to avoid top-level issues
    from ..models.teacher_wrapper import TeacherModel
    from ..models.student_model import StudentModel
    from ..distillation.distillation_loss import DistillationLoss
    
    # Config
    BATCH_SIZE = 32
    EPOCHS = 3 # Keep it short for demo
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running on: {device}")
    
    # 1. Data (CIFAR-10 is perfect for this: meaningful images, small size)
    print("Loading CIFAR-10 Dataset...")
    transform = transforms.Compose([
        transforms.Resize((224, 224)), # Resize for ResNet/MobileNet
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 2. Models
    print("Initializing Teacher (ResNet50)...")
    teacher = TeacherModel(num_classes=10).to(device)
    teacher.eval() # Teacher is always in eval mode
    
    print("Initializing Student (MobileNetV2)...")
    student = StudentModel(num_classes=10).to(device)
    student.train()
    
    # 3. Optimization
    optimizer = optim.Adam(student.parameters(), lr=0.001)
    criterion = DistillationLoss(temperature=3.0, alpha=0.5).to(device)
    
    # 4. Loop
    print("Starting Distillation Training...")
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            # Helper: Get Teacher Output (No Grad)
            with torch.no_grad():
                teacher_logits, teacher_map = teacher(images)
            
            # Student Output
            optimizer.zero_grad()
            student_logits, student_map = student(images)
            
            # Calculate Loss with Attention Transfer
            loss, l_hard, l_kd, l_at = criterion(student_logits, teacher_logits, labels, student_map, teacher_map)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            pbar.set_postfix({
                'Loss': f"{loss.item():.3f}", 
                'KD': f"{l_kd:.2f}", 
                'AT': f"{l_at:.4f}" # Show Attention Loss
            })
            
    total_time = time.time() - start_time
    print(f"Training Complete! Time Taken: {total_time:.2f}s")
    
    # Save optimized student
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(student.state_dict(), 'checkpoints/nano_jarvis.pth')
    print("Student model saved to checkpoints/nano_jarvis.pth")

if __name__ == "__main__":
    run_distillation()
