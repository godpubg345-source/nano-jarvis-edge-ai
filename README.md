# 🧠 Nano-Jarvis: Intelligent Edge AI via Distillation

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![ONNX](https://img.shields.io/badge/-ONNX-grey)
![License](https://img.shields.io/badge/License-MIT-green)

**Nano-Jarvis** is a research-grade implementations of **Knowledge Distillation** and **Hybrid Intelligence**, designed to bring massive Multi-Modal capabilities to uncertain Edge environments (Raspberry Pi, Mobile).

> *"Shrinking the Brain without losing the Mind."*

---

## 🌟 Key Features (The "Why")

This isn't just a small model. It's a compressed intelligence.

1.  **🧠 Knowledge Distillation**: Transfers "Dark Knowledge" from a Teacher (ResNet50/ViT) to a Student (MobileNetV2).
2.  **👁️ Attention Transfer**: Uses `AT Loss` to force the Student to look at the same visual features as the Teacher (not just mimic the answer).
3.  **📉 Int8 Quantization**: Compressed from **9MB (FP32) → 2.9MB (Int8)** for 4x faster inference.
4.  **🔄 Hybrid Intelligence (System 1/2)**: 
    - **Edge (System 1)**: Fast, instant answers for clear images.
    - **Cloud (System 2)**: Automatically escalates High-Entropy (confusing) samples to the Teacher Model.
5.  **🔍 World-Class Explainability**: Includes **GradCAM** (Visual Heatmaps) and **Monte Carlo Dropout** (Uncertainty Estimation).

---

## 📂 Architecture

```mermaid
graph LR
    A[Input Image] --> B{Hybrid Brain};
    B -- Low Entropy --> C[Nano-Jarvis (Edge)];
    B -- High Entropy --> D[Teacher Brain (Cloud)];
    C --> E[Fast Output (10ms)];
    D --> F[Robust Output (100ms)];
```

## 🚀 Installation & Usage

### 1. Verification
Run the unified demo to see all advanced features in action:
```bash
python demo_world_class.py
```

### 2. Training (Distillation)
To train the student from scratch using the Teacher's knowledge:
```bash
python -m src.training.train_distill
```

### 3. Optimization (ONNX + Quantization)
To generate the deployment-ready `nano_jarvis.onnx` and `int8` model:
```bash
python -m src.optimization.quantize
python -m src.optimization.export_onnx
```

---

## 📊 Results

| Model | Precision | Size | Latency |
|-------|-----------|------|---------|
| **Teacher (ResNet50)** | High | ~100MB | ~80ms |
| **Student (FP32)** | Medium | 9.2MB | ~20ms |
| **Nano-Jarvis (Int8)** | **Medium** | **2.9MB** | **~5ms** |

---

## 📜 License
MIT License. Free for research and education.
