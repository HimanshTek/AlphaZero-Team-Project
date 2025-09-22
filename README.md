# Space Station Safety Object Detection - Team AlphaZero

This repository contains the implementation of our Space Station Safety Object Detection system developed for the HackWithHyderabad Duality AI Challenge. Our model achieves **65.2% mAP50** for detecting 7 classes of critical safety equipment in space station environments.

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Environment Setup](#environment-setup)
- [Dataset Structure](#dataset-structure)
- [Installation & Dependencies](#installation--dependencies)
- [Step-by-Step Instructions](#step-by-step-instructions)
- [How to Reproduce Results](#how-to-reproduce-results)
- [Expected Outputs](#expected-outputs)
- [Model Performance](#model-performance)
- [Troubleshooting](#troubleshooting)

## 🚀 Project Overview

**Model:** YOLOv8s  
**Classes Detected:** 7 safety equipment categories  
**Best Performance:** 65.2% mAP50  
**Training Environment:** Google Colab with Tesla T4 GPU

### Safety Equipment Classes:
1. FirstAidBox
2. FireExtinguisher  
3. EmergencyPhone
4. NitrogenTank
5. OxygenTank
6. SafetySwitchPanel
7. SafetyEquipment

## 🛠️ Environment Setup

### Platform Requirements:
- **Recommended:** Google Colab with GPU runtime (Tesla T4 or better)
- **Alternative:** Local environment with CUDA-compatible GPU
- **Python Version:** 3.8+
- **Memory:** Minimum 12GB RAM recommended

### GPU Configuration:
```python
# In Google Colab, ensure GPU is enabled
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"GPU Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

## 📁 Dataset Structure

Ensure your project follows this exact directory structure:

```
SpaceStationDetection/
├── Train/
│   ├── images/          # Training images (.jpg, .png)
│   └── labels/          # YOLO format labels (.txt)
├── Val/
│   ├── images/          # Validation images
│   └── labels/          # Validation labels
├── Test/
│   ├── images/          # Test images
│   └── labels/          # Test labels (optional)
├── train.py             # Training script
├── predict.py           # Inference script
├── yolo_params.yaml     # Configuration file
└── requirements.txt     # Dependencies
```

## 📦 Installation & Dependencies

### Step 1: Install Required Packages
```bash
# Core dependencies
pip install ultralytics
pip install torch torchvision torchaudio
pip install opencv-python
pip install matplotlib
pip install numpy
pip install Pillow
pip install PyYAML

# Or install from requirements.txt
pip install -r requirements.txt
```

### Step 2: Clone/Download Dataset
```bash
# If using provided dataset
# Ensure proper folder structure as shown above
```

## 🔄 Step-by-Step Instructions

### Step 1: Environment Preparation
```python
# In Google Colab
import os
import shutil
from pathlib import Path

# Create main project directory
project_dir = "/content/SpaceStationDetection"
os.makedirs(project_dir, exist_ok=True)
os.chdir(project_dir)

# Verify GPU availability
import torch
assert torch.cuda.is_available(), "GPU not available! Enable GPU runtime in Colab."
```

### Step 2: Dataset Setup
```python
# Upload your dataset files to Colab and organize them
# Ensure Train/, Val/, Test/ folders are in the correct location

# Verify dataset structure
def verify_dataset_structure():
    required_dirs = ['Train/images', 'Train/labels', 'Val/images', 'Val/labels', 'Test/images']
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"❌ Missing: {dir_path}")
        else:
            print(f"✅ Found: {dir_path}")

verify_dataset_structure()
```

### Step 3: Configure Training Parameters
```python
# Verify yolo_params.yaml configuration
with open('yolo_params.yaml', 'r') as f:
    config = f.read()
    print("Configuration file contents:")
    print(config)
```

Expected `yolo_params.yaml` content:
```yaml
train: ./Train/images
val: ./Val/images
test: ./Test/images
nc: 7
names: ['FirstAidBox', 'FireExtinguisher', 'EmergencyPhone', 'NitrogenTank', 'OxygenTank', 'SafetySwitchPanel', 'SafetyEquipment']
```

### Step 4: Run Training
```bash
# Basic training (10 epochs - baseline)
python train.py --epochs 10 --data yolo_params.yaml --weights yolov8s.pt

# Extended training (50 epochs)
python train.py --epochs 50 --data yolo_params.yaml --weights yolov8s.pt

# Optimized training (75 epochs with augmentation)
python train.py --epochs 75 --data yolo_params.yaml --weights yolov8s.pt --mosaic 0.8
```

### Step 5: Run Inference
```bash
# Test on validation set
python predict.py --weights runs/detect/train/weights/best.pt --source ./Test/images

# Test on specific image
python predict.py --weights runs/detect/train/weights/best.pt --source path/to/test/image.jpg
```

## 🔄 How to Reproduce Results

### Reproducing Our Best Model (65.2% mAP50):

1. **Setup Environment:**
   ```python
   # Ensure GPU is available and project structure is correct
   verify_dataset_structure()
   ```

2. **Train with Optimal Parameters:**
   ```bash
   python train.py --epochs 75 --data yolo_params.yaml --weights yolov8s.pt --mosaic 0.8 --batch-size 16
   ```

3. **Monitor Training:**
   ```python
   # Training logs will be saved to runs/detect/train/
   # Monitor using TensorBoard or check results.csv
   ```

4. **Validate Results:**
   ```bash
   # Results will be automatically saved to runs/detect/train/
   # Check results.csv for mAP50 scores
   ```

### Expected Training Timeline:
- **10 epochs:** ~15-20 minutes on Tesla T4
- **50 epochs:** ~60-75 minutes on Tesla T4  
- **75 epochs:** ~90-110 minutes on Tesla T4

## 📊 Expected Outputs

### Training Outputs:
```
runs/detect/train/
├── weights/
│   ├── best.pt          # Best model weights
│   └── last.pt          # Latest checkpoint
├── results.csv          # Training metrics
├── confusion_matrix.png # Confusion matrix
├── results.png         # Training curves
├── val_batch0_labels.jpg # Validation samples with labels
├── val_batch0_pred.jpg  # Validation predictions
└── args.yaml           # Training arguments
```

### Performance Metrics:
```
Final Results (Expected):
- mAP50: 65.2%
- mAP50-95: ~42%
- Precision: ~68%
- Recall: ~61%

Class-wise mAP50:
- OxygenTank: 77.3%
- NitrogenTank: 76.0%
- FireExtinguisher: 68.5%
- SafetySwitchPanel: 64.2%
- FirstAidBox: 62.8%
- SafetyEquipment: 58.7%
- EmergencyPhone: 48.9%
```

### Inference Outputs:
```python
# Prediction results saved to runs/detect/predict/
# Each detected object will have:
# - Class name
# - Confidence score
# - Bounding box coordinates
# - Annotated image with detections
```

## 📈 Model Performance

### Training Progression:
| Run | Epochs | Augmentation | mAP50 | Improvement |
|-----|--------|--------------|-------|-------------|
| 1   | 10     | Default      | 38.3% | Baseline    |
| 2   | 50     | Default      | 62.2% | +62.4%      |
| 3   | 75     | Mosaic 0.8   | 65.2% | +70.2%      |

### Interpreting Results:
- **mAP50:** Mean Average Precision at IoU threshold 0.5 (higher is better)
- **Confidence Threshold:** Default 0.25 (adjustable in predict.py)
- **IoU Threshold:** 0.45 for NMS (Non-Maximum Suppression)

## 🔧 Troubleshooting

### Common Issues & Solutions:

#### 1. FileNotFoundError: Dataset not found
```python
# Solution: Verify dataset structure
verify_dataset_structure()
# Ensure all paths in yolo_params.yaml are correct
```

#### 2. CUDA Out of Memory
```python
# Solution: Reduce batch size
python train.py --batch-size 8 --epochs 75 --data yolo_params.yaml --weights yolov8s.pt --mosaic 0.8
```

#### 3. Augmentation Parameter Error
```bash
# Use --mosaic instead of --augment
# Correct: python train.py --mosaic 0.8
# Incorrect: python train.py --augment
```

#### 4. Path Configuration Issues
```yaml
# Ensure yolo_params.yaml uses relative paths:
train: ./Train/images
val: ./Val/images
test: ./Test/images
# NOT absolute paths like /content/Train/images
```

#### 5. Low Performance Issues
- **If mAP50 < 30%:** Check dataset quality and labels
- **If mAP50 plateaus early:** Increase training epochs
- **If specific classes perform poorly:** Check class balance in dataset

### Environment Verification Script:
```python
def verify_environment():
    import torch
    import ultralytics
    
    print("🔍 Environment Check:")
    print(f"✅ Python: {sys.version}")
    print(f"✅ PyTorch: {torch.__version__}")
    print(f"✅ CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✅ Ultralytics: {ultralytics.__version__}")
    
    # Check dataset
    verify_dataset_structure()
    
    print("\n🚀 Ready to train!")

verify_environment()
```

## 📞 Support

If you encounter any issues:

1. **Check the troubleshooting section above**
2. **Verify your environment setup**
3. **Ensure dataset structure is correct**
4. **Check GPU availability and memory**

## 📄 License

This project was developed for the HackWithHyderabad Duality AI Challenge by Team AlphaZero.

---

**Team AlphaZero** - Space Station Safety Object Detection System  
*Achieving 65.2% mAP50 for critical safety equipment detection in space environments*
