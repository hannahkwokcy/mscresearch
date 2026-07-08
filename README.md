# LIFE703 Research Project
This repository contains the codes and outputs for the MSc Bioinformatics research project on digital camera images cataract detection and classification using convolutional neural network.

# Objectives
- Develop a pre-processing model for image segmentation to enhance CNN model performance
- Select, adapt and train selected CNN models for binary detection and multiclass classification
- Conduct a supplementary investigation into the effectiveness of foundation models using a similar methodological framework as the primary analysis
- Evaluate, compare and recommend suitable models for future development and use

# Background
Cataract is characterised by clouding of the lens and is a leading cause of blindness worldwide. Underdiagnosis remains a major challenge and results in functional impairments, prompting artificial intelligence assisted solutions. Current cataract research heavily focuses on surgical treatment methods while developed detection models utilise medical photographs that are inaccessible for most. Convolution neural networks (CNN) is a feedforward neural network strong in image-based pattern recognition tasks by kernel optimisation. This research adapts existing CNN models to detect and classify cataract cases in digital camera images.

# Dataset
The training dataset for binary detection was obtained from https://github.com/krishnabojha/Cataract_Detection-using-CNN, containing 5,154 normal images and 4,514 cataract images. The external testing dataset collected from https://www.kaggle.com/datasets/nandanp6/cataract-image-dataset consisted of 306 normal images and 306 cataract images. Multiclass classification training images were collected from https://github.com/piygot5/Cataract-Detection-and-Classification, containing 166 normal, 220 mild cataract and 164 severe cataract images. External testing images from https://universe.roboflow.com/cataract/cataract-v01/dataset/7 contained 94 normal, 107 mild and 98 severe cataract images. 80% of the training dataset was used for training and the remaining 20% for internal testing. Grouped 5-fold cross-validation was performed with images divided into mutually exclusive training and validation sets.

# Repository Contents
The `segmentation` folder contains the following subfolders and files:
- create_masks.py: Python code to convert manually annotated images into masks
- non-segmented.pdf: training results of ResNet50 using the non-segmented original datasets
- segmentation.py: Python code to perform image segmentation
- segmented.pdf: training results of ResNet50 using segmented datasets


The `Binary_Detection` folder contains the following subfolders and files:
- `CNN`:
	- {model}.py: Python code of each model for binary classification using segmented datasets
- `Foundation_Models`:
	- {model}.py: Python code of each model for binary classification using segmented datasets

The `Multiclass_Classification` folder contains the following subfolders and files:
- `CNN`:
	- {model}.py: Python code of each model for binary classification using segmented datasets
- `Foundation_Models`:
	- {model}.py: Python code of each model for binary classification using segmented datasets

The `Grad-CAM++` folder contains the following subfolders and files:
- `binary_mobilenet.py`: Python code for generating Grad-CAM++ images using the MobileNetV2 model
- `binary_resnet.py`: Python code for generating Grad-CAM++ images using the ResNet50 model
- `multiclass_mobilenet.py`: Python code for generating Grad-CAM++ images using the MobileNetV2 model
- `multiclass_resnet.py`: Python code for generating Grad-CAM++ images using the ResNet50 model
- `Results`:
	- {model}_{image_type}.png: Resulting Grad-CAM++ image overlays

# Features
- Progressive Relaxation Segmentation Cascade: Automated U-Net pipeline achieving a Dice Coefficient of 0.70 to isolate the pupillary region, systematically mitigating "shortcut learning" from skin/eyelash artifacts.
- Ordinal Multiclass Grading: Implements the CORAL (Consistent Ordinal Regression for Neural Networks) loss framework to respect the continuous biological progression of cataract severity (Normal, Mild, Severe).
- Multi-Architecture Benchmarking: Comprehensive cross-evaluation comparing traditional CNN architectures (ResNet50, DenseNet121, MobileNetV2) against large-scale Vision Foundation Models (CLIP, DINOv2).
- Rigorous Generalization Testing: All pipelines evaluated via 5-fold cross-validation alongside strictly isolated external cohort testing to map real-world deployment performance.
- Visual Model Explainability: Native integration of Grad-CAM++ feature attribution mapping to visually audit networks and verify anatomically grounded clinical decisions.

# Pre-requisites
Before running the scripts, ensure  Python 3.8+ is installed. A CUDA-capable GPU is highly recommended for running the  models efficiently.

1. Install PyTorch (with GPU Support)
Because PyTorch installation depends on your local hardware, please install it first using the command appropriate for your system. For CUDA 11.8 support, run:
```bash
pip install torch==1.10.1 torchvision==0.11.2 --extra-index-url https://download.pytorch.org/whl/cu113
```
2. Install the remaining dependencies
Once PyTorch is installed, you can install the rest of the required packages using the requirements.txt file:
```bash
pip install -r requirements.txt
```
# Usage

Follow these steps in order to replicate the pipeline, from raw data processing to explainability mapping:


```bash
# Image Segmentation
python segmentation/segmentation.py

# Example: Train ResNet50 for binary detection
python Binary_Detection/CNN/resnet50.py

# Example: Run CLIP zero-shot evaluation
python Binary_Detection/Foundation_Models/clip.py

# Example: ResNet50 for multiclass classification
python Multiclass_Classification/CNN/resnet50_coral.py

# Example: Run Grad-Cam++ analysis
python Grad-CAM++/binary_resnet50.py
```
