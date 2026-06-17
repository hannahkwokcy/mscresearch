# LIFE703 Research Project
This repository contains the codes and outputs for the MSc Bioinformatics research project on digital camera images cataract detection and classification using convolutional neural network.

# Objectives
- Develop a pre-processing model for image segmentation to enhance CNN model performance
- Select, adapt and train selected CNN models for binary detection and multi-class classification
- Evaluate, compare and recommend suitable models for future development and use

# Background
Cataract is characterised by clouding of the lens and is a leading cause of blindness worldwide. Underdiagnosis remains a major challenge and results in functional impairments, prompting artificial intelligence assisted solutions. Current cataract research heavily focuses on surgical treatment methods while developed detection models utilise medical photographs that are inaccessible for most. Convolution neural networks (CNN) is a feedforward neural network strong in image-based pattern recognition tasks by kernel optimisation. This research adapts existing CNN models to detect and classify cataract cases in digital camera images.

# Dataset
The original dataset for the binary classification is obtained from the train directory of https://github.com/krishnabojha/Cataract_Detection-using-CNN, which contains 4354 cataract and 3714 normal images used for training. The external validation dataset is obtained from https://www.kaggle.com/datasets/nandanp6/cataract-image-dataset, with all 306 cataract and 306 normal images used for testing. Both datasets are pre-processed with a pre-segmentation model trained with 240 manually curated binary image masks by applying a three-phase circle crop to isolate the iris.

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
- `binary_mobilenet.py`: Python code for generating Grad-CAM++ images using the ResNet50 model
- `multiclass_mobilenet.py`: Python code for generating Grad-CAM++ images using the MobileNetV2 model
- `multiclass_mobilenet.py`: Python code for generating Grad-CAM++ images using the ResNet50 model
- `Results`:
	- {model}_{image_type}.png: Resulting Grad-CAM++ image overlays
# Pre-requisites

# Features
