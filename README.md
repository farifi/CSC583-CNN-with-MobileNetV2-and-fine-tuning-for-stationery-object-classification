# ✏️ Stationery Object Detection & Classification

## Introduction
This project of **CSC583: Artificial Intelligence Algorithm** implements an intelligent system to detect and classify common stationery items using Deep Learning. By combining a Convolutional Neural Network (CNN) with Computer Vision (OpenCV), the system can locate an object in a live webcam feed, draw a tracking bounding box, and identify the item with high confidence. This project aims to demonstrate how lightweight AI models can be deployed for real-time edge applications.

## Objective
- Develop a CNN model to classify stationery into 5 distinct categories.
- Implement a real-time tracking system that "locks" onto objects only when recognized by the AI.
- Provide a cross-platform desktop application (Windows/macOS) for easy user interaction.
- Utilize Transfer Learning (MobileNetV2) to ensure the model is fast enough for live video processing.

## Dataset Description
The model is trained on a custom dataset of 5 stationery classes:
- Calculator
- Ruler
- Pen
- Scissor
- Eraser

The data was preprocessed and augmented (rotation, zoom, flips) to ensure the model recognizes these items under different lighting and angles.

The dataset consists of a total of 500 images (100 each class, consists of 70 for train and 30 for test), organized into directories corresponding to each class.

## Steps and Tasks Performed
### 1. Data Engineering
- Image normalization and resizing to 224x224 pixels.
- Data augmentation to prevent overfitting and improve field accuracy.

### 2. CNN with transfer learning and fine-tuning Model Development
- **Base Model**: MobileNetV2 (Pre-trained on ImageNet).
- **Top Layers**: Custom Global Average Pooling and Dense layers.
- **Optimization**: Adam optimizer with Categorical Cross entropy loss.
- **Evaluation**: Analysis of accuracy, precision, and recall via Confusion Matrix.

### 3. Application Features
- **Object Lock**: The UI draws a grey "search" box that turns Cyan and says "LOCKED" only when the CNN confirms the object identity.
- **Morphological Merging**: Uses OpenCV dilation to ensure the box covers the entire object (e.g., the whole calculator body, not just the screen).
- **Drag & Drop**: Supports dragging an image file directly into the app for instant classification.

## Model Architectures
### CNN Model (Custom Architecture)

To establish a baseline, a custom Convolutional Neural Network (CNN) was designed to learn stationery features from the ground up:
- **Preprocessing**: Images are normalized and subjected to data augmentation (random flipping, rotation, and zoom) to improve model generalization.
- **Feature Extraction**: Multiple convolutional layers utilize ReLU activation to extract spatial patterns from stationery shapes.
- **Dimensionality Reduction**: MaxPooling layers are implemented to reduce the spatial dimensions of the feature maps, focusing on the most important data.
- **Regularization**: Dropout layers are included to prevent overfitting by randomly deactivating neurons during training.
- **Classification**: Final Dense layers use a Softmax activation function to output probabilities for the 5 stationery categories.

### MobileNetV2-based Model (Transfer Learning)
For the final real-time application, we utilized Transfer Learning to create a high-performance, lightweight model:
- **Base Model**: We used a pre-trained MobileNetV2 model (trained on the ImageNet dataset) as the backbone for its efficiency on mobile and desktop CPUs.
- **Feature Integration**: The base model's weights were frozen to preserve learned low-level features (edges, textures), while custom dense layers were added on top to classify our specific stationery items.
- **Optimization**: Early Stopping was implemented during training to monitor validation loss and stop the process once the model stopped improving, preventing overfitting.

### Fine-Tuning the Model
To further boost accuracy for specific stationery items like the calculator and ruler:
- **Unfreezing**: We strategically unfroze the top layers of the MobileNetV2 base. 
- **Retraining**: The model was retrained with a very low learning rate, allowing the pre-trained weights to subtly adapt to the unique visual characteristics of the stationery dataset.

## 🛠️ Installation and Usage

1. Clone the Repository
   ```bash
   git clone https://github.com/MariahFerns/Stationery-Classifier.git
   cd Stationery-Classifier

2. Create a Virtual Environment:

   This creates a dedicated folder called .venv on your specific machine.
- On Windows:
   ```bash
   python -m venv .venv
- On macOS / Linux:
   ```bash
   python3 -m venv .venv

3. Activate the Environment

   You must "enter" the environment before installing the packages.
- On Windows:
   ```bash
   .venv\Scripts\activate
- On macOS/Linux:
   ```bash
   source .venv/bin/activate

4. Install Required Packages

   Now, install the AI and vision libraries into your fresh environment:
   ```bash
   pip install -r requirements.txt

5. Unzip the dataset /notebooks/content/Stationery_dataset.Zip folder

7. Run the StationeryClassiferApp.py Application
   ```bash
   python StationeryClassifierApp.py

8. Load the model `stationery_model_final_fine_tuned.keras`.

9. You can put the image input by click `load image` button or drag the image from folder and drop it in the box or you can use the webcam to detect the stationery objects. 

## Results and Findings
- **Transfer Learning Superiority**: Utilizing a pre-trained MobileNetV2 model yielded significantly higher accuracy and faster convergence compared to training a CNN architecture from scratch. 
- **Architecture Optimization**: Adding a minimal number of custom Dense layers on top of the pre-trained base reduced model complexity, which helped prevent overfitting and improved real-time inference speed.
- **Morphological Processing**: Implementing Dilation during the webcam preprocessing phase was crucial; it allowed the system to merge fragmented parts (like calculator buttons and screens) into a single, cohesive bounding box for better tracking.
- **Fine-Tuning Trade-offs**: While unfreezing the base model's top layers can boost accuracy for specific items like rulers, it requires a very low learning rate to avoid "catastrophic forgetting" of the original pre-trained features.

## Conclusion
This project successfully developed an automated stationery classification system using deep learning. By integrating a MobileNetV2 backbone with OpenCV-based object tracking, the system can accurately identify and "lock" onto items in a live video feed.

The MobileNetV2-based approach proved to be the most effective for this use case, offering a lightweight architecture perfect for real-time desktop or mobile deployment. This tool demonstrates how computer vision can reduce manual errors in inventory management and provide a more efficient, bias-free method for object recognition in a workspace environment.
