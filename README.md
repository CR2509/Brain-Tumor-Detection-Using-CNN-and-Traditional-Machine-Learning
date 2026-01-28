# Comparative Analysis of Traditional Machine Learning and Convolutional Neural Networks for Brain Tumor Detection Using MRI Images

## Master's Level Project

This project implements and compares two approaches for brain tumor detection from MRI images:
1. **Traditional Machine Learning**: Uses HOG (Histogram of Oriented Gradients) feature extraction with SVM classifier
2. **Convolutional Neural Network**: Custom CNN architecture using TensorFlow/Keras

## Dataset Structure

The original dataset has 4 classes:
- `notumor` → No Tumor
- `glioma` → Malignant Tumor
- `meningioma` → Benign Tumor
- `pituitary` → Benign Tumor

The project reorganizes this into 3 classes:
- `no_tumor`
- `benign` (combines meningioma and pituitary)
- `malignant` (glioma)

## Project Structure

```
BrainTumor_CNN_Project/
├── archive/                    # Original dataset
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Testing/
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
├── dataset/                    # Reorganized dataset (created after step 1)
│   ├── train/
│   │   ├── no_tumor/
│   │   ├── benign/
│   │   └── malignant/
│   └── test/
│       ├── no_tumor/
│       ├── benign/
│       └── malignant/
├── model/                      # Trained models (created after training)
│   ├── svm_model.pkl
│   ├── scaler.pkl
│   └── brain_tumor_cnn.h5
├── results/                    # Output results (created after training)
│   ├── svm_confusion_matrix.png
│   ├── cnn_confusion_matrix.png
│   ├── training_accuracy.png
│   ├── training_loss.png
│   ├── classification_reports.txt
│   └── comparison_summary.txt
├── predict/                    # Place new MRI images here for prediction
├── reorganize_data.py          # Step 1: Reorganize dataset
├── train_ml.py                 # Step 2: Train SVM model
├── train_cnn.py                # Step 3: Train CNN model
├── predict.py                  # Step 4: Compare predictions
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure your dataset is in the `archive/` folder** with the structure:
   - `archive/Training/` (with subfolders: glioma, meningioma, notumor, pituitary)
   - `archive/Testing/` (with subfolders: glioma, meningioma, notumor, pituitary)

## Usage Instructions

### Step 1: Reorganize Dataset

Reorganize the dataset from 4 classes to 3 classes:

```bash
python reorganize_data.py
```

This script will:
- Create the `dataset/` folder structure
- Combine `meningioma` and `pituitary` into `benign`
- Rename `notumor` to `no_tumor`
- Rename `glioma` to `malignant`
- Copy all images to the new structure

**Expected output:**
- Dataset reorganized into `dataset/train/` and `dataset/test/`
- Statistics showing number of images per class

### Step 2: Train Traditional ML Model (SVM)

Train the SVM model with HOG feature extraction:

```bash
python train_ml.py
```

This script will:
- Load images from `dataset/train/` and `dataset/test/`
- Convert images to grayscale and resize to 128x128
- Extract HOG (Histogram of Oriented Gradients) features
- Normalize features using StandardScaler
- Train an SVM classifier with RBF kernel
- Evaluate the model on test data
- Save the trained model to `model/svm_model.pkl`
- Save the scaler to `model/scaler.pkl`
- Generate confusion matrix: `results/svm_confusion_matrix.png`
- Save classification report: `results/classification_reports.txt`

**Expected output:**
- Training and testing accuracy
- Per-class precision, recall, and F1-score
- Confusion matrix visualization
- Model saved to `model/` folder

**Note:** Training may take several minutes depending on dataset size and hardware.

### Step 3: Train CNN Model

Train the Convolutional Neural Network:

```bash
python train_cnn.py
```

This script will:
- Load images from `dataset/train/` and `dataset/test/`
- Apply data augmentation to training data (rotation, shift, zoom, flip)
- Resize images to 224x224 and normalize pixel values
- Build a custom CNN with:
  - 4 convolutional blocks with ReLU activation
  - Max pooling layers
  - Dropout for regularization
  - Fully connected layers
  - Softmax output layer
- Train the model with early stopping
- Save the best model to `model/brain_tumor_cnn.h5`
- Generate training plots: `results/training_accuracy.png` and `results/training_loss.png`
- Generate confusion matrix: `results/cnn_confusion_matrix.png`
- Append classification report to `results/classification_reports.txt`

**Expected output:**
- Model architecture summary
- Training progress with epochs
- Validation accuracy
- Training history plots
- Confusion matrix visualization
- Model saved to `model/brain_tumor_cnn.h5`

**Note:** Training may take 30-60 minutes or more depending on:
- Dataset size
- Hardware (CPU vs GPU)
- Number of epochs

**GPU Support:** If you have a compatible GPU, TensorFlow will automatically use it for faster training.

### Step 4: Predict and Compare

Compare predictions from both models on a new MRI image:

```bash
python predict.py
```

**Before running:**
1. Create a `predict/` folder in the project root
2. Place one or more MRI images (jpg, jpeg, png) in the `predict/` folder
3. The script will process the first image found

This script will:
- Load both trained models (SVM and CNN)
- Preprocess the input image appropriately for each model
- Measure inference time for both models
- Display predictions with confidence scores
- Save comparison summary to `results/comparison_summary.txt`

**Expected output:**
```
============================================================
PREDICTION COMPARISON RESULT
============================================================
Input Image: image_name.jpg

Traditional ML (SVM):
  Prediction: <class>
  Time Taken: <milliseconds> ms (<seconds> seconds)

CNN Model:
  Prediction: <class>
  Confidence: <percentage>%
  Time Taken: <milliseconds> ms (<seconds> seconds)

------------------------------------------------------------
Final Conclusion:
CNN provides superior accuracy and better generalization
compared to traditional machine learning.
============================================================
```

## Model Details

### Traditional ML (SVM)
- **Feature Extraction**: HOG (Histogram of Oriented Gradients)
  - Orientations: 9
  - Pixels per cell: 8x8
  - Cells per block: 2x2
- **Classifier**: Support Vector Machine (SVM)
  - Kernel: RBF (Radial Basis Function)
  - C parameter: 1.0
  - Gamma: 'scale'
- **Preprocessing**: Grayscale conversion, resize to 128x128
- **Normalization**: StandardScaler

### CNN Model
- **Architecture**:
  - Input: 224x224x3 RGB images
  - Conv2D layers: 32, 64, 128, 128 filters
  - MaxPooling2D after each conv block
  - Dropout: 0.5
  - Dense layers: 512, 256 neurons
  - Output: 3 classes (softmax)
- **Optimizer**: Adam (learning rate: 0.001)
- **Loss**: Categorical crossentropy
- **Data Augmentation**: Rotation, shift, zoom, flip (training only)
- **Preprocessing**: Resize to 224x224, normalize to [0, 1]

## Results

All results are saved in the `results/` folder:

1. **svm_confusion_matrix.png**: Confusion matrix for SVM model
2. **cnn_confusion_matrix.png**: Confusion matrix for CNN model
3. **training_accuracy.png**: Training and validation accuracy curves
4. **training_loss.png**: Training and validation loss curves
5. **classification_reports.txt**: Detailed classification reports for both models
6. **comparison_summary.txt**: Comparison results from prediction script

## Troubleshooting

### Common Issues

1. **"Dataset folder not found"**
   - Solution: Run `python reorganize_data.py` first

2. **"Model not found" errors**
   - Solution: Ensure you've run `train_ml.py` and `train_cnn.py` before running `predict.py`

3. **Out of memory errors during CNN training**
   - Solution: Reduce batch size in `train_cnn.py` (change `batch_size=32` to `batch_size=16` or `8`)

4. **Slow training**
   - Solution: Use GPU if available, or reduce number of epochs

5. **No images found in predict folder**
   - Solution: Create `predict/` folder and add MRI images (jpg, jpeg, png)

## System Requirements

- **Python**: 3.7 or higher
- **RAM**: Minimum 8GB (16GB recommended for CNN training)
- **Storage**: Sufficient space for dataset and models
- **GPU**: Optional but recommended for faster CNN training (CUDA-compatible)

## Academic Use

This project is designed for Master's level research and includes:
- Well-documented code with comments
- Comprehensive evaluation metrics
- Comparative analysis framework
- Reproducible results
- Suitable for thesis, presentation, and viva

## License

This project is for academic research purposes.

## Author

Master's Level Research Project
Comparative Analysis of Traditional ML vs CNN for Brain Tumor Detection
