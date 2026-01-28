"""
Traditional Machine Learning Model Training
Uses HOG (Histogram of Oriented Gradients) feature extraction and SVM classifier
"""

import os
import numpy as np
import cv2
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from skimage.feature import hog
from skimage import exposure
import time

# Create results directory
os.makedirs("results", exist_ok=True)
os.makedirs("model", exist_ok=True)

def load_images_from_folder(folder_path, target_size=(128, 128)):
    """
    Load images from a folder and convert to grayscale.
    
    Args:
        folder_path: Path to the folder containing images
        target_size: Target size for resizing images
    
    Returns:
        images: List of preprocessed images
        labels: List of labels
    """
    images = []
    labels = []
    class_name = os.path.basename(folder_path)
    
    print(f"Loading images from: {class_name}")
    
    for filename in os.listdir(folder_path):
        img_path = os.path.join(folder_path, filename)
        if img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            # Read image in grayscale
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                # Resize image
                img = cv2.resize(img, target_size)
                images.append(img)
                labels.append(class_name)
    
    print(f"  Loaded {len(images)} images")
    return images, labels

def extract_hog_features(images, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
    """
    Extract HOG (Histogram of Oriented Gradients) features from images.
    
    Args:
        images: List of grayscale images
        orientations: Number of orientation bins
        pixels_per_cell: Size of cells for HOG
        cells_per_block: Number of cells per block
    
    Returns:
        features: Array of HOG features
    """
    features = []
    
    print("Extracting HOG features...")
    for i, img in enumerate(images):
        # Extract HOG features
        hog_features = hog(
            img,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            visualize=False,
            feature_vector=True
        )
        features.append(hog_features)
        
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(images)} images")
    
    return np.array(features)

def load_dataset():
    """Load training and testing datasets."""
    print("=" * 60)
    print("LOADING DATASET")
    print("=" * 60)
    
    # Load training data
    train_images = []
    train_labels = []
    
    train_dir = Path("dataset/train")
    for class_folder in ["no_tumor", "benign", "malignant"]:
        class_path = train_dir / class_folder
        if class_path.exists():
            images, labels = load_images_from_folder(str(class_path))
            train_images.extend(images)
            train_labels.extend(labels)
    
    # Load testing data
    test_images = []
    test_labels = []
    
    test_dir = Path("dataset/test")
    for class_folder in ["no_tumor", "benign", "malignant"]:
        class_path = test_dir / class_folder
        if class_path.exists():
            images, labels = load_images_from_folder(str(class_path))
            test_images.extend(images)
            test_labels.extend(labels)
    
    print(f"\nTotal training images: {len(train_images)}")
    print(f"Total testing images: {len(test_images)}")
    
    return train_images, train_labels, test_images, test_labels

def train_svm_model():
    """Train SVM model with HOG features."""
    print("\n" + "=" * 60)
    print("TRADITIONAL ML MODEL TRAINING (SVM)")
    print("=" * 60)
    
    # Load dataset
    train_images, train_labels, test_images, test_labels = load_dataset()
    
    # Extract HOG features
    print("\nExtracting features from training images...")
    X_train = extract_hog_features(train_images)
    print(f"Training feature shape: {X_train.shape}")
    
    print("\nExtracting features from testing images...")
    X_test = extract_hog_features(test_images)
    print(f"Testing feature shape: {X_test.shape}")
    
    # Normalize features
    print("\nNormalizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, "model/scaler.pkl")
    print("Scaler saved to model/scaler.pkl")
    
    # Convert labels to numeric
    label_map = {"no_tumor": 0, "benign": 1, "malignant": 2}
    y_train = np.array([label_map[label] for label in train_labels])
    y_test = np.array([label_map[label] for label in test_labels])
    
    # Train SVM
    print("\nTraining SVM classifier...")
    print("This may take several minutes...")
    start_time = time.time()
    
    svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42, probability=True)
    svm_model.fit(X_train_scaled, y_train)
    
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")
    
    # Save model
    joblib.dump(svm_model, "model/svm_model.pkl")
    print("SVM model saved to model/svm_model.pkl")
    
    # Predictions
    print("\nMaking predictions...")
    y_train_pred = svm_model.predict(X_train_scaled)
    y_test_pred = svm_model.predict(X_test_scaled)
    
    # Calculate metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE METRICS")
    print("=" * 60)
    print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"Testing Accuracy:  {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Detailed metrics
    class_names = ["No Tumor", "Benign", "Malignant"]
    precision = precision_score(y_test, y_test_pred, average=None)
    recall = recall_score(y_test, y_test_pred, average=None)
    f1 = f1_score(y_test, y_test_pred, average=None)
    
    print("\nPer-class Metrics (Testing):")
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 50)
    for i, class_name in enumerate(class_names):
        print(f"{class_name:<15} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f}")
    
    # Overall metrics
    avg_precision = precision_score(y_test, y_test_pred, average='weighted')
    avg_recall = recall_score(y_test, y_test_pred, average='weighted')
    avg_f1 = f1_score(y_test, y_test_pred, average='weighted')
    
    print(f"\n{'Weighted Average':<15} {avg_precision:<12.4f} {avg_recall:<12.4f} {avg_f1:<12.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('SVM Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('results/svm_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\nConfusion matrix saved to results/svm_confusion_matrix.png")
    plt.close()
    
    # Classification Report
    report = classification_report(y_test, y_test_pred, 
                                   target_names=class_names, 
                                   output_dict=True)
    
    # Save classification report
    with open('results/classification_reports.txt', 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("TRADITIONAL ML (SVM) CLASSIFICATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(classification_report(y_test, y_test_pred, target_names=class_names))
        f.write("\n\n")
        f.write(f"Training Accuracy: {train_accuracy:.4f}\n")
        f.write(f"Testing Accuracy: {test_accuracy:.4f}\n")
        f.write(f"Training Time: {training_time:.2f} seconds\n")
    
    print("Classification report saved to results/classification_reports.txt")
    
    return svm_model, scaler, test_accuracy

if __name__ == "__main__":
    # Check if dataset exists
    if not os.path.exists("dataset"):
        print("ERROR: Dataset folder not found!")
        print("Please run 'python reorganize_data.py' first to reorganize the dataset.")
        exit(1)
    
    train_svm_model()
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
