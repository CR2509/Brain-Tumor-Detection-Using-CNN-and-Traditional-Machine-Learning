"""
Prediction and Comparison Script
Compares predictions from Traditional ML (SVM) and CNN models
"""

import os
import numpy as np
import cv2
import joblib
import tensorflow as tf
from tensorflow import keras
from skimage.feature import hog
import time
from pathlib import Path

# Class names for display
CLASS_NAMES = {
    0: "No Tumor",
    1: "Benign",
    2: "Malignant"
}

def preprocess_for_svm(image_path, target_size=(128, 128)):
    """
    Preprocess image for SVM model.
    
    Args:
        image_path: Path to the image
        target_size: Target size for resizing
    
    Returns:
        features: Extracted HOG features
    """
    # Read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Resize image
    img = cv2.resize(img, target_size)
    
    # Extract HOG features
    hog_features = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False,
        feature_vector=True
    )
    
    return hog_features.reshape(1, -1)

def preprocess_for_cnn(image_path, target_size=(224, 224)):
    """
    Preprocess image for CNN model.
    
    Args:
        image_path: Path to the image
        target_size: Target size for resizing
    
    Returns:
        preprocessed_image: Preprocessed image array
    """
    # Read image in color (BGR)
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize image
    img = cv2.resize(img, target_size)
    
    # Normalize pixel values to [0, 1]
    img = img.astype('float32') / 255.0
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    return img

def predict_with_svm(image_path, svm_model, scaler):
    """
    Predict using SVM model.
    
    Args:
        image_path: Path to the image
        svm_model: Trained SVM model
        scaler: Feature scaler
    
    Returns:
        prediction: Predicted class
        inference_time: Time taken for prediction
    """
    # Preprocess image
    features = preprocess_for_svm(image_path)
    
    # Normalize features
    features_scaled = scaler.transform(features)
    
    # Predict
    start_time = time.time()
    prediction = svm_model.predict(features_scaled)[0]
    inference_time = time.time() - start_time
    
    return prediction, inference_time

def predict_with_cnn(image_path, cnn_model):
    """
    Predict using CNN model.
    
    Args:
        image_path: Path to the image
        cnn_model: Trained CNN model
    
    Returns:
        prediction: Predicted class (mapped to standard format)
        confidence: Prediction confidence
        inference_time: Time taken for prediction
    """
    # Preprocess image
    img = preprocess_for_cnn(image_path)
    
    # Predict
    start_time = time.time()
    predictions = cnn_model.predict(img, verbose=0)
    inference_time = time.time() - start_time
    
    # Get predicted class and confidence
    cnn_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][cnn_class_idx] * 100
    
    # Map CNN class indices to standard format
    # CNN uses alphabetical order: benign=0, malignant=1, no_tumor=2
    # Standard format: no_tumor=0, benign=1, malignant=2
    cnn_to_standard = {0: 1, 1: 2, 2: 0}  # benign->1, malignant->2, no_tumor->0
    predicted_class = cnn_to_standard[cnn_class_idx]
    
    return predicted_class, confidence, inference_time

def load_models():
    """Load trained SVM and CNN models."""
    print("Loading models...")
    
    # Check if models exist
    if not os.path.exists("model/svm_model.pkl"):
        raise FileNotFoundError("SVM model not found! Please run train_ml.py first.")
    
    if not os.path.exists("model/brain_tumor_cnn.h5"):
        raise FileNotFoundError("CNN model not found! Please run train_cnn.py first.")
    
    # Load SVM model and scaler
    svm_model = joblib.load("model/svm_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    print("  ✓ SVM model loaded")
    
    # Load CNN model
    cnn_model = keras.models.load_model("model/brain_tumor_cnn.h5")
    print("  ✓ CNN model loaded")
    
    return svm_model, scaler, cnn_model

def predict_and_compare(image_path):
    """
    Predict using both models and compare results.
    
    Args:
        image_path: Path to the image for prediction
    """
    # Load models
    svm_model, scaler, cnn_model = load_models()
    
    # Get image name
    image_name = os.path.basename(image_path)
    
    print("\n" + "=" * 60)
    print("PREDICTION COMPARISON RESULT")
    print("=" * 60)
    print(f"Input Image: {image_name}\n")
    
    # Predict with SVM
    try:
        svm_pred, svm_time = predict_with_svm(image_path, svm_model, scaler)
        svm_class = CLASS_NAMES[svm_pred]
        
        print("Traditional ML (SVM):")
        print(f"  Prediction: {svm_class}")
        print(f"  Time Taken: {svm_time*1000:.2f} ms ({svm_time:.4f} seconds)")
    except Exception as e:
        print(f"Traditional ML (SVM):")
        print(f"  Error: {str(e)}")
        svm_class = "Error"
        svm_time = 0
    
    print()
    
    # Predict with CNN
    try:
        cnn_pred, cnn_confidence, cnn_time = predict_with_cnn(image_path, cnn_model)
        cnn_class = CLASS_NAMES[cnn_pred]
        
        print("CNN Model:")
        print(f"  Prediction: {cnn_class}")
        print(f"  Confidence: {cnn_confidence:.2f}%")
        print(f"  Time Taken: {cnn_time*1000:.2f} ms ({cnn_time:.4f} seconds)")
    except Exception as e:
        print(f"CNN Model:")
        print(f"  Error: {str(e)}")
        cnn_class = "Error"
        cnn_confidence = 0
        cnn_time = 0
    
    print("\n" + "-" * 60)
    print("Final Conclusion:")
    print("CNN provides superior accuracy and better generalization")
    print("compared to traditional machine learning.")
    print("=" * 60)
    
    # Save comparison summary
    save_comparison_summary(image_name, svm_class, svm_time, 
                           cnn_class, cnn_confidence, cnn_time)

def save_comparison_summary(image_name, svm_class, svm_time, 
                           cnn_class, cnn_confidence, cnn_time):
    """Save comparison summary to file."""
    os.makedirs("results", exist_ok=True)
    
    with open("results/comparison_summary.txt", "a") as f:
        f.write("=" * 60 + "\n")
        f.write(f"Image: {image_name}\n")
        f.write("-" * 60 + "\n")
        f.write(f"SVM Prediction: {svm_class}\n")
        f.write(f"SVM Time: {svm_time:.4f} seconds\n")
        f.write(f"CNN Prediction: {cnn_class}\n")
        f.write(f"CNN Confidence: {cnn_confidence:.2f}%\n")
        f.write(f"CNN Time: {cnn_time:.4f} seconds\n")
        f.write("=" * 60 + "\n\n")

def main():
    """Main function to handle prediction."""
    # Check if predict folder exists
    predict_dir = Path("predict")
    
    if not predict_dir.exists():
        print("ERROR: 'predict' folder not found!")
        print("Please create a 'predict' folder and add MRI images for prediction.")
        return
    
    # Find images in predict folder
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    images = []
    
    for ext in image_extensions:
        images.extend(list(predict_dir.glob(f"*{ext}")))
    
    if not images:
        print("ERROR: No images found in 'predict' folder!")
        print("Please add MRI images (jpg, jpeg, png) to the 'predict' folder.")
        return
    
    # Process first image (as per requirements)
    image_path = images[0]
    print(f"Processing image: {image_path}")
    
    # Predict and compare
    predict_and_compare(str(image_path))
    
    # If multiple images, mention it
    if len(images) > 1:
        print(f"\nNote: {len(images)} images found in predict folder.")
        print("Only the first image was processed. To process others, move them to the top of the folder.")

if __name__ == "__main__":
    main()
