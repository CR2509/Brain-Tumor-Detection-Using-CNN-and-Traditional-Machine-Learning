"""
Convolutional Neural Network (CNN) Model Training
Custom CNN architecture for brain tumor detection
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Create directories
os.makedirs("results", exist_ok=True)
os.makedirs("model", exist_ok=True)

def build_cnn_model(input_shape=(224, 224, 3), num_classes=3):
    """
    Build a custom CNN model for brain tumor classification.
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        num_classes: Number of output classes
    
    Returns:
        model: Compiled Keras model
    """
    model = models.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Fourth Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Flatten layer
        layers.Flatten(),
        
        # Dropout for regularization
        layers.Dropout(0.5),
        
        # Fully Connected Layer 1
        layers.Dense(512, activation='relu'),
        
        # Dropout for regularization
        layers.Dropout(0.5),
        
        # Fully Connected Layer 2
        layers.Dense(256, activation='relu'),
        
        # Output Layer with Softmax
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def create_data_generators():
    """
    Create data generators for training and validation with augmentation.
    
    Returns:
        train_generator: Training data generator with augmentation
        validation_generator: Validation data generator without augmentation
    """
    # Image size
    img_size = (224, 224)
    batch_size = 32
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1.0/255.0,  # Normalize pixel values to [0, 1]
        rotation_range=20,  # Random rotation
        width_shift_range=0.2,  # Random horizontal shift
        height_shift_range=0.2,  # Random vertical shift
        shear_range=0.2,  # Random shear
        zoom_range=0.2,  # Random zoom
        horizontal_flip=True,  # Random horizontal flip
        fill_mode='nearest'  # Fill mode for transformations
    )
    
    # No augmentation for validation
    validation_datagen = ImageDataGenerator(
        rescale=1.0/255.0  # Only normalize
    )
    
    # Training generator
    train_dir = Path("dataset/train")
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True,
        seed=42
    )
    
    # Validation generator
    test_dir = Path("dataset/test")
    validation_generator = validation_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False,
        seed=42
    )
    
    return train_generator, validation_generator

def train_cnn_model():
    """Train CNN model on the dataset."""
    print("=" * 60)
    print("CNN MODEL TRAINING")
    print("=" * 60)
    
    # Check if dataset exists
    if not os.path.exists("dataset"):
        print("ERROR: Dataset folder not found!")
        print("Please run 'python reorganize_data.py' first to reorganize the dataset.")
        return
    
    # Create data generators
    print("\nCreating data generators...")
    train_generator, validation_generator = create_data_generators()
    
    # Print class indices
    print("\nClass mapping:")
    for class_name, idx in train_generator.class_indices.items():
        print(f"  {class_name}: {idx}")
    
    print(f"\nTraining samples: {train_generator.samples}")
    print(f"Validation samples: {validation_generator.samples}")
    
    # Build model
    print("\nBuilding CNN model...")
    model = build_cnn_model(input_shape=(224, 224, 3), num_classes=3)
    
    # Display model architecture
    print("\nModel Architecture:")
    model.summary()
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        'model/brain_tumor_cnn.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    # Train model
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    print("This may take a while depending on your hardware...")
    
    start_time = time.time()
    
    history = model.fit(
        train_generator,
        epochs=50,
        validation_data=validation_generator,
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time/60:.2f} minutes")
    
    # Load best model
    model.load_weights('model/brain_tumor_cnn.h5')
    print("Best model loaded from model/brain_tumor_cnn.h5")
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate model
    evaluate_model(model, validation_generator)
    
    return model, history

def plot_training_history(history):
    """Plot training accuracy and loss curves."""
    print("\nGenerating training history plots...")
    
    # Accuracy plot
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    plt.title('Model Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title('Model Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/training_accuracy.png', dpi=300, bbox_inches='tight')
    plt.savefig('results/training_loss.png', dpi=300, bbox_inches='tight')
    print("Training plots saved to results/training_accuracy.png and results/training_loss.png")
    plt.close()

def evaluate_model(model, validation_generator):
    """Evaluate model and generate confusion matrix and classification report."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Reset generator
    validation_generator.reset()
    
    # Get predictions
    print("Generating predictions...")
    predictions = model.predict(validation_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = validation_generator.classes
    
    # Get class names
    class_names = list(validation_generator.class_indices.keys())
    class_names_sorted = [class_names[i] for i in sorted(validation_generator.class_indices.values())]
    class_names_display = ["No Tumor", "Benign", "Malignant"]
    
    # Calculate accuracy
    accuracy = np.mean(predicted_classes == true_classes)
    print(f"\nValidation Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Confusion Matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names_display, yticklabels=class_names_display)
    plt.title('CNN Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('results/cnn_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("Confusion matrix saved to results/cnn_confusion_matrix.png")
    plt.close()
    
    # Classification Report
    report = classification_report(true_classes, predicted_classes,
                                   target_names=class_names_display,
                                   output_dict=True)
    
    print("\nClassification Report:")
    print(classification_report(true_classes, predicted_classes,
                                target_names=class_names_display))
    
    # Append to classification reports file
    with open('results/classification_reports.txt', 'a') as f:
        f.write("\n" + "=" * 60 + "\n")
        f.write("CNN CLASSIFICATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(classification_report(true_classes, predicted_classes,
                                      target_names=class_names_display))
        f.write(f"\nValidation Accuracy: {accuracy:.4f}\n")
    
    print("Classification report appended to results/classification_reports.txt")

if __name__ == "__main__":
    # Check GPU availability
    print("TensorFlow version:", tf.__version__)
    print("GPU Available:", tf.config.list_physical_devices('GPU'))
    
    train_cnn_model()
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
