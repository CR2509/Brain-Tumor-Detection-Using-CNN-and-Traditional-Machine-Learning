"""
Data Reorganization Script
Reorganizes the dataset from 4 classes to 3 classes:
- notumor → no_tumor
- glioma → malignant
- meningioma → benign
- pituitary → benign
"""

import os
import shutil
from pathlib import Path

def reorganize_dataset():
    """Reorganize dataset from 4-class to 3-class structure."""
    
    # Define paths
    archive_dir = Path("archive")
    dataset_dir = Path("dataset")
    
    # Create new directory structure
    for split in ["train", "test"]:
        for class_name in ["no_tumor", "benign", "malignant"]:
            (dataset_dir / split / class_name).mkdir(parents=True, exist_ok=True)
    
    # Mapping: original class → new class
    class_mapping = {
        "notumor": "no_tumor",
        "glioma": "malignant",
        "meningioma": "benign",
        "pituitary": "benign"
    }
    
    # Process Training and Testing data
    for split in ["Training", "Testing"]:
        target_split = "train" if split == "Training" else "test"
        
        source_dir = archive_dir / split
        target_dir = dataset_dir / target_split
        
        # Copy files to new structure
        for old_class, new_class in class_mapping.items():
            source_path = source_dir / old_class
            target_path = target_dir / new_class
            
            if source_path.exists():
                # Copy all files from source to target
                for file in source_path.iterdir():
                    if file.is_file():
                        # Create unique filename if duplicate exists
                        counter = 1
                        new_filename = file.name
                        while (target_path / new_filename).exists():
                            name, ext = file.stem, file.suffix
                            new_filename = f"{name}_{counter}{ext}"
                            counter += 1
                        
                        shutil.copy2(file, target_path / new_filename)
                
                print(f"Copied {old_class} → {new_class} ({split})")
    
    print("\nDataset reorganization completed!")
    print(f"New structure created in: {dataset_dir}")
    
    # Print statistics
    for split in ["train", "test"]:
        print(f"\n{split.upper()} split:")
        for class_name in ["no_tumor", "benign", "malignant"]:
            count = len(list((dataset_dir / split / class_name).iterdir()))
            print(f"  {class_name}: {count} images")

if __name__ == "__main__":
    reorganize_dataset()
