"""
Data Augmentation Script for Quality Detection Dataset
This script creates multiple augmented versions of your existing images
to increase the dataset size for better training.
"""

import os
import torch
from torchvision import transforms
from PIL import Image
import random

def create_augmented_dataset(source_dir='data', target_dir='data_augmented', augment_factor=10):
    """
    Create augmented versions of the existing dataset
    
    Args:
        source_dir: Original data directory
        target_dir: Directory to save augmented data
        augment_factor: Number of augmented versions per original image
    """
    
    # Define aggressive augmentation transforms
    augment_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
    ])
    
    # Create target directory structure
    for split in ['train', 'val']:
        for class_name in ['good', 'defect']:
            os.makedirs(os.path.join(target_dir, split, class_name), exist_ok=True)
    
    total_created = 0
    
    # Process each split and class
    for split in ['train', 'val']:
        for class_name in ['good', 'defect']:
            source_path = os.path.join(source_dir, split, class_name)
            target_path = os.path.join(target_dir, split, class_name)
            
            if not os.path.exists(source_path):
                continue
                
            # Get all image files
            image_files = [f for f in os.listdir(source_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            print(f"Processing {split}/{class_name}: {len(image_files)} original images")
            
            # Copy original images first
            for img_file in image_files:
                original_img = Image.open(os.path.join(source_path, img_file)).convert('RGB')
                original_img.save(os.path.join(target_path, f"orig_{img_file}"))
            
            # Create augmented versions
            for img_file in image_files:
                img_path = os.path.join(source_path, img_file)
                img = Image.open(img_path).convert('RGB')
                
                for i in range(augment_factor):
                    # Apply random augmentation
                    augmented_img = augment_transforms(img)
                    
                    # Convert back to PIL Image for saving
                    if isinstance(augmented_img, torch.Tensor):
                        # Convert tensor back to PIL
                        augmented_img = transforms.ToPILImage()(augmented_img)
                    
                    # Save augmented image
                    name, ext = os.path.splitext(img_file)
                    aug_filename = f"aug_{i:02d}_{name}{ext}"
                    augmented_img.save(os.path.join(target_path, aug_filename))
                    total_created += 1
    
    print(f"\n✅ Dataset augmentation complete!")
    print(f"Created {total_created} augmented images")
    print(f"Augmented dataset saved to: {target_dir}")
    
    # Print new dataset statistics
    print("\n📊 New Dataset Statistics:")
    for split in ['train', 'val']:
        for class_name in ['good', 'defect']:
            path = os.path.join(target_dir, split, class_name)
            if os.path.exists(path):
                count = len([f for f in os.listdir(path) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                print(f"  {split}/{class_name}: {count} images")

def create_simple_augmentations():
    """
    Create a few simple augmentations without complex transforms
    """
    simple_transforms = [
        transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=1.0),  # Always flip
        ]),
        transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(degrees=10),
        ]),
        transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.3),
        ]),
        transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(contrast=0.3),
        ]),
    ]
    
    total_created = 0
    
    for split in ['train', 'val']:
        for class_name in ['good', 'defect']:
            source_path = os.path.join('data', split, class_name)
            
            if not os.path.exists(source_path):
                continue
                
            image_files = [f for f in os.listdir(source_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            for img_file in image_files:
                img_path = os.path.join(source_path, img_file)
                img = Image.open(img_path).convert('RGB')
                
                for i, transform in enumerate(simple_transforms):
                    augmented_img = transform(img)
                    
                    # Save in the same directory
                    name, ext = os.path.splitext(img_file)
                    aug_filename = f"simple_aug_{i}_{name}{ext}"
                    augmented_img.save(os.path.join(source_path, aug_filename))
                    total_created += 1
    
    print(f"Created {total_created} simple augmentations in original directories")

if __name__ == "__main__":
    print("🔄 Creating augmented dataset...")
    print("Choose augmentation method:")
    print("1. Simple augmentations (adds to existing folders)")
    print("2. Full augmentation (creates new folder structure)")
    
    choice = input("Enter choice (1 or 2, default=1): ").strip()
    
    if choice == "2":
        augment_factor = int(input("Enter augmentation factor (default=5): ") or "5")
        create_augmented_dataset(augment_factor=augment_factor)
    else:
        create_simple_augmentations()
    
    print("\n🎯 Now you can retrain with more data!")
    print("Run: python trainer.py")
