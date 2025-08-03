import torch
import torch.nn
from torchvision import models, transforms
from torch.utils.data import Dataset
from PIL import Image
import os

# Simple dataset wrapper assuming folder structure: root/{good,defect}/*.png
class QualityDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.imgs = []
        self.labels = []
        self.transform = transform
        for label_name, label in [('good', 0), ('defect', 1)]:
            folder = os.path.join(root_dir, split, label_name)
            if not os.path.isdir(folder):
                continue
            for fname in os.listdir(folder):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.imgs.append(os.path.join(folder, fname))
                    self.labels.append(label)
    def __len__(self):
        return len(self.imgs)
    def __getitem__(self, idx):
        img = Image.open(self.imgs[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

def get_model(num_classes=2):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    
    # Freeze early layers to prevent overfitting on small dataset
    for param in model.features[:4].parameters():
        param.requires_grad = False
    
    # replace classifier with dropout for regularization
    in_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(0.5),
        torch.nn.Linear(in_features, num_classes)
    )
    return model

def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((256, 256)),  # Slightly larger initial size
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # Random crop for more variation
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),  # Add vertical flip
            transforms.RandomRotation(degrees=15),  # Add rotation
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),  # More aggressive color jitter
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        # Validation transform - no augmentation
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
