import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from model_utils import QualityDataset, get_model, get_transforms
from tqdm import tqdm
import os

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = get_model()
    model = model.to(device)

    transform_train = get_transforms(train=True)
    transform_val = get_transforms(train=False)
    train_ds = QualityDataset('data', split='train', transform=transform_train)
    val_ds = QualityDataset('data', split='val', transform=transform_val)
    
    print(f"Training samples: {len(train_ds)}, Validation samples: {len(val_ds)}")
    
    # Check class distribution
    train_labels = [train_ds[i][1] for i in range(len(train_ds))]
    val_labels = [val_ds[i][1] for i in range(len(val_ds))]
    print(f"Train - Good: {train_labels.count(0)}, Defect: {train_labels.count(1)}")
    print(f"Val - Good: {val_labels.count(0)}, Defect: {val_labels.count(1)}")

    # Adjust batch size for very small dataset
    batch_size = min(2, len(train_ds))  # Use smaller batch size for tiny dataset
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=len(val_ds))  # Use all validation data at once

    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0], device=device))  # weight defect higher if imbalance
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # Increased learning rate for small dataset
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)  # Learning rate decay
    best_recall = 0.0

    for epoch in range(1, 11):
        model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch} Training"):
            imgs = imgs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch} - Average Loss: {avg_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # validation
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                outputs = model(imgs)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        report = classification_report(all_labels, all_preds, target_names=['good','defect'], output_dict=True, zero_division=0)
        recall_defect = report['defect']['recall']
        print(f"\nEpoch {epoch}: Val Recall(defect) = {recall_defect:.3f}")
        print(classification_report(all_labels, all_preds, target_names=['good','defect'], zero_division=0))
        if recall_defect > best_recall:
            best_recall = recall_defect
            torch.save(model.state_dict(), 'best_model.pth')
            print("Saved new best model.")
            
        scheduler.step()  # Update learning rate

if __name__ == "__main__":
    train()
