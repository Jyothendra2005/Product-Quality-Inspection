import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from model_utils import QualityDataset, get_model, get_transforms
from tqdm import tqdm
import os

def train_improved():
    """
    Improved training function with early stopping and better monitoring
    """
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

    # Adjust batch size for dataset size
    batch_size = min(4, len(train_ds))  # Slightly larger if we have more data
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=len(val_ds) if len(val_ds) > 0 else 1)

    # Adjust class weights based on distribution
    good_count = train_labels.count(0)
    defect_count = train_labels.count(1)
    total = good_count + defect_count
    
    if good_count > 0 and defect_count > 0:
        weight_good = total / (2 * good_count)
        weight_defect = total / (2 * defect_count)
        class_weights = torch.tensor([weight_good, weight_defect], device=device)
    else:
        class_weights = torch.tensor([1.0, 1.0], device=device)
    
    print(f"Class weights - Good: {class_weights[0]:.3f}, Defect: {class_weights[1]:.3f}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)
    
    # Early stopping parameters
    best_recall = 0.0
    best_f1 = 0.0
    patience = 10
    patience_counter = 0
    
    print(f"\n🚀 Starting training for up to 50 epochs...")
    print("=" * 60)

    for epoch in range(1, 51):  # Increased epochs
        # Training phase
        model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch:2d} Training"):
            imgs = imgs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        avg_loss = running_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Validation phase
        model.eval()
        all_preds = []
        all_labels = []
        val_loss = 0.0
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        avg_val_loss = val_loss / len(val_loader)
        
        # Calculate metrics
        if len(set(all_labels)) > 1:  # Only if we have both classes
            report = classification_report(all_labels, all_preds, target_names=['good','defect'], 
                                         output_dict=True, zero_division=0)
            recall_defect = report['defect']['recall']
            f1_defect = report['defect']['f1-score']
            accuracy = report['accuracy']
        else:
            recall_defect = 0.0
            f1_defect = 0.0
            accuracy = 0.0
        
        # Print epoch results
        print(f"Epoch {epoch:2d} | Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f}")
        print(f"         | Val Accuracy: {accuracy:.3f} | Defect Recall: {recall_defect:.3f} | Defect F1: {f1_defect:.3f}")
        
        # Learning rate scheduling
        scheduler.step(recall_defect)
        
        # Check for improvement
        improved = False
        if recall_defect > best_recall or (recall_defect == best_recall and f1_defect > best_f1):
            best_recall = recall_defect
            best_f1 = f1_defect
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"         | ✅ New best model saved! (Recall: {best_recall:.3f}, F1: {best_f1:.3f})")
            patience_counter = 0
            improved = True
        else:
            patience_counter += 1
        
        # Early stopping check
        if patience_counter >= patience:
            print(f"\n🛑 Early stopping triggered after {patience} epochs without improvement")
            print(f"Best results - Recall: {best_recall:.3f}, F1: {best_f1:.3f}")
            break
        
        # Print detailed classification report every 5 epochs or if improved
        if epoch % 5 == 0 or improved:
            print("\nDetailed Classification Report:")
            print(classification_report(all_labels, all_preds, target_names=['good','defect'], zero_division=0))
            print("-" * 60)
    
    print(f"\n🎯 Training completed!")
    print(f"Final best results - Defect Recall: {best_recall:.3f}, Defect F1: {best_f1:.3f}")
    
    # Load best model for final evaluation
    model.load_state_dict(torch.load('best_model.pth'))
    model.eval()
    
    print("\n📊 Final model evaluation on validation set:")
    with torch.no_grad():
        all_preds = []
        all_labels = []
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    
    print(classification_report(all_labels, all_preds, target_names=['good','defect'], zero_division=0))
    
    if len(set(all_labels)) > 1:
        cm = confusion_matrix(all_labels, all_preds)
        print(f"\nConfusion Matrix:")
        print(f"                Predicted")
        print(f"                Good  Defect")
        print(f"Actual   Good    {cm[0,0]:4d}    {cm[0,1]:4d}")
        print(f"        Defect   {cm[1,0]:4d}    {cm[1,1]:4d}")

if __name__ == "__main__":
    train_improved()
