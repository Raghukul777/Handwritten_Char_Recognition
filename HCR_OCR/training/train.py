"""
Training module for CNN digit classifier

Trains the model on EMNIST digits dataset with:
- CrossEntropyLoss
- Adam optimizer
- Validation accuracy tracking
- Model checkpointing (saves best model)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{running_loss/len(pbar):.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, test_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Validation")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{running_loss/len(pbar):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    val_loss = running_loss / len(test_loader)
    val_acc = 100. * correct / total
    
    return val_loss, val_acc


def train_model(model, train_loader, test_loader, num_epochs=10, 
                learning_rate=0.001, device='cpu', save_path='outputs/models/digit_cnn.pth'):
    """
    Train the CNN model
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        test_loader: Test data loader
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        device: Device to train on
        save_path: Path to save best model
    
    Returns:
        model: Trained model
    """
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    
    best_acc = 0.0
    
    print(f"\nTraining on {device}")
    print(f"Total epochs: {num_epochs}")
    print(f"Learning rate: {learning_rate}")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, test_loader, criterion, device)
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        
        # Learning rate scheduling
        scheduler.step(val_acc)
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, save_path)
            print(f"  ✓ Best model saved! (Val Acc: {val_acc:.2f}%)")
    
    print("\n" + "=" * 60)
    print(f"Training completed!")
    print(f"Best validation accuracy: {best_acc:.2f}%")
    print(f"Model saved to: {save_path}")
    print("=" * 60)
    
    return model


def finetune_model(model, train_loader, val_loader=None, num_epochs=5, 
                   learning_rate=0.0001, device='cpu', 
                   save_path='outputs/models/digit_cnn_adapted.pth'):
    """
    Fine-tune the model on custom data
    
    Args:
        model: Pre-trained PyTorch model
        train_loader: Custom data loader
        val_loader: Optional validation loader
        num_epochs: Number of fine-tuning epochs (usually small)
        learning_rate: Very low learning rate for fine-tuning
        device: Device to train on
        save_path: Path to save adapted model
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print(f"\nFine-tuning model on {device}")
    print(f"Total samples: {len(train_loader.dataset)}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {num_epochs}")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        if val_loader:
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save every epoch during fine-tuning as it's quick
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'type': 'finetuned'
        }, save_path)
        print(f"  ✓ Adapted model updated: {save_path}")
        
    print("\nFine-tuning completed!")
    return model


if __name__ == "__main__":
    from model.cnn_classifier import create_model
    from dataset.emnist_loader import get_dataloaders
    
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    train_csv = "data/emnist/emnist-digits-train.csv"
    test_csv = "data/emnist/emnist-digits-test.csv"
    
    train_loader, test_loader = get_dataloaders(train_csv, test_csv, batch_size=64)
    
    # Create model
    model = create_model(num_classes=10, device=device)
    
    # Train
    train_model(model, train_loader, test_loader, num_epochs=10, device=device)
