"""
CNN Classifier for Digit Recognition

Architecture:
- Conv(1→32) + ReLU + MaxPool
- Conv(32→64) + ReLU + MaxPool
- Conv(64→128) + ReLU + MaxPool
- Flatten
- FC(128→64)
- FC(64→10)
- Softmax (via CrossEntropyLoss)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitCNN(nn.Module):
    """CNN Classifier for handwritten digits (0-9)"""
    
    def __init__(self, num_classes=10):
        super(DigitCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Max pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Calculate the size after convolutions and pooling
        # Input: 28x28
        # After conv1 + pool: 14x14
        # After conv2 + pool: 7x7
        # After conv3 + pool: 3x3
        # So: 128 * 3 * 3 = 1152
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 3 * 3, 64)
        self.fc2 = nn.Linear(64, num_classes)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        # Conv block 1
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Conv block 2
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Conv block 3
        x = self.conv3(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        
        return x


def create_model(num_classes=10, device='cpu'):
    """
    Create and initialize the CNN model
    
    Args:
        num_classes (int): Number of output classes
        device (str): Device to place model on
    
    Returns:
        nn.Module: Initialized model
    """
    model = DigitCNN(num_classes=num_classes)
    model = model.to(device)
    return model


if __name__ == "__main__":
    # Test the model
    model = create_model()
    print(model)
    
    # Test forward pass
    dummy_input = torch.randn(4, 1, 28, 28)
    output = model(dummy_input)
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output classes: {output.argmax(dim=1)}")
