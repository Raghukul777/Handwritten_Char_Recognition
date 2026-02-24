"""
EMNIST Digits Dataset Loader

Loads EMNIST digits from CSV format and applies necessary preprocessing:
- Reshape to 28x28
- Transpose (correct EMNIST orientation)
- Normalize to [0, 1]
- Data augmentation for training (rotation, affine, noise)
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os


# Data augmentation for training - helps generalize to real handwriting
train_augmentation = transforms.Compose([
    transforms.RandomRotation(15, fill=0),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.1, 0.1),
        scale=(0.85, 1.15),
        fill=0
    ),
    transforms.RandomPerspective(distortion_scale=0.15, p=0.3, fill=0),
])


class EMNISTDigitsDataset(Dataset):
    """PyTorch Dataset for EMNIST Digits from CSV"""
    
    def __init__(self, csv_path, transform=None):
        """
        Args:
            csv_path (str): Path to the CSV file
            transform (callable, optional): Optional transform to be applied on a sample
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
        print(f"Loading EMNIST data from {csv_path}...")
        self.data = pd.read_csv(csv_path, header=None)
        print(f"Loaded {len(self.data)} samples")
        
        # First column is label, remaining 784 columns are pixels
        self.labels = self.data.iloc[:, 0].values
        self.images = self.data.iloc[:, 1:].values
        
        self.transform = transform
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # Get label
        label = int(self.labels[idx])
        
        # Get image pixels (784 values)
        pixels = self.images[idx].astype(np.float32)
        
        # Reshape to 28x28
        image = pixels.reshape(28, 28)
        
        # Transpose to correct EMNIST orientation
        # EMNIST stores images transposed from NIST; transpose restores correct orientation
        # Note: NO horizontal flip needed for EMNIST Digits (only some letter splits need it)
        image = image.T
        
        # Normalize to [0, 1]
        image = image / 255.0
        
        # Convert to tensor (1, 28, 28)
        image = torch.from_numpy(image).unsqueeze(0).float()
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_dataloaders(train_csv, test_csv, batch_size=64, num_workers=2):
    """
    Create train and test dataloaders
    
    Args:
        train_csv (str): Path to training CSV
        test_csv (str): Path to test CSV
        batch_size (int): Batch size for dataloaders
        num_workers (int): Number of workers for data loading
    
    Returns:
        tuple: (train_loader, test_loader)
    """
    # Data augmentation for training only
    train_dataset = EMNISTDigitsDataset(train_csv, transform=train_augmentation)
    test_dataset = EMNISTDigitsDataset(test_csv, transform=None)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


if __name__ == "__main__":
    # Test the dataset loader
    train_csv = "../data/emnist/emnist-digits-train.csv"
    test_csv = "../data/emnist/emnist-digits-test.csv"
    
    if os.path.exists(train_csv):
        dataset = EMNISTDigitsDataset(train_csv)
        print(f"Dataset size: {len(dataset)}")
        
        # Get a sample
        image, label = dataset[0]
        print(f"Image shape: {image.shape}")
        print(f"Label: {label}")
        print(f"Image min: {image.min()}, max: {image.max()}")
    else:
        print(f"Please download EMNIST digits CSV files to data/emnist/")
