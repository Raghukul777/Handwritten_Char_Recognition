"""
Custom Dataset Loader for Fine-tuning

Loads handwritten digit images from label-named directories.
Used to adapt the model to specific handwriting styles.
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class CustomDigitsDataset(Dataset):
    """
    Dataset for custom handwritten digits collected during inference.
    Expects directory structure: data/user_digits/{label}/{image}.png
    """
    def __init__(self, root_dir='data/user_digits', transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.labels = []
        
        if not os.path.exists(root_dir):
            return
            
        # Traverse directories (0-9)
        for label_dir in sorted(os.listdir(root_dir)):
            dir_path = os.path.join(root_dir, label_dir)
            if os.path.isdir(dir_path) and label_dir.isdigit():
                label = int(label_dir)
                for img_name in os.listdir(dir_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.samples.append(os.path.join(dir_path, img_name))
                        self.labels.append(label)
        
        print(f"Custom Dataset: Found {len(self.samples)} samples across {len(set(self.labels))} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        # Load as grayscale
        image = Image.open(img_path).convert('L')
        
        # Preprocessing: 
        # 1. Convert to numpy array
        # 2. Normalize to [0, 1] - MATCHES EMNIST LOADER
        image_np = np.array(image).astype(np.float32) / 255.0
        
        # 3. Add channel dimension
        image_tensor = torch.from_numpy(image_np).unsqueeze(0)
        
        if self.transform:
            image_tensor = self.transform(image_tensor)
            
        return image_tensor, label
