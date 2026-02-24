"""
Model loading utility for FastAPI

Loads the trained model once and keeps it in memory for fast inference
"""

import torch
from model.cnn_classifier import DigitCNN
import os


class ModelLoader:
    """Singleton model loader"""
    
    _instance = None
    _model = None
    _device = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance
    
    def load_model(self, model_path='outputs/models/digit_cnn_adapted.pth'):
        """Load model if not already loaded. Prioritizes adapted model."""
        if self._model is None:
            if not os.path.exists(model_path):
                base_path = 'outputs/models/digit_cnn.pth'
                if not os.path.exists(base_path):
                    raise FileNotFoundError(f"Neither adapted nor base model found at {model_path} or {base_path}")
                model_path = base_path
                print(f"Loading base model: {model_path}")
            else:
                print(f"Loading ADAPTED model: {model_path}")
            
            # Determine device
            self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            # Create model
            self._model = DigitCNN(num_classes=10)
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self._device)
            self._model.load_state_dict(checkpoint['model_state_dict'])
            
            # Set to eval mode
            self._model.eval()
            self._model = self._model.to(self._device)
            
            print(f"Model loaded on {self._device}")
            if 'val_acc' in checkpoint:
                print(f"Model validation accuracy: {checkpoint['val_acc']:.2f}%")
            if checkpoint.get('type') == 'finetuned':
                print("✓ Successfully loaded fine-tuned model adaptation.")
        
        return self._model, self._device


# Global instance
model_loader = ModelLoader()
