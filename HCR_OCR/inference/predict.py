"""
Prediction Module (Updated for Visualization)

End-to-end prediction pipeline:
1. Segment characters from input image (using contour method)
2. Classify each character using trained CNN
3. Join predictions to form recognized word
4. Support returning segmented images for UI feedback
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import os
import time
import cv2

from model.cnn_classifier import DigitCNN
from segmentation.segment import segment_characters


def load_mapping(mapping_path='data/emnist/emnist-digits-mapping.txt'):
    """
    Load EMNIST mapping file (index to ASCII)
    """
    mapping = {}
    if os.path.exists(mapping_path):
        with open(mapping_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    idx = int(parts[0])
                    ascii_code = int(parts[1])
                    mapping[idx] = chr(ascii_code)
        print(f"Loaded {len(mapping)} labels from {mapping_path}")
    else:
        # Fallback to direct index mapping if file not found
        print(f"Mapping file not found at {mapping_path}, using default 0-9")
        mapping = {i: str(i) for i in range(10)}
    return mapping


# Global mapping cache
_label_mapping = None


def get_mapped_label(class_idx):
    """
    Convert class index to actual digit using mapping
    """
    global _label_mapping
    if _label_mapping is None:
        _label_mapping = load_mapping()
    return _label_mapping.get(class_idx, str(class_idx))


def load_model(model_path='outputs/models/digit_cnn_adapted.pth', device='cpu'):
    """
    Load trained model from checkpoint. 
    Prioritizes adapted model, falls back to base model.
    """
    if not os.path.exists(model_path):
        base_path = 'outputs/models/digit_cnn.pth'
        if not os.path.exists(base_path):
            raise FileNotFoundError(f"Neither adapted nor base model found at {model_path} or {base_path}")
        model_path = base_path
        print(f"Using base model: {model_path}")
    else:
        print(f"Using ADAPTED model: {model_path}")
    
    model = DigitCNN(num_classes=10)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model = model.to(device)
    
    return model


def save_character_sample(char_img, label, base_dir='data/user_digits'):
    """
    Save character image for future fine-tuning
    """
    try:
        label_dir = os.path.join(base_dir, str(label))
        os.makedirs(label_dir, exist_ok=True)
        
        # Unique filename using timestamp
        timestamp = int(time.time() * 1000)
        filename = f"char_{timestamp}.png"
        filepath = os.path.join(label_dir, filename)
        
        cv2.imwrite(filepath, char_img)
    except Exception as e:
        print(f"Error saving character sample: {e}")


def preprocess_character(char_img):
    """
    Preprocess character image for model input
    """
    # Normalize to [0, 1] - MATCHES DATASET LOADING
    char_img = char_img.astype(np.float32) / 255.0
    
    # Convert to tensor and add batch and channel dimensions
    tensor = torch.from_numpy(char_img).unsqueeze(0).unsqueeze(0)
    
    return tensor


def predict_character(model, char_img, device='cpu', save_sample=True, min_confidence=0.4):
    """
    Predict single character and optionally save it for fine-tuning.
    Returns None if confidence is below threshold.
    """
    tensor = preprocess_character(char_img).to(device)
    with torch.no_grad():
        output = model(tensor)
        probabilities = F.softmax(output, dim=1)
        confidence, pred_idx = probabilities.max(dim=1)
        confidence = confidence.item()
        prediction = pred_idx.item()
    
    # Reject low-confidence predictions (likely noise/watermark)
    if confidence < min_confidence:
        return None
    
    # Use mapping to decode prediction
    label = get_mapped_label(prediction)
    
    # Save sample for fine-tuning (using the raw predicted index is safer for training)
    if save_sample:
        save_character_sample(char_img, prediction)
        
    return label


def predict_word(image_path, model_path='outputs/models/digit_cnn_adapted.pth', device='cpu', return_segments=False):
    """
    Predict entire word from image
    
    Args:
        return_segments: If True, returns (result_text, list_of_segments)
    """
    model = load_model(model_path, device)
    
    # Segment characters using the new contour method
    characters = segment_characters(image_path)
    
    if len(characters) == 0:
        return ("", []) if return_segments else ""
    
    # Predict each character (filter out low-confidence results)
    predictions = []
    kept_segments = []
    for char_img in characters:
        pred_label = predict_character(model, char_img, device)
        if pred_label is not None:
            predictions.append(pred_label)
            kept_segments.append(char_img)
    
    result = ''.join(predictions)
    
    if return_segments:
        return result, kept_segments
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        result = predict_word(image_path, device=device)
        print(f"\nRECOGNIZED TEXT: {result}")
    else:
        print("Usage: python predict.py <image_path>")
