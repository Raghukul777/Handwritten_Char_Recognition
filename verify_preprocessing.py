"""
Script to verify the improved character preprocessing
Visualizes the output of segment_characters to ensure it matches EMNIST style
"""
import cv2
import numpy as np
import os
import sys
from PIL import Image

# Add project root to sys.path
sys.path.append(os.path.join(os.getcwd(), 'HCR_OCR'))

from HCR_OCR.segmentation.segment import segment_characters

def verify_preprocessing(image_path, output_dir='debug_preprocessing'):
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Processing image: {image_path}")
    chars = segment_characters(image_path)
    print(f"Found {len(chars)} characters")
    
    for i, char in enumerate(chars):
        # char is already 28x28 numpy array (white on black)
        # Multiply by 255 if it was normalized (but segment.py returns uint8 0-255)
        out_path = os.path.join(output_dir, f"char_{i}.png")
        cv2.imwrite(out_path, char)
        print(f"  Saved {out_path}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        verify_preprocessing(sys.argv[1])
    else:
        print("Usage: python verify_preprocessing.py <image_path>")
