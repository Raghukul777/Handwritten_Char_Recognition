"""
Script to visualize EMNIST samples to verify preprocessing
"""
import pandas as pd
import numpy as np
import cv2
import os

def visualize_emnist(csv_path, output_dir='samples'):
    if not os.path.exists(csv_path):
        print(f"Dataset not found at {csv_path}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading {csv_path}...")
    data = pd.read_csv(csv_path, header=None, nrows=10)
    
    for i in range(10):
        label = data.iloc[i, 0]
        pixels = data.iloc[i, 1:].values.astype(np.uint8)
        
        # Original
        img_orig = pixels.reshape(28, 28)
        
        # My loader's transformation
        img_fixed = img_orig.T
        
        # Save both for comparison
        cv2.imwrite(f"{output_dir}/sample_{i}_label_{label}_orig.png", img_orig)
        cv2.imwrite(f"{output_dir}/sample_{i}_label_{label}_fixed.png", img_fixed)
        
    print(f"Samples saved to {output_dir}/")

if __name__ == "__main__":
    visualize_emnist('HCR_OCR/data/emnist/emnist-digits-test.csv')
