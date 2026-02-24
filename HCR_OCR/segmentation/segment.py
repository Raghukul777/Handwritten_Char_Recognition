"""
Character Segmentation Module (Updated with Contour Detection)

Segments handwritten word images into individual characters using:
1. Grayscale conversion
2. Noise removal (Gaussian Blur & Morphological operations)
3. Adaptive Thresholding
4. Contour Detection (cv2.findContours)
5. Filtering & Sorting contours (Left to Right)
6. Character box extraction and resizing to 28x28
"""

import cv2
import numpy as np
from PIL import Image


def preprocess_image(image):
    """
    Preprocess image for segmentation
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 1. Denoise with Gaussian Blur
    # This helps smooth out grid lines/noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    return blurred


def binarize_image(gray_image):
    """
    Apply adaptive thresholding for robust segmentation.
    Returns white character on black background.
    """
    # Use Otsu's or Adaptive Thresholding
    # First, detect if background is likely dark or light
    # Sample edges for background estimate
    h, w = gray_image.shape
    bg_sample = np.concatenate([
        gray_image[0:2, :].flatten(),
        gray_image[-2:, :].flatten(),
        gray_image[:, 0:2].flatten(),
        gray_image[:, -2:].flatten()
    ])
    bg_mean = np.mean(bg_sample)
    
    if bg_mean > 127:
        # Light background -> use THRESH_BINARY_INV to get white digits
        binary = cv2.adaptiveThreshold(
            gray_image, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
    else:
        # Dark background (already inverted or EMNIST style)
        # Just use simple thresholding or adaptive but without inversion
        _, binary = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return binary


def segment_characters(image_path, min_area=100, padding=4):
    """
    Main function to segment characters using Contour Detection
    """
    # Load image
    if isinstance(image_path, str):
        image = Image.open(image_path)
    elif isinstance(image_path, Image.Image):
        image = image_path
    else:
        # Assume numpy
        image = image_path
    
    # Needs to be numpy for CV2
    img_np = np.array(image)
    
    # 1. Preprocess (Gray + Blur)
    gray = preprocess_image(img_np)
    
    # 2. Binarize for contour detection
    binary = binarize_image(gray)
    
    # 3. Find Contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 4. Filter and extract bounding boxes (initial pass)
    candidate_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect_ratio = w / float(h)
        if area > min_area and 0.15 < aspect_ratio < 3.0 and h > 8:
            candidate_boxes.append([x, y, w, h])
    
    if not candidate_boxes:
        return []
    
    # 4b. Height-based filtering: reject contours much smaller than the median
    # This filters out watermark text, noise, and small artifacts
    heights = [b[3] for b in candidate_boxes]
    median_height = sorted(heights)[len(heights) // 2]
    
    boxes = []
    for box in candidate_boxes:
        x, y, w, h = box
        # Keep only contours whose height is at least 30% of median height
        if h >= median_height * 0.3:
            boxes.append(box)
    
    if not boxes:
        return []

    # 5. Sort boxes (Multi-row support)
    boxes.sort(key=lambda b: b[1])
    rows = []
    if boxes:
        current_row = [boxes[0]]
        for i in range(1, len(boxes)):
            if boxes[i][1] > (current_row[-1][1] + current_row[-1][3] * 0.7):
                rows.append(sorted(current_row, key=lambda b: b[0]))
                current_row = [boxes[i]]
            else:
                current_row.append(boxes[i])
        rows.append(sorted(current_row, key=lambda b: b[0]))
    
    char_boxes = [box for row in rows for box in row]
    
    # 6. Extract and Resize with IMPROVED PREPROCESSING
    resized_chars = []
    for x, y, w, h in char_boxes:
        # Extract from the original image for local binarization if possible,
        # but binary works well if we re-process it tightly.
        # Let's use the binary for extraction but re-center and clean it.
        
        # Add a bit of context for the tight crop
        sub_pad = 2
        y1 = max(0, y - sub_pad)
        y2 = min(binary.shape[0], y + h + sub_pad)
        x1 = max(0, x - sub_pad)
        x2 = min(binary.shape[1], x + w + sub_pad)
        
        char_img = binary[y1:y2, x1:x2]
        
        if char_img.size > 0:
            resized = resize_character_v2(char_img)
            resized_chars.append(resized)
    
    return resized_chars


def resize_character_v2(char_img, target_size=(28, 28)):
    """
    Improved character preprocessing pipeline:
    1. Local binarization (already done by extraction from binary, but we refine)
    2. Morphological dilation to restore thin strokes
    3. Tight cropping to foreground pixels
    4. Centering on square canvas with aspect ratio preservation
    5. Resize to 28x28 using INTER_AREA
    """
    # 1. Stroke restoration (Dilation)
    kernel = np.ones((2, 2), np.uint8)
    char_img = cv2.dilate(char_img, kernel, iterations=1)
    
    # 2. Tight cropping
    coords = cv2.findNonZero(char_img)
    if coords is None:
        return np.zeros(target_size, dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(coords)
    char_img = char_img[y:y+h, x:x+w]
    
    # 3. Create square canvas with padding (preserve aspect ratio)
    # EMNIST digits are centered in a 28x28 box, usually around 20x20.
    size = max(w, h)
    # Add small margin before square centering
    margin = int(size * 0.1)
    size_with_margin = size + 2 * margin
    
    square_canvas = np.zeros((size_with_margin, size_with_margin), dtype=np.uint8)
    
    # Center the digit on the square canvas
    y_off = (size_with_margin - h) // 2
    x_off = (size_with_margin - w) // 2
    square_canvas[y_off:y_off+h, x_off:x_off+w] = char_img
    
    # 4. Final Resize with INTER_AREA (preferred for downsampling)
    final_char = cv2.resize(square_canvas, target_size, interpolation=cv2.INTER_AREA)
    
    return final_char


def resize_character(char_img, target_size=(28, 28)):
    """Legacy wrapper for resize_character_v2"""
    return resize_character_v2(char_img, target_size)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        print(f"Segmenting characters (Contour Method) from: {image_path}")
        characters = segment_characters(image_path)
        print(f"Found {len(characters)} characters")
        for i, char in enumerate(characters):
            print(f"Character {i+1}: shape {char.shape}")
    else:
        print("Usage: python segment.py <image_path>")
