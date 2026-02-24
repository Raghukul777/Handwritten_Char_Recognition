"""
Script to create a synthetic handwritten-style test image
"""
import cv2
import numpy as np

def create_test_image(output_path='fake_digits.png'):
    # Create white canvas
    canvas = np.ones((100, 300), dtype=np.uint8) * 255
    
    # Draw some "handwritten" digits (crude drawing)
    # Let's draw 3, 5, 8
    # 3
    cv2.putText(canvas, "3", (20, 70), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2, (0, 0, 0), 3)
    # 5
    cv2.putText(canvas, "5", (120, 70), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2, (0, 0, 0), 3)
    # 8
    cv2.putText(canvas, "8", (220, 70), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2, (0, 0, 0), 3)
    
    # Add some noise/blur to make it more "handwritten"
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    
    cv2.imwrite(output_path, canvas)
    print(f"Test image saved to {output_path}")

if __name__ == "__main__":
    create_test_image()
