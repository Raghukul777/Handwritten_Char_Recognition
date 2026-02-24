"""
Streamlit Frontend for Handwritten Digit Recognition (Updated with Visualization)

Provides user interface for:
- Image upload
- Digit recognition
- Segmented character visualization
"""

import streamlit as st
import requests
import sys
import os
from PIL import Image
import io
import torch
import numpy as np
import base64

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.predict import predict_word, save_character_sample


# Page configuration
st.set_page_config(
    page_title="Handwritten Text Recognition",
    page_icon="✍️",
    layout="centered"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .result-box {
        background-color: #f0f8ff;
        border: 2px solid #1f77b4;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin-top: 2rem;
    }
    .result-text {
        font-size: 4rem;
        font-weight: bold;
        color: #1f77b4;
        letter-spacing: 0.8rem;
    }
    .segment-label {
        text-align: center;
        font-size: 0.8rem;
        color: #888;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">✍️ Handwritten Text Recognition</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload an image with handwritten digits to recognize them</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This system recognizes handwritten digits using:
    - **Contour Segmentation**: Robustly splits digits even with grid lines
    - **CNN Classifier**: Deep learning model trained on EMNIST
    - **Advanced Denoising**: Filter out paper background and grid lines
    """)
    
    st.header("⚙️ Settings")
    use_api = st.checkbox("Use API Backend", value=False)
    api_url = st.text_input("API URL", value="http://localhost:8000/predict")
    st.divider()
    st.caption("v1.2 - Improved Segmentation")

# Main content
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["png", "jpg", "jpeg", "bmp"],
)

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Predict button
    if st.button("🔍 Recognize Digits", type="primary", use_container_width=True):
        with st.spinner("Processing image and recognizing digits..."):
            try:
                result = None
                segments = []
                
                if use_api:
                    # Use API backend
                    uploaded_file.seek(0)
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    response = requests.post(api_url, files=files)
                    
                    if response.status_code == 200:
                        data = response.json()
                        result = data["text"]
                        # Decode base64 segments
                        for s_b64 in data.get("segments", []):
                            s_bytes = base64.b64decode(s_b64)
                            segments.append(Image.open(io.BytesIO(s_bytes)))
                    else:
                        st.error(f"API Error: {response.text}")
                else:
                    # Use direct inference
                    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                    result, segments = predict_word(image, device=device, return_segments=True)
                
                if result is not None:
                    # Display result
                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    st.markdown(f'<div class="result-text">{result}</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    if result == "":
                        st.warning("No digits found. Try adjusting the contrast or use a clearer image.")
                    else:
                        st.success(f"✅ Recognized {len(result)} digit(s)")
                        
                        # Show segments
                        st.divider()
                        st.subheader("🖼️ Segmented Characters")
                        st.write("This is what the model 'saw' for each digit:")
                        cols = st.columns(min(len(segments), 10))
                        for i, (seg, col) in enumerate(zip(segments, cols)):
                            with col:
                                st.image(seg, use_container_width=True)
                                st.markdown(f'<p class="segment-label">#{i+1}: <b>{result[i]}</b></p>', unsafe_allow_html=True)
                        
                        # Correction UI
                        st.divider()
                        st.subheader("🛠️ Correct Prediction")
                        st.write("If the recognition is wrong, enter the correct digits below to help the model learn:")
                        
                        with st.form("correction_form"):
                            correction = st.text_input("Correct Digits", value=result, help="Enter the digits in the correct order")
                            submit_corr = st.form_submit_button("Submit Correction & Save Samples")
                            
                            if submit_corr:
                                if len(correction) != len(segments):
                                    st.error(f"Correction length ({len(correction)}) must match number of segments ({len(segments)})")
                                else:
                                    # Save each segment with the correct label
                                    for i, (seg, char) in enumerate(zip(segments, correction)):
                                        if char.isdigit():
                                            # Using the raw numpy array from segments
                                            # We need to ensure segments are numpy arrays
                                            seg_np = np.array(seg) if not isinstance(seg, np.ndarray) else seg
                                            save_character_sample(seg_np, int(char), base_dir='data/user_digits')
                                    st.success("✅ Correction saved! Now you can run 'python main.py --adapt' to improve the model.")
            
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                import traceback
                st.expander("Show details").code(traceback.format_exc())

else:
    st.info("👆 Upload an image to get started! Grid paper is now supported.")
