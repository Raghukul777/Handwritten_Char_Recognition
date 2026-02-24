"""
FastAPI Backend for Handwritten Digit Recognition (Updated for Visualization)

Provides REST API endpoint:
- POST /predict: Upload image and get recognized text + segmented characters
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import sys
import os
from PIL import Image
import io
import torch
import numpy as np
import base64
import cv2

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.load_model import model_loader
from inference.predict import predict_word


app = FastAPI(
    title="Handwritten Digit Recognition API",
    description="API for recognizing handwritten digits with segment visualization",
    version="1.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    try:
        model_loader.load_model()
        print("API ready!")
    except Exception as e:
        print(f"Error loading model: {e}")


def ndarray_to_base64(img_array):
    """Convert numpy array image to base64 string"""
    _, buffer = cv2.imencode('.png', img_array)
    return base64.b64encode(buffer).decode('utf-8')


@app.get("/")
async def root():
    return {"message": "Handwritten Digit Recognition API v1.1.0"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Load model/device
        _, device = model_loader.load_model()
        
        # Predict with segments
        text, segments = predict_word(image, device=device, return_segments=True)
        
        # Convert segments to base64 for JSON response
        encoded_segments = [ndarray_to_base64(s) for s in segments]
        
        return {
            "text": text,
            "segments": encoded_segments
        }
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
