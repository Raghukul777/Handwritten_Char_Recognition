# Handwritten Digit Recognition System

A complete end-to-end handwritten digit recognition system using character segmentation and CNN classification.

## 🎯 Features

- **Character Segmentation**: Splits handwritten word images into individual characters using vertical projection histogram
- **CNN Classifier**: Deep learning model trained on EMNIST digits dataset
- **FastAPI Backend**: REST API for digit recognition
- **Streamlit Frontend**: User-friendly web interface
- **CLI Interface**: Command-line tools for training and prediction

## 📁 Project Structure

```
HCR_OCR/
├── data/emnist/              # EMNIST dataset CSV files
├── dataset/                  # Data loading module
│   └── emnist_loader.py
├── model/                    # CNN architecture
│   └── cnn_classifier.py
├── training/                 # Training logic
│   └── train.py
├── segmentation/             # Character segmentation
│   └── segment.py
├── inference/                # Prediction pipeline
│   └── predict.py
├── app/                      # FastAPI backend
│   ├── api.py
│   └── load_model.py
├── frontend/                 # Streamlit UI
│   └── ui.py
├── outputs/models/           # Saved models
├── main.py                   # CLI entry point
└── requirements.txt          # Dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd HCR_OCR
pip install -r requirements.txt
```

### 2. Download EMNIST Dataset

Download the EMNIST digits dataset CSV files:
- `emnist-digits-train.csv`
- `emnist-digits-test.csv`

Place them in `data/emnist/` directory.

Dataset available at: https://www.nist.gov/itl/products-and-services/emnist-dataset

### 3. Train the Model

```bash
python main.py --train
```

Optional arguments:
- `--epochs`: Number of training epochs (default: 10)
- `--batch-size`: Batch size (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--model-path`: Path to save model (default: outputs/models/digit_cnn.pth)

### 4. Run Prediction

```bash
python main.py --predict path/to/image.png
```

### 5. Start API Server

```bash
uvicorn app.api:app --reload
```

API will be available at: http://localhost:8000

### 6. Launch Web UI

```bash
streamlit run frontend/ui.py
```

UI will open in your browser automatically.

## 🔧 Usage Examples

### Training with Custom Parameters

```bash
python main.py --train --epochs 20 --batch-size 128 --lr 0.0005
```

### Prediction from CLI

```bash
python main.py --predict sample_image.png
```

### Using the API

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@image.png"
```

Response:
```json
{
  "text": "12345"
}
```

## 🏗️ Architecture

### CNN Model

```
Input (1, 28, 28)
    ↓
Conv2d(1→32) + ReLU + MaxPool
    ↓
Conv2d(32→64) + ReLU + MaxPool
    ↓
Conv2d(64→128) + ReLU + MaxPool
    ↓
Flatten
    ↓
Linear(1152→64) + ReLU + Dropout
    ↓
Linear(64→10)
    ↓
Output (10 classes)
```

### Segmentation Pipeline

1. **Grayscale Conversion**: Convert image to grayscale
2. **Binary Thresholding**: Apply Otsu's thresholding
3. **Vertical Projection**: Calculate column-wise pixel sums
4. **Gap Detection**: Identify character boundaries
5. **Character Extraction**: Extract and resize to 28x28

### Prediction Pipeline

1. **Segment**: Split image into characters
2. **Classify**: Predict each character using CNN
3. **Join**: Combine predictions into final result

## 📊 Model Performance

The model is trained on EMNIST digits dataset with:
- **Training samples**: ~240,000
- **Test samples**: ~40,000
- **Classes**: 10 (digits 0-9)
- **Expected accuracy**: >95%

## 🛠️ Development

### Project Components

- **dataset/emnist_loader.py**: EMNIST dataset loader with preprocessing
- **model/cnn_classifier.py**: CNN architecture definition
- **training/train.py**: Training loop with validation
- **segmentation/segment.py**: Character segmentation algorithm
- **inference/predict.py**: End-to-end prediction pipeline
- **app/api.py**: FastAPI REST API
- **frontend/ui.py**: Streamlit web interface
- **main.py**: CLI entry point

### Testing Individual Modules

```bash
# Test dataset loader
cd dataset
python emnist_loader.py

# Test model
cd model
python cnn_classifier.py

# Test segmentation
cd segmentation
python segment.py path/to/image.png

# Test prediction
cd inference
python predict.py path/to/image.png
```

## 📝 Requirements

- Python 3.8+
- PyTorch 2.0+
- OpenCV
- FastAPI
- Streamlit
- NumPy
- Pandas

See `requirements.txt` for complete list.

## 🎨 Tips for Best Results

- Use clear, well-lit images
- Black text on white background works best
- Ensure digits are well-separated
- Avoid overlapping characters
- Use high-contrast images

## 📄 License

This project is for educational purposes.

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

---

**Built with ❤️ using PyTorch, FastAPI, and Streamlit**
