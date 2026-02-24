# 🚀 Quick Start Guide

## Complete Handwritten Digit Recognition System

Your system is **ready to use**! Follow these steps to get started.

---

## ⚡ 3-Step Setup

### Step 1: Install Dependencies

```bash
cd /Users/kaavyahk05/Desktop/Digits_HCR/HCR_OCR
pip install -r requirements.txt
```

### Step 2: Download EMNIST Dataset

Download these two files:
- `emnist-digits-train.csv`
- `emnist-digits-test.csv`

Place them in: `data/emnist/`

**Download from:** https://www.nist.gov/itl/products-and-services/emnist-dataset

### Step 3: Train the Model

```bash
python main.py --train
```

This will:
- Train CNN on EMNIST digits
- Show progress with accuracy per epoch
- Save best model to `outputs/models/digit_cnn.pth`
- Take ~10-30 minutes (depending on hardware)

---

## 🎯 Usage

### CLI Prediction

```bash
python main.py --predict path/to/image.png
```

### Start API Server

```bash
uvicorn app.api:app --reload
```

Then test:
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@image.png"
```

### Launch Web UI

```bash
streamlit run frontend/ui.py
```

Upload image → Click "Recognize Digits" → See results!

---

## 📁 What You Got

✅ **Complete project structure** with 9 modules  
✅ **CNN model** (167K parameters)  
✅ **Character segmentation** (vertical projection)  
✅ **Training pipeline** (with validation & checkpointing)  
✅ **FastAPI backend** (REST API)  
✅ **Streamlit frontend** (web UI)  
✅ **CLI tools** (train & predict)  
✅ **Documentation** (README + walkthrough)  

---

## 🔍 Verify Setup

Run verification script:

```bash
python verify_setup.py
```

This checks:
- Directory structure
- Required files
- Module imports
- Model creation
- Dataset files

---

## 💡 Tips

- Use **clear images** with black text on white background
- Ensure **digits are well-separated**
- **High contrast** images work best
- Expected accuracy: **>95%** on test set

---

## 📚 Documentation

- **[README.md](file:///Users/kaavyahk05/Desktop/Digits_HCR/HCR_OCR/README.md)**: Full documentation
- **[walkthrough.md](file:///Users/kaavyahk05/.gemini/antigravity/brain/862d2680-c738-4dbc-9077-1a5d4c710320/walkthrough.md)**: Implementation details

---

## ✨ You're All Set!

The system is **complete and ready to use**. Just install dependencies and download the dataset to get started!
