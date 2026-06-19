# 🧠 Brain Tumor Detector

A deep learning web app that detects brain tumors from MRI scans using **VGG16 Transfer Learning** and **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.27-red)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| Deep Learning | TensorFlow / Keras |
| Base Model | VGG16 (ImageNet weights) |
| Image Processing | OpenCV, PIL |
| Data | NumPy, Pandas |
| Web UI | Streamlit |

---

## Project Structure

```
brain-tumor-detector/
├── app.py                        # Streamlit web app
├── requirements.txt              # Python dependencies
├── .gitignore
├── README.md
├── model/
│   ├── train.py                  # Model training script
│   ├── brain_tumor_model.h5      # Saved model (after training)
│   └── training_history.png      # Loss/accuracy curves
├── utils/
│   └── preprocess.py             # Image preprocessing helpers
└── dataset/                      # NOT pushed to GitHub
    ├── yes/                      # MRI images WITH tumor (~155)
    └── no/                       # MRI images WITHOUT tumor (~98)
```

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/brain-tumor-detector.git
cd brain-tumor-detector
```

### 2. Create virtual environment
```bash
python -m venv venv

# Activate:
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Dataset

Download the MRI dataset from Kaggle:

**[Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)**

After downloading:
```
dataset/
├── yes/   ← paste tumor images here
└── no/    ← paste non-tumor images here
```

---

## Training the Model

```bash
python model/train.py
```

Training uses a **two-phase approach**:
1. **Phase 1** — Train only the classification head (VGG16 frozen)
2. **Phase 2** — Fine-tune the top VGG16 conv blocks

Expected results: ~95–97% test accuracy.  
Training time: ~10–20 min on CPU, ~3–5 min on GPU.

---

## Running the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

Upload any brain MRI scan and the model will return:
- **Prediction** (Tumor / No Tumor)
- **Confidence score**
- **Probability breakdown**

---

## Model Architecture

```
Input (224×224×3)
    ↓
Data Augmentation (flip, rotate, zoom)
    ↓
VGG16 (ImageNet pretrained, top removed)
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, ReLU) → Dropout(0.5)
    ↓
Dense(64, ReLU)  → Dropout(0.3)
    ↓
Dense(1, Sigmoid)   ← binary output
```

---

## Deploy on Streamlit Cloud (Free)

1. Push your code to GitHub (dataset & model excluded via `.gitignore`)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file: `app.py`
5. Click Deploy

> **Note:** For cloud deployment, host your `.h5` model on [Hugging Face Hub](https://huggingface.co) and load it via URL.

---

## Disclaimer

> ⚠️ This project is for **educational purposes only** and must not be used as a substitute for professional medical diagnosis.

---

## License

MIT License