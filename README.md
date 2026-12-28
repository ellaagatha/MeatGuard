# 🥩 MeatGuard AI: Automated Meat Freshness Classification & Quality Inspector

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

## 📌 Project Overview
Manual assessment of meat freshness in retail and food processing relies heavily on subjective human inspection and is easily distorted by inconsistent ambient lighting. **MeatGuard AI** provides a non-destructive computer vision solution that classifies raw meat images into three freshness tiers (**`fresh`**, **`half_fresh`**, and **`spoiled`**), paired with **Grad-CAM explainability** and a **retail markdown simulator** to reduce food waste.

---

## 🛠️ Methodology & Pipeline Improvements
1. **Color-Space & Contrast Preprocessing (`RGB -> LAB + CLAHE`):**
   - Converts images to the **LAB** color space to decouple luminance (`L`) from chromatic channels (`A`, `B`).
   - Applies **CLAHE** strictly on the `L` channel to highlight meat fiber texture and surface degradation under uneven lighting.
   - Integrated directly into `ImageDataGenerator` so training and live inference share an identical preprocessing pipeline.
2. **Model Benchmarking:**
   - **Baseline Custom CNN:** 3 convolutional blocks (`32 -> 64 -> 128` filters) trained from scratch on `128x128` images.
   - **Transfer Learning & Fine-Tuning (ResNet50):** Pre-trained ImageNet backbone (`224x224` input) trained in two stages—feature extraction (frozen base) followed by fine-tuning the top 15 layers at `lr=1e-5`.
3. **Explainable AI (Grad-CAM) & Error Analysis:**
   - Visualizes class activation heatmaps (`conv5_block3_out`) to verify that predictions rely on meat tissue characteristics rather than background trays or packaging.

---

## 📊 Model Performance Comparison

| Model Architecture | Input Size | Validation Accuracy | Validation Loss | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Custom CNN (Baseline)** | `128 x 128` | 84.70% | 0.3893 | 0.85 |
| **ResNet50 (Fine-Tuned)** | `224 x 224` | **99.56%** | **0.0367** | **1.00** |

---

## 📂 Repository Structure
```text
meat_freshness_portfolio/
├── app.py                     # Meat-themed Streamlit web app (Live Inspector + Business Simulator)
├── notebook_eksperimen.ipynb  # Clean, reproducible end-to-end Jupyter Notebook
├── data/                      # Dataset directory (place train/ and valid/ folders here)
├── models/                    # Directory for saved model weights (resnet50_meat_freshness.h5)
├── sample_images/             # Sample meat images for quick testing in the web app
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## 🚀 How to Run Locally
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Prepare dataset & train model:**
   Place your `train/` and `valid/` folders inside `data/`, open `notebook_eksperimen.ipynb`, and run all cells to generate `models/resnet50_meat_freshness.h5`.
3. **Launch the Streamlit Web App:**
   ```bash
   streamlit run app.py
   ```
