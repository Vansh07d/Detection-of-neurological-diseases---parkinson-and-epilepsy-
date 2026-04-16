# 🧠 Hybrid CNN–Transformer for Parkinson’s Disease Detection

A deep learning framework for detecting Parkinson’s disease from gait signals using a hybrid CNN + Transformer architecture with feature fusion, attention pooling, and domain adaptation.

---

## 🚀 Overview

This project implements a **device-independent deep learning model** designed to detect Parkinson’s disease using gait signals collected from multiple sources.

The model combines:

* Convolutional Neural Networks (CNN) → spatial feature extraction
* Transformer Encoder → temporal sequence modeling
* Feature Fusion → combines raw signal + statistical features
* Attention Pooling → focuses on important gait phases
* Domain Adaptation (GRL) → improves cross-device generalization

---

## 📊 Key Features

* ✅ Multimodal feature fusion (signal + statistical features)
* ✅ Transformer-based temporal modeling
* ✅ Attention pooling for interpretability
* ✅ Domain adaptation for device invariance
* ✅ Cross-dataset testing support
* ✅ Full evaluation pipeline with charts

---

## 📁 Project Structure

```
.
├── train.py                 # Model training script
├── preprocess.py            # Data preprocessing & feature extraction
├── evaluate.py              # Evaluation + metrics + plots
├── cross_test.py            # Testing on new dataset (device invariance)
├── gait_dataset_small.pt    # Processed dataset
├── final_model.pth          # Trained model weights
├── HuGaDB_v2_*.csv          # External dataset for testing
```

---

## ⚙️ Model Architecture

The proposed model consists of:

1. **CNN Encoder**

   * 1D Convolutions (16 → 32 → 64)
   * BatchNorm + ReLU + MaxPooling

2. **Feature Projection**

   * Statistical features (49-dim → 320-dim)

3. **Feature Fusion**

   * Concatenation + Linear layer + Residual connection

4. **Transformer Encoder**

   * 2 layers
   * 4 attention heads
   * d_model = 320

5. **Attention Pooling**

   * Learns importance of time steps

6. **Classification Head**

   * Binary classification (Healthy vs Parkinson)

7. **Domain Adaptation**

   * Gradient Reversal Layer (GRL) for multi-device robustness

---

## 📦 Installation

Install required dependencies:

```bash
pip install torch numpy pandas matplotlib scikit-learn
```

---

## 🧪 Usage

### 1️⃣ Preprocess Data

```bash
python preprocess.py
```

Output:

```
gait_dataset_small.pt
```

---

### 2️⃣ Train Model

```bash
python train.py
```

Output:

```
final_model.pth
```

---

### 3️⃣ Evaluate Model

```bash
python evaluate.py
```

Outputs:

* Accuracy, Precision, F1 Score
* Confusion Matrix
* ROC Curve
* Precision-Recall Curve
* Model Comparison Chart
* Training Dynamics Plot

---

### 4️⃣ Cross-Dataset Testing (Device Invariance)

```bash
python cross_test.py
```

Evaluates model on external dataset (e.g., HuGaDB)

Outputs:

```
Final Probability: <value>
Final Prediction: 0 (Healthy) or 1 (Parkinson)
```

---

## 📊 Results

| Model              | Accuracy (%) | Precision  | F1 Score   |
| ------------------ | ------------ | ---------- | ---------- |
| 1D CNN (Baseline)  | 88.00        | 0.8720     | 0.8650     |
| CNN + LSTM         | 91.50        | 0.9050     | 0.9000     |
| CNN + BiLSTM       | 93.20        | 0.9180     | 0.9120     |
| CNN + Transformer  | 95.40        | 0.9400     | 0.9350     |
| **Proposed Model** | **96.98**    | **0.9847** | **0.9781** |

---

## 📈 Visualizations

The evaluation pipeline generates:

* 📉 Training vs Validation Loss & Accuracy
* 📊 Model Comparison (Accuracy / Precision / F1)
* 🔵 ROC Curve
* 🟣 Precision-Recall Curve
* 📊 Confusion Matrix

---

## 🧠 Device Invariance

The model is trained on **multiple gait datasets (Ga, Ju, Si)** and tested on unseen datasets.

Key techniques used:

* Z-score normalization
* Domain adaptation (GRL)
* Unified preprocessing pipeline

---

## ⚠️ Important Notes

* Model is trained on **gait signals only**
* Cross-dataset testing must use **gait-based data**
* EEG/speech inputs require retraining

---

## 📌 Future Work

* Multi-class severity prediction
* EEG + gait multimodal fusion
* Federated learning
* Real-time deployment

---

## 👨‍💻 Author

**Vansh Agrawal**

---

## ⭐ If you found this useful

Consider giving a ⭐ on GitHub!
