<div align="center">

# 🛡️ TruthLens — Arabic Fake News Detector

<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
<img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
<img src="https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"/>
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
<img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>

**A multi-model AI system for detecting fake news in Arabic, combining Classical ML, Deep Learning (Bi-LSTM), and Transformer-based models (AraBERT) into a single interactive Streamlit app.**

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Live Demo](#-live-demo)
- [Model Architecture](#-model-architecture)
- [Results & Accuracy](#-results--accuracy)
- [Dataset & Preprocessing](#-dataset--preprocessing)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Team](#-team)

---

## 🔍 Overview

**TruthLens** is a comprehensive Arabic fake news detection system built as a graduation project for the *Intelligent Systems* course (2026). The system supports multiple classification strategies ranging from classical machine learning to state-of-the-art transformer models, all wrapped in a sleek dark-themed Streamlit interface.

### Key Features

- 🤖 **5 models** working simultaneously — Classical ML, Deep Learning, and Transformers
- 🔀 **Hybrid mode** — runs all models and returns a consensus verdict
- 🌐 **Full Arabic NLP pipeline** — cleaning, normalization, stopword removal, ISRI stemming
- 🎨 **Professional dark-themed UI** — built with custom CSS and Space Mono / Sora fonts
- ⚡ **Single-click analysis** with animated progress feedback

---

## 🎬 Live Demo

> *(Add your Streamlit Cloud / Hugging Face Spaces deployment link here)*

---

## 🧠 Model Architecture

The system uses a **4-tier classification pipeline**, each tier increasing in complexity and accuracy:

### Tier 1 — Classical ML (TF-IDF + Sklearn)

| Model | Strategy |
|---|---|
| **Linear SVM** | LinearSVC with optimized hyperparameters |
| **Naive Bayes** | Multinomial NB on TF-IDF features |
| **Random Forest** | Ensemble of decision trees |

> All classical models use a shared `TfidfVectorizer` preprocessing pipeline and were saved as `.joblib` files via `GridSearchCV`.

---

### Tier 2 — Logistic Regression

A strong linear baseline trained on TF-IDF features, often competitive with more complex models for Arabic text classification.

---

### Tier 3 — Bi-LSTM (Deep Learning)

```
Input Text
    │
    ▼
Tokenizer (Keras, vocab=50k)
    │
    ▼
Embedding Layer (dim=128)
    │
    ▼
Bidirectional LSTM (64 units)
    │
    ▼
Dropout (0.5)
    │
    ▼
Dense (32, ReLU) → Dropout (0.5)
    │
    ▼
Dense (1, Sigmoid) → Credible / Fake
```

**Training config:** 5 epochs max · batch size 512 · EarlyStopping (patience=2) · `adam` optimizer · `binary_crossentropy` loss

---

### Tier 4 — AraBERT (Transformers)

Fine-tuned `aubmindlab/bert-base-arabertv02` for binary sequence classification.

```
Raw Arabic Text
    │
    ▼
AraBERT Tokenizer (max_length=128)
    │
    ▼
bert-base-arabertv02 (pre-trained)
    │
    ▼
Classifier Head (num_labels=2)
    │
    ▼
Credible (1) / Not Credible (0)
```

**Training config:** 3 epochs · lr=3e-5 · batch size 16 · 20,000 samples · HuggingFace `Trainer` API

---

## 📊 Results & Accuracy

| Model | Accuracy | Type |
|---|---|---|
| 🟡 Naive Bayes | 74.15% | Classical ML |
| 🟠 Linear SVM | 81.23% | Classical ML |
| 🟠 Random Forest | 81.89% | Classical ML |
| 🔵 Bi-LSTM | 87.59% | Deep Learning |
| 🟢 **AraBERT** | **91.00%** | Transformers |

> AraBERT achieves the best performance across all models, leveraging pre-trained Arabic language understanding from BERT-base architecture.

---

## 🗃️ Dataset & Preprocessing

### Dataset: AFND (Arabic Fake News Dataset)

- Structured as per-source JSON files inside a `Dataset/` directory
- Source credibility labels are stored in `sources.json` (`credible` / `not credible` / `undecided`)
- Articles are extracted recursively from nested JSON structures
- `undecided` labels are excluded from training

### Arabic NLP Pipeline

```python
def clean_arabic_text(text):
    # 1. Remove URLs, HTML tags, mentions
    # 2. Keep only Arabic Unicode characters [0x0621–0x064A]
    # 3. Normalize letters: إأآا → ا | ى → ي | ة → ه
    # 4. Tokenize → remove stopwords (NLTK Arabic) → ISRI Stemming
```

### Class Balancing

**SMOTE** (Synthetic Minority Oversampling Technique) is applied to address class imbalance before training classical ML models.

### Data Scale

A RAM-safe limit of **150,000 articles** is used during training (sampled randomly with `random_state=42`) to ensure stability on standard hardware.

---

## 📁 Project Structure

```
Arabic-Fake-News-Detection/
│
├── app/
│   └── app_deep.py               # Main Streamlit application (v3.0)
│
├── model/
│   ├── arabert/                  # Fine-tuned AraBERT (PyTorch)
│   │   ├── config.json
│   │   ├── pytorch_model.bin
│   │   └── tokenizer files...
│   ├── bilstm_best_model.keras   # Trained Bi-LSTM model
│   ├── dl_tokenizer.pickle       # Keras tokenizer for Bi-LSTM
│   ├── Linear_SVM_optimized_v1.joblib
│   ├── Naive_Bayes_optimized_v1.joblib
│   ├── Random_Forest_optimized_v1.joblib
│   └── Logistic_Regression_optimized_v1.joblib
│
├── notebooks/
│   ├── Arabic_Fake_News_Detection.ipynb  # Data extraction, EDA & Classical ML
│   ├── deep-learning.ipynb               # Bi-LSTM training (Kaggle GPU)
│   ├── transformers-arabert.ipynb        # AraBERT fine-tuning (Kaggle GPU)
│   └── test.ipynb                        # Unified model testing (10 articles)
│
├── data/
│   ├── Dataset/                  # Raw JSON files (per-source)
│   ├── sources.json              # Source credibility labels
│   └── processed/
│       ├── afnd_cleaned.csv
│       └── afnd_fully_cleaned_for_team.csv
│
└── README.md
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10+
- CUDA-compatible GPU *(recommended for AraBERT and Bi-LSTM)*

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/Arabic-Fake-News-Detection.git
cd Arabic-Fake-News-Detection
```

### 2. Install dependencies

```bash
pip install streamlit scikit-learn imbalanced-learn nltk pandas numpy matplotlib seaborn joblib
pip install tensorflow torch transformers datasets
```

### 3. Download NLTK data

```python
import nltk
nltk.download('stopwords')
```

### 4. Place model files

Ensure the following files exist under `./model/`:

```
model/
├── arabert/                        ← Fine-tuned AraBERT directory
├── bilstm_best_model.keras
├── dl_tokenizer.pickle
├── Linear_SVM_optimized_v1.joblib
├── Naive_Bayes_optimized_v1.joblib
├── Random_Forest_optimized_v1.joblib
└── Logistic_Regression_optimized_v1.joblib
```

### 5. Run the app

```bash
streamlit run app/app_deep.py
```

---

## 🚀 Usage

1. Open the app in your browser (`http://localhost:8501`)
2. Paste or type an Arabic news article in the text area
3. Choose a model from the dropdown — or select **"Hybrid — Run All Models"** for a consensus verdict
4. Click **⚡ Analyze**
5. Results are displayed with the model's accuracy badge and a human-readable Arabic explanation

### Hybrid Mode

When **Hybrid** is selected, all 5 models run simultaneously and the system returns:
- ✅ **Credible** — if the majority of models agree it's real
- 🚨 **Fake** — if the majority of models flag it as fake
- ⚖️ **Split verdict** — if models are evenly divided (manual verification recommended)

---

## 👥 Team

| Name | Role |
|---|---|
| **Mahmoud Mansour** | ML pipeline, Deep Learning, AraBERT, Streamlit app |
| **Israa Hamdy** | Data collection & preprocessing |
| **Lojain Hussien** | Classical ML models & evaluation |
| **Omnia Mahmoud** | NLP pipeline & text cleaning |
| **Mohamed Reda** | Testing, integration & documentation |

---

## 📚 References

- [AraBERT — aubmindlab/bert-base-arabertv02](https://huggingface.co/aubmindlab/bert-base-arabertv02)
- [AFND — Arabic Fake News Dataset](https://github.com/several-team/AFND)
- [NLTK Arabic Stopwords](https://www.nltk.org/)
- [ISRI Stemmer — NLTK](https://www.nltk.org/api/nltk.stem.isri.html)
- [Hugging Face Trainer API](https://huggingface.co/docs/transformers/main_classes/trainer)

---

<div align="center">

*Intelligent Systems Course · Alexandria National University · 2026*

</div>
