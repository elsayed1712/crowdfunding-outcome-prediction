# 🎯 Crowdfunding Outcome Prediction

> ANN 2026 Multimodal Challenge — Predicting the funding band of crowdfunding projects using structured, text, and datetime features.

---

## 📌 Problem Statement

Given a set of crowdfunding project features (goal amount, creator history, campaign text, dates), predict which **target band** (0–4) the project will fall into based on its funding outcome.

---

## 🛠️ Tech Stack

- **Language:** Python 3.12
- **Models:** XGBoost, LightGBM (Ensemble)
- **Libraries:** scikit-learn, pandas, numpy, scipy, TF-IDF
- **Platform:** Kaggle Notebooks

---

## ⚙️ Approach

### 1. Data Preprocessing
- Removed leakage columns (`pledged`, `pledged_usd`, `funding_ratio`)
- Extracted datetime features: `campaign_days`, `launch_month`, `launch_dayofweek`, `launch_hour`

### 2. Feature Engineering
- **Text Features:** TF-IDF on title, blurb, and combined text
- **Structured Features:** goal log/sqrt transforms, creator success ratio, experience flags
- **Quality Features:** `text_quality_latent`, `image_quality_latent`, `creator_quality_latent`

### 3. Modeling
- Trained **XGBoost** and **LightGBM** classifiers separately
- Combined predictions using a **weighted ensemble**
- Used `compute_sample_weight` to handle class imbalance

---

## 📊 Results

| Metric | Score |
|---|---|
| Accuracy | **49.04%** |
| F1 Macro | **44.40%** |
| F1 Weighted | **49%** |

---

## 📁 Files

| File | Description |
|---|---|
| `mohamed-said-931230250.ipynb` | Full pipeline: preprocessing, training, and submission |

---

## 👤 Author

**Mohamed Sayed** — Data Science Student @ Helwan National University  
[GitHub](https://github.com/elsayed1712)
