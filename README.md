# ❤️ Heart Disease Prediction & Analysis

> A complete end-to-end Data Science project — from exploratory analysis to a deployed Flask web application.

---

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Quick Start](#quick-start)
5. [Jupyter Notebook (EDA & Modeling)](#jupyter-notebook)
6. [Flask Web Application](#flask-web-application)
7. [API Reference](#api-reference)
8. [Model Performance](#model-performance)
9. [Feature Descriptions](#feature-descriptions)
10. [Tech Stack](#tech-stack)
11. [Disclaimer](#disclaimer)

---

## Project Overview

Heart disease is the **#1 cause of death globally**, responsible for ~17.9 million deaths per year (WHO). Early and accurate prediction can save lives through timely intervention.

This project:
- Performs thorough **Exploratory Data Analysis (EDA)** on the UCI Cleveland Heart Disease dataset
- Handles real-world **missing values** and **outliers**
- Engineers new clinical features
- Trains and compares **8 machine learning classifiers**
- Serves predictions through a **Flask web application** with a clean UI

---

## Dataset

**Source:** UCI Machine Learning Repository — Cleveland Heart Disease Dataset  
**File:** `heart.csv`  
**Rows:** 303 patient records  
**Target:** `1` = Heart Disease Present, `0` = No Heart Disease

The original dataset encodes missing values as `?` in columns `ca` and `thal`. These are imputed automatically during training.

---

## Project Structure

```
heart_disease_project/
│
├── heart.csv                      # Dataset (303 patient records)
├── heart_disease_analysis.ipynb   # Full EDA + ML analysis notebook
├── train_model.py                 # Trains & saves the best ML model
├── app.py                         # Flask web application
├── requirements.txt               # Python dependencies
├── README.md                      # This file
│
├── model/                         # Auto-generated after training
│   ├── model.pkl                  # Trained classifier
│   ├── scaler.pkl                 # Fitted StandardScaler
│   ├── features.pkl               # Ordered feature list
│   └── model_name.pkl             # Name of the best model
│
└── templates/
    ├── index.html                 # Prediction form
    └── result.html                # Results page
```

---

## Quick Start

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd heart_disease_project
```

### 2. Create & activate a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train_model.py
```

This will:
- Load `heart.csv`
- Engineer features
- Train Gradient Boosting, Random Forest, and Logistic Regression
- Save the best model (by AUC) to `model/`

### 5. Run the Flask app

```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## Jupyter Notebook

Open the full analysis notebook:

```bash
jupyter notebook heart_disease_analysis.ipynb
```

The notebook covers:

| Section | Description |
|---------|-------------|
| 1 | Project Overview & Problem Statement |
| 2 | Dataset Description |
| 3 | Importing Libraries |
| 4 | Data Loading & Initial Inspection |
| 5 | Null Value Analysis & Data Cleaning |
| 6 | Exploratory Data Analysis (EDA) |
| 7 | Feature Engineering & Preprocessing |
| 8 | Machine Learning Models (8 classifiers) |
| 9 | Model Comparison & Evaluation |
| 10 | Feature Importance |
| 11 | Conclusions & Key Insights |

---

## Flask Web Application

The web app provides:
- An **interactive form** for clinical input
- A **visual gauge** showing disease probability
- **Risk classification** (Low / Moderate / High)
- A full **input summary** table
- A **REST API** endpoint for programmatic access

### Screenshots (Description)

**Home Page (`/`)** — A dark-themed form with sections for Demographics, Vitals, and ECG values.

**Result Page (`/predict`)** — Shows the probability gauge, verdict banner, and full input summary.

---

## API Reference

### `POST /api/predict`

Send a JSON body with all 13 clinical features to get a JSON response.

**Request:**
```json
{
  "age": 63,
  "sex": 1,
  "cp": 3,
  "trestbps": 145,
  "chol": 233,
  "fbs": 1,
  "restecg": 0,
  "thalach": 150,
  "exang": 0,
  "oldpeak": 2.3,
  "slope": 0,
  "ca": 0,
  "thal": 1
}
```

**Response:**
```json
{
  "prediction": 1,
  "label": "Disease",
  "probability": 0.8714,
  "model": "Random Forest"
}
```

---

## Model Performance

Models are evaluated using 5-fold stratified cross-validation plus held-out test set (80/20 split).

| Model | CV Accuracy | Test Accuracy | AUC |
|-------|-------------|---------------|-----|
| Random Forest | ~0.79 | ~0.85 | ~0.89 |
| Gradient Boosting | ~0.75 | ~0.77 | ~0.88 |
| Logistic Regression | ~0.84 | ~0.80 | ~0.88 |
| Decision Tree | — | — | — |
| SVM (RBF) | — | — | — |
| K-Nearest Neighbors | — | — | — |
| AdaBoost | — | — | — |
| Naive Bayes | — | — | — |

> Full comparison available in `heart_disease_analysis.ipynb` Section 9.

---

## Feature Descriptions

| Feature | Description | Type |
|---------|-------------|------|
| `age` | Age in years | Numeric |
| `sex` | 1 = Male, 0 = Female | Binary |
| `cp` | Chest pain type (0–3) | Categorical |
| `trestbps` | Resting blood pressure (mm Hg) | Numeric |
| `chol` | Serum cholesterol (mg/dl) | Numeric |
| `fbs` | Fasting blood sugar > 120 mg/dl | Binary |
| `restecg` | Resting ECG results (0–2) | Categorical |
| `thalach` | Max heart rate achieved | Numeric |
| `exang` | Exercise-induced angina | Binary |
| `oldpeak` | ST depression induced by exercise | Numeric |
| `slope` | Slope of peak exercise ST segment (0–2) | Categorical |
| `ca` | Number of major vessels coloured (0–3) | Numeric |
| `thal` | Thalassemia (1=Normal, 2=Fixed, 3=Reversible) | Categorical |
| `target` | Heart disease present (1 = Yes, 0 = No) | Binary |

### Engineered Features (added at runtime)

| Feature | Description |
|---------|-------------|
| `age_group` | Binned age: 0=(<40), 1=(40–50), 2=(50–60), 3=(60+) |
| `high_chol` | 1 if cholesterol > 240 mg/dl |
| `high_bp` | 1 if resting BP > 140 mm Hg |
| `low_hr` | 1 if max HR < 85% of age-predicted maximum |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.9+ |
| Data Analysis | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Web Framework | Flask |
| Frontend | Bootstrap 5, Font Awesome |
| Notebook | Jupyter |

---

## Disclaimer

> ⚠️ **This project is for educational and research purposes only.**  
> The predictions made by this tool must **never** replace professional medical diagnosis.  
> Always consult a qualified cardiologist or healthcare provider for medical decisions.
