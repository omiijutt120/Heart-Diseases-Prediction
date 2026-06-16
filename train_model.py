"""
train_model.py — Train and save the best model for heart disease prediction.
Run this script once before starting the Flask app.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report

# ── Load Dataset ──────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), 'heart.csv')
MODEL_DIR  = os.path.join(os.path.dirname(__file__), 'model')
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 60)
print("   HEART DISEASE MODEL TRAINING")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")
print(f"   Target balance — Disease: {df['target'].sum()} | No Disease: {(df['target']==0).sum()}")

# ── Feature Engineering ───────────────────────────────────────────────────────
df['age_group'] = pd.cut(df['age'], bins=[0,40,50,60,100], labels=[0,1,2,3]).astype(int)
df['high_chol'] = (df['chol'] > 240).astype(int)
df['high_bp']   = (df['trestbps'] > 140).astype(int)
df['low_hr']    = (df['thalach'] < (220 - df['age']) * 0.85).astype(int)

FEATURES = [
    'age','sex','cp','trestbps','chol','fbs','restecg',
    'thalach','exang','oldpeak','slope','ca','thal',
    'age_group','high_chol','high_bp','low_hr'
]

X = df[FEATURES]
y = df['target']

# ── Split & Scale ─────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"\n   Train: {len(X_train)} | Test: {len(X_test)}")

# ── Train Top Models ──────────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

candidates = {
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
    'Random Forest':     RandomForestClassifier(n_estimators=200, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
}

best_name, best_model, best_auc = None, None, 0.0
print(f"\n{'Model':<25} {'CV Acc':>8} {'Test Acc':>10} {'AUC':>8}")
print("-" * 55)

for name, model in candidates.items():
    cv_scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring='accuracy')
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    print(f"{name:<25} {cv_scores.mean():>8.4f} {acc:>10.4f} {auc:>8.4f}")
    if auc > best_auc:
        best_auc   = auc
        best_name  = name
        best_model = model

print("-" * 55)
print(f"\n🏆 Best Model: {best_name}  (AUC = {best_auc:.4f})")

# ── Classification Report ─────────────────────────────────────────────────────
best_pred = best_model.predict(X_test_s)
print(f"\nClassification Report — {best_name}:")
print(classification_report(y_test, best_pred, target_names=['No Disease', 'Disease']))

# ── Save Artefacts ────────────────────────────────────────────────────────────
joblib.dump(best_model, os.path.join(MODEL_DIR, 'model.pkl'))
joblib.dump(scaler,     os.path.join(MODEL_DIR, 'scaler.pkl'))
joblib.dump(FEATURES,   os.path.join(MODEL_DIR, 'features.pkl'))
joblib.dump(best_name,  os.path.join(MODEL_DIR, 'model_name.pkl'))

print("\n✅ Saved:")
print(f"   model/model.pkl    — {best_name}")
print(f"   model/scaler.pkl   — StandardScaler")
print(f"   model/features.pkl — feature list ({len(FEATURES)} features)")
print(f"   model/model_name.pkl")
print("\n🚀 Ready! Run:  python app.py")
print("=" * 60)
